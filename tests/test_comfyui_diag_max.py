"""Native independent-max routing in both Spark Kitchen wheels."""
import inspect
import math
from unittest.mock import patch

import pytest
import torch

from comfyui_max_route import independent_max_mask


@pytest.fixture
def cuda():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires an SM80+ CUDA device")
    backend = pytest.importorskip("spark_h3_kitchen.backends.cuda")
    assert getattr(backend._C, "SPARK_DIAG_MAX_ABI", 0) >= 1
    assert "diag_max" in inspect.signature(backend.spark_attn).parameters
    return backend


def _run(cuda, q, k, v, **kwargs):
    """Retain the real complement bitmap before nanobind consumes its capsule."""
    captured = []
    wrap = cuda._wrap_for_dlpack
    n = math.ceil(q.size(1) / 64)

    def record(t):
        if (t.dtype == torch.int32 and t is not kwargs.get("exact_mask")
                and t.shape == (q.size(0), q.size(2), n, math.ceil(n / 32))):
            captured.append(t)
        return wrap(t)

    with patch.object(cuda, "_wrap_for_dlpack", record):
        output = cuda.spark_attn(q, k, v, **kwargs)
    bits, = captured
    return output, bits


def _example(index_dtype):
    # Two role tails span a full block, then conditioning follows. Even the
    # complete block inside the two tails must stay outside the Top-K budget.
    blocks = 33
    video = blocks * 64 + 81
    tokens = video + 70
    rng = torch.Generator().manual_seed(148)
    q = torch.zeros(2, tokens, 2, 128, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.randn(q.shape, generator=rng, dtype=q.dtype)
    qp = torch.empty(2, 2, video, dtype=index_dtype)
    kp = torch.empty_like(qp)
    shape = (2, 2, math.ceil(tokens / 64), 2)
    mean = torch.zeros(shape, dtype=torch.int64)
    hybrid = torch.zeros_like(mean)
    for b in range(2):
        for h in range(2):
            qi = torch.randperm(video, generator=rng)
            ki = qi.clone()
            winner = 32 if (b + h) % 2 == 0 else 31
            challenger = 63 - winner
            # Place peaks from Q0 in both halves of one K block, Q1 in the
            # same K block, and Q2 in a K suffix outside the sparse prefix.
            for src, dst in ((0, 64*challenger), (32, 64*challenger + 32),
                             (64, 64*challenger + 16), (128, blocks*64)):
                ki[src:src+2] = qi[dst:dst+2]
                ki[dst:dst+2] = qi[src:src+2]
            qp[b, h], kp[b, h] = qi, ki
            # Single-axis centroids have no ambiguous INT8 cutoff. Changing
            # this common K component must not move the winners. Omitting
            # Qmean·Kmean suppresses Q0 at -64 and wrongly promotes Q1 at +64.
            sign = 1 if h == 0 else -1
            shift = 64 if b == 0 else -64
            ranks = torch.arange(blocks) - 16
            ranks[winner], ranks[challenger] = 16, 15
            q[b, :, h, 0] = sign
            # Q4 reverses the centroid. A clip-wide Q average cannot stand
            # in for this row's own centering correction.
            q[b, qi[256:320], h, 0] = -sign
            k[b, :, h, 0] = sign * shift
            k[b, ki[:blocks*64], h, 0] = (sign * (ranks + shift)).repeat_interleave(64).bfloat16()
            if b == h == 0:
                # The partial last block contributes one full block mean to
                # Kitchen's offset. Both Q0's best mean and promoted score
                # are now negative. A token-weighted K mean also misroutes Q1.
                k[b, 35*64:, h, 0] += 2048
            for start, value in ((0, 128), (32, 32), (64, 64), (128, 256), (256, 128)):
                pair = qi[start:start+2]
                q[b, pair, h, 63] = torch.tensor([1, -1], dtype=q.dtype)
                k[b, pair, h, 63] = torch.tensor([value, -value], dtype=q.dtype)
            # Q3 sees a raw peak from a constant K channel whose corresponding
            # Q mean is zero. Centering K_t per token would erase that peak.
            k[b, :, h, 127] = 160
            q[b, qi[192:194], h, 127] = torch.tensor([1, -1], dtype=q.dtype)
            mean[b, h, :blocks, winner // 32] = 1 << (winner % 32)
            mean[b, h, 4] = mean.new_tensor([1, 0])
            hybrid[b, h] = mean[b, h]
            for qb, kb in ((0, challenger), (3, 3), (4, 4)):
                hybrid[b, h, qb] = 0
                hybrid[b, h, qb, kb // 32] = 1 << (kb % 32)
    return q, k, v, qp, kp, mean.int(), hybrid.int()


def test_fixture_matches_external_bf16_routing():
    # Run this check even on a host without a Kitchen wheel or GPU.
    q, k, _, qp, kp, mean, hybrid = _example(torch.int64)
    mask = independent_max_mask(q, k, qp, kp, sparse_blocks=33, budget=1)
    assert torch.equal(mask, hybrid)
    assert not torch.equal(mask, mean)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("grain", ["query", "block"])
def test_native_diag_matches_external_mask_and_preserves_mean(cuda, grain, index_dtype):
    q, k, v, qp, kp, mean, hybrid = (x.cuda() for x in _example(index_dtype))
    video = qp.size(-1)
    ref = 16 * 64 + 31
    anchors = torch.stack((q[:, :ref].float().mean(1), q[:, ref:video].float().mean(1)))
    options = dict(video_tokens=video, query_permutation=qp, key_permutation=kp,
                   topk_ratio=1/33, tail_granularity=grain, force_local_blocks=False,
                   sink_blocks=[33, 36], sink_q=[33, 36], query_anchors=anchors,
                   reference_blocks=16)
    external = independent_max_mask(q, k, qp, kp, sparse_blocks=33, budget=1)
    assert torch.equal(external, hybrid)
    original, original_bits = _run(cuda, q, k, v, **options)
    for enabled, mask in ((False, mean), (True, external)):
        out, bits = _run(cuda, q, k, v, diag_max=enabled, **options)
        expected, reference_bits = _run(cuda, q, k, v, exact_mask=mask, **options)
        # Only unselected blocks of the 33x33 prefix participate in Reweight.
        complement = torch.zeros_like(mask)
        complement[:, :, :33] = ~mask[:, :, :33] & mask.new_tensor([-1, 1])
        assert torch.equal(bits, complement)
        assert torch.equal(bits, reference_bits)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        if not enabled:
            assert torch.equal(bits, original_bits)
            torch.testing.assert_close(out, original, rtol=0, atol=0)

    # Doubling alpha makes the 64-point peak in Q1 exceed the fixed penalty.
    _, scaled = _run(cuda, q, k, v, diag_max=True, scale=2 / math.sqrt(128), **options)
    assert torch.equal(scaled[:, :, 1], scaled[:, :, 0])
    assert not torch.equal(scaled[:, :, 1], original_bits[:, :, 1])


def test_ties_keep_native_order_and_dense_endpoint(cuda):
    # Zero means give a 65-way FP16 tie. Two promoted owners land on
    # opposite sides of bit 63. Each leaves one slot for the lowest index.
    t = 65 * 64
    q = torch.zeros(1, t, 1, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.randn_like(q)
    qp = torch.arange(t, device="cuda").view(1, 1, t)
    kp = qp.roll(63 * 64, dims=-1)
    q[:, 0:128:64, :, 0], q[:, 1:128:64, :, 0] = 1, -1
    k[..., 0] = q[..., 0] * 128
    opts = dict(video_tokens=t, query_permutation=qp, key_permutation=kp)
    _, bits = _run(cuda, q, k, v, diag_max=True, topk_ratio=2/65, **opts)
    assert bits[0, 0, 0].tolist() == [-2, (1 << 31) - 1, 1]
    assert bits[0, 0, 1].tolist() == [-2, -1, 0]
    assert torch.equal(bits[0, 0, 2:], bits.new_tensor([-4, -1, 1]).expand(63, 3))
    dense, _ = _run(cuda, q, k, v, topk_ratio=1., **opts)
    for ratio in (1., .999):  # rounded budget also contains all 65 blocks
        full, full_bits = _run(cuda, q, k, v, diag_max=True, topk_ratio=ratio, **opts)
        torch.testing.assert_close(dense, full, rtol=0, atol=0)
        assert not full_bits.count_nonzero().item()


def test_diag_max_validation_and_old_abi(cuda, monkeypatch):
    q = torch.zeros(1, 128, 2, 128, dtype=torch.bfloat16, device="cuda")
    perm = torch.arange(128, device="cuda").expand(1, 2, 128).contiguous()
    mask = torch.zeros(1, 2, 2, 1, dtype=torch.int32, device="cuda")
    opts = dict(video_tokens=128, diag_max=True, query_permutation=perm, key_permutation=perm)
    with pytest.raises(TypeError, match="diag_max"):
        cuda.spark_attn(q, q, q, **(opts | dict(diag_max=1)))
    for override in (dict(exact_mask=mask), dict(topk_ratio=0), dict(sink_blocks=[1, 2]),
                     dict(force_local_blocks=True, topk_ratio=0.5),
                     dict(video_tokens=127, query_permutation=perm[..., :127],
                          key_permutation=perm[..., :127]),
                     dict(sink_blocks=[0, 1], sink_q=[0, 1]),
                     dict(query_permutation=None, key_permutation=None)):
        with pytest.raises(ValueError, match="diag_max"):
            cuda.spark_attn(q, q, q, **(opts | override))
    half = q.half()
    with pytest.raises(ValueError, match="diag_max"):
        cuda.spark_attn(half, half, half, **opts)
    monkeypatch.setattr(cuda._C, "SPARK_DIAG_MAX_ABI", 0)
    with pytest.raises(RuntimeError, match="diag_max"):
        cuda.spark_attn(q, q, q, **opts)
