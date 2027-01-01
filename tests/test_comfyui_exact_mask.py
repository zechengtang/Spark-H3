"""Exercise the installed Spark Kitchen wheel directly, without ComfyUI."""

import inspect
import math

import pytest
import torch


@pytest.fixture
def cuda():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires an SM80+ CUDA device")
    backend = pytest.importorskip("spark_h3_kitchen.backends.cuda")
    assert getattr(backend._C, "SPARK_EXACT_MASK_ABI", 0) >= 1
    assert "exact_mask" in inspect.signature(backend.spark_attn).parameters
    return backend


@pytest.mark.parametrize("grain", ["query", "block"])
def test_mask_bit31_and_complement_against_analytic_reweight(cuda, grain):
    # 31 neutral blocks, two distinguishable blocks on opposite sides of
    # the word boundary, then a partial block that must always be exact.
    t = 33 * 64 + 16
    q = torch.ones((2, t, 2, 128), device="cuda", dtype=torch.bfloat16)
    q[..., 1:] = 0
    q[:, 3::4, :, 0] = -1  # every Q centroid and the global anchor equal +0.5
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    v[:, :31 * 64, :, 3] = 1
    for channel, kb in enumerate((31, 32, 33)):
        span = slice(kb * 64, (kb + 1) * 64)
        k[:, span, :, 0] = 1
        k[:, kb * 64 + 1:(kb + 1) * 64:2, :, 0] = -1
        v[:, span, :, channel] = k[:, span, :, 0]

    # Vary the choice across batch, head and query row. Set every padding
    # bit, leaving the real partial block (bit 1 of word 1) unselected.
    choose31 = torch.arange(2 * 2 * 34, device="cuda").reshape(2, 2, 34)
    choose31 = ((choose31 + choose31 // 34 + choose31 // 68) % 2 == 0)
    mask = torch.empty((2, 2, 34, 2), device="cuda", dtype=torch.int32)
    mask[..., 0] = torch.where(choose31, -(1 << 31), 0)
    mask[..., 1] = torch.where(choose31, -4, -3)
    before = mask.clone()
    out = cuda.spark_attn(
        q, k, v, video_tokens=t, scale=2.0, topk_ratio=1 / 33,
        force_local_blocks=False, reweight=True, tail_granularity=grain, exact_mask=mask,
    )
    assert torch.equal(mask, before)

    # For a balanced +/-1 key block, the exact partition is n*cosh(2)
    # and its signed V numerator is n*q*sinh(2). At anchor 0.5, both
    # summary K and V equal tanh(1). Its log-mass correction preserves the
    # partition at the anchor. Neutral keys contribute unit mass each.
    sign = q[..., 0].float()
    centroid = math.tanh(1)
    tail_q = sign if grain == "query" else torch.full_like(sign, 0.5)
    summary_mass = 64 * math.cosh(1) * torch.exp((2 * tail_q - 1) * centroid)
    qb = torch.arange(t, device="cuda") // 64
    first = choose31[:, :, qb].transpose(1, 2)
    dense = (qb == 33)[None, :, None]
    normalizer = torch.full_like(sign, 31 * 64 + 16 * math.cosh(2))
    expected = torch.zeros_like(q, dtype=torch.float32)
    expected[..., 2] = 16 * sign * math.sinh(2)
    expected[..., 3] = 31 * 64
    for channel, exact in enumerate((first | dense, ~first | dense)):
        normalizer += torch.where(exact, 64 * math.cosh(2), summary_mass)
        expected[..., channel] = torch.where(
            exact, 64 * sign * math.sinh(2), summary_mass * centroid,
        )
    torch.testing.assert_close(out.float(), expected / normalizer[..., None], atol=0.006, rtol=0.02)


@pytest.mark.parametrize("grain", ["query", "block"])
def test_mask_forced_blocks_match_explicit_union(cuda, grain):
    # Two role tails together can span another full block. Only the first
    # three blocks participate in sparse routing, even though T // 64 == 4.
    t = 4 * 64 + 8
    gen = torch.Generator(device="cuda").manual_seed(17)
    q, k, v = (torch.randn(1, t, 2, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
               for _ in range(3))
    anchors = torch.stack((q[:, :64].float().mean(1), q[:, 64:192].float().mean(1)))
    kwargs = dict(video_tokens=t, tail_granularity=grain, query_anchors=anchors, reference_blocks=1)
    mask = torch.zeros((1, 2, 5, 1), device="cuda", dtype=torch.int32)
    out = cuda.spark_attn(q, k, v, exact_mask=mask, force_local_blocks=True,
                          sink_blocks=[3, 5], sink_q=[3, 5], **kwargs)
    explicit = torch.tensor([0b11011, 0b11111, 0b11110, 0b11111, 0b11111],
                            device="cuda", dtype=torch.int32).view(1, 1, 5, 1).repeat(1, 2, 1, 1)
    ref = cuda.spark_attn(q, k, v, exact_mask=explicit, force_local_blocks=False, **kwargs)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    dense = cuda.spark_attn(q, k, v, topk_ratio=1.0, force_local_blocks=False, **kwargs)
    overridden = cuda.spark_attn(q, k, v, exact_mask=mask, topk_ratio=1.0,
                                 force_local_blocks=False, **kwargs)
    torch.testing.assert_close(overridden, dense, rtol=0, atol=0)
    assert torch.count_nonzero(mask).item() == 0


def test_mask_validation_and_old_abi(cuda, monkeypatch):
    q = torch.zeros((1, 128, 2, 128), dtype=torch.bfloat16, device="cuda")
    mask = torch.zeros((1, 2, 2, 1), dtype=torch.int32, device="cuda")
    for bad in (mask.squeeze(-1), mask.long(), mask.cpu(), mask.transpose(1, 2)):
        with pytest.raises(ValueError, match="exact_mask"):
            cuda.spark_attn(q, q, q, video_tokens=128, exact_mask=bad)
    with pytest.raises(ValueError, match="exact_mask"):
        cuda.spark_attn(q, q, q, video_tokens=128, topk_ratio=0.0, exact_mask=mask)
    monkeypatch.setattr(cuda._C, "SPARK_EXACT_MASK_ABI", 0)
    with pytest.raises(RuntimeError, match="exact_mask"):
        cuda.spark_attn(q, q, q, video_tokens=128, exact_mask=mask)
