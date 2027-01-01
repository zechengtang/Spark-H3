"""Cross-check all nine Spark scope/layout choices on mixed Ref2VA inputs."""
from functools import wraps
from types import SimpleNamespace

import pytest
import torch

from comfyui_backend import comfy_kitchen_spark_attention
from comfyui_nodes import _RunState


pytestmark = [
    pytest.mark.parametrize("scope", ["joint-video", "sep-video", "target-video"]),
    pytest.mark.parametrize("layout", ["q_reuse_k", "independent", "independent-max"]),
]


def _case(scope, layout, device):
    # Two different video grids with tails of 31 and 45 tokens. Merging the
    # tails creates an extra candidate block only in joint-video.
    if device.type == "cuda":
        from comfy.ldm.minimax.model import PackedLayout

        native = PackedLayout(11, 7, 26, 46, 5, refs=[
            dict(kind="image", latent_h=4, latent_w=6),
            dict(kind="video_audio", latent_t=9, latent_h=22, latent_w=42, ref_audio_t=3),
        ])
    else:
        # Exercise the same segment contract without depending on ComfyUI on CPU.
        positions = torch.zeros(4205, 3, dtype=torch.float64)
        positions[23:2102] = torch.cartesian_prod(torch.arange(9), torch.arange(11), torch.arange(21))
        positions[2112:] = torch.cartesian_prod(torch.arange(9, 16), torch.arange(13), torch.arange(23))
        native = SimpleNamespace(seq_len=4205, position_ids=positions, segments=[
            (0, 11, "text"), (11, 17, "ref_img"), (17, 23, "ref_audio"),
            (23, 2102, "ref_img"), (2102, 2112, "audio"), (2112, 4205, "video"),
        ])
    state = _RunState.create(10, 0., .25, sparse_scope=scope, reblock_layout=layout,
                             topk_mode="topk_blocks", topk_blocks=8)
    state.begin_evaluation({})
    assert not state.is_warmup and state.sparse_scope == scope
    cfg = state.controller.config
    assert cfg.landmark_tree_v2_layout_reuse == ("q_from_k" if layout == "q_reuse_k" else "independent")
    assert cfg.route_score == ("mean_max" if layout == "independent-max" else "mean")
    packed = state.spark_layout(native, native.seq_len, device)
    assert packed is state.spark_layout(native, native.seq_len, device)
    ids = torch.arange(native.seq_len, device=device)
    prefix = ids[2112:] if scope == "target-video" else torch.cat((ids[23:2102], ids[2112:]))
    assert torch.equal(packed.permutation[:packed.video_tokens], prefix)
    assert torch.equal(packed.permutation[packed.inverse_permutation], ids)
    assert packed.video_start == (2112 if scope == "target-video" else None)
    assert packed.role_sizes == ((2079, 2093) if scope == "sep-video" else None)
    assert packed.sparse_blocks == {"target-video": 32, "joint-video": 65, "sep-video": 64}[scope]
    return state.controller, packed


def test_ref2va_scope_layout(scope, layout):
    _case(scope, layout, torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and native Spark Kitchen routing")
def test_cuda_ref2va_scope_layout(scope, layout, monkeypatch):
    from spark_h3_kitchen.backends import cuda

    assert cuda._C.SPARK_SEP_VIDEO_ABI >= 1 and cuda._C.SPARK_EXACT_MASK_ABI >= 1
    assert cuda._C.SPARK_DIAG_MAX_ABI >= 1
    device = torch.device("cuda")
    ctrl, packed = _case(scope, layout, device)
    ctrl.direct_output = True
    generator = torch.Generator(device=device).manual_seed(716)
    q, k, v = [torch.randn(1, packed.sequence_length, 2, 128, device=device,
                           dtype=torch.bfloat16, generator=generator) for _ in range(3)]
    args = [x.index_select(1, packed.permutation) for x in (q, k, v)]
    # Record exactly what the extension receives while running its real kernels.
    original = cuda.spark_attn
    calls = []

    @wraps(original)
    def record(*a, **kw):
        calls.append(kw)
        return original(*a, **kw)

    monkeypatch.setattr(cuda, "spark_attn", record)
    route_bits = []
    wrap = cuda._wrap_for_dlpack

    def retain_route(t):
        if t.dtype == torch.int32 and t.shape == (1, 2, 66, 3):
            route_bits.append(t)
        return wrap(t)

    monkeypatch.setattr(cuda, "_wrap_for_dlpack", retain_route)
    result = comfy_kitchen_spark_attention(ctrl, *args, packed, layer=1)
    call, = calls
    assert ctrl.counts["comfy_kitchen_calls"] == 1 and call["reweight"]
    assert ctrl.output_in_original_layout == (scope == "target-video")
    assert call["video_start"] == (packed.video_start or 0)
    assert call["sink_q"] == call["sink_blocks"] == [packed.sparse_blocks, 66]
    assert call["topk_ratio"] == pytest.approx(8 / packed.sparse_blocks)
    assert ("query_anchors" in call) == (scope == "sep-video")
    assert ctrl.counts["independent_max_route_calls"] == int(layout == "independent-max")
    assert "exact_mask" not in call
    assert call.get("diag_max", False) == (layout == "independent-max")
    complement, = route_bits
    cols = torch.arange(66, device=device)
    bits = (complement[..., cols // 32] >> (cols % 32)) & 1
    n = packed.sparse_blocks
    assert (bits[:, :, :n, :n].sum(-1) == n - 8).all()
    assert not bits[:, :, n:].any() and not bits[..., n:].any()

    qp, kp = call["query_permutation"], call["key_permutation"]
    assert (qp.data_ptr() == kp.data_ptr()) == (layout == "q_reuse_k")
    if layout != "q_reuse_k":
        assert not torch.equal(qp, kp)
    for perm in (qp, kp):
        assert torch.equal(perm.sort().values, torch.arange(packed.video_tokens, device=device).expand_as(perm))
        if scope == "sep-video":
            assert call["reference_blocks"] == 32 and len(ctrl.role_controllers) == 2
            assert (perm[..., :2048] < 2079).all() and (perm[..., 2048:4096] >= 2079).all()
            assert (perm[..., 4096:4127] < 2079).all() and (perm[..., 4127:] >= 2079).all()

    if not ctrl.output_in_original_layout:
        result = result.index_select(1, packed.inverse_permutation)
    assert result.shape == q.shape and result.dtype == q.dtype and torch.isfinite(result).all()
    # Locate protected queries in native order, independently for each head.
    # This includes all reference queries for target-video and both role tails
    # for sep-video. Only exact rows should match dense attention numerically.
    tails = packed.permutation[qp[..., packed.sparse_blocks * 64:].long()]
    context = packed.permutation[packed.video_tokens:].expand(1, 2, -1)
    rows = torch.cat((tails, context), -1).unsqueeze(-1).expand(-1, -1, -1, 128)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2).gather(2, rows).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float())
    observed = result.transpose(1, 2).gather(2, rows).float()
    torch.testing.assert_close(observed, expected, atol=.04, rtol=.08)
