"""Role partition contracts and optional numerical checks against the CUDA wheel."""
from types import ModuleType, SimpleNamespace
import sys

import pytest
import torch

from comfyui_backend import ComfyPackedLayout, ComfySparkConfig, ComfySparkController, comfy_kitchen_spark_attention
from comfyui_nodes import _make_spark_layout, _role_grid
from comfyui_reblock_plan import _build_separate_permutations


def packed(reference, target, context=7, device="cpu"):
    total = reference + target + context
    return ComfyPackedLayout(
        torch.arange(total, device=device), torch.arange(total, device=device),
        (1, 1, reference + target), reference + target, total,
        torch.zeros(reference + target, 3, device=device),
        role_sizes=(reference, target), role_grids=((1, 1, reference), (1, 1, target)),
    )


@pytest.mark.parametrize("sizes", [(65, 127), (31, 95), (64, 128), (17, 29)])
def test_complete_blocks_never_mix_roles_and_both_tails_are_exact(sizes):
    ref, target = sizes
    layout = packed(ref, target)
    q = torch.empty(2, layout.sequence_length, 3, 128)
    ctrl = ComfySparkController(ComfySparkConfig())
    ctrl.reblock_enabled = False
    qp, inverse, kp, _ = _build_separate_permutations(ctrl, q, q, layout)
    rf, tf = ref // 64 * 64, target // 64 * 64
    expected = list(range(rf)) + list(range(ref, ref + tf)) + list(range(rf, ref)) + list(range(ref + tf, ref + target))
    assert qp[0, 0].tolist() == expected
    assert torch.equal(qp, kp)
    assert inverse is None
    assert layout.sparse_blocks == (rf + tf) // 64
    for head in qp.reshape(-1, ref + target):
        assert torch.equal(head.sort().values, torch.arange(ref + target))
        for block in head[:rf + tf].split(64):
            assert bool((block < ref).all()) or bool((block >= ref).all())
    assert len(expected[rf + tf:]) == ref % 64 + target % 64


def test_roles_have_independent_reblock_plans_even_at_identical_shapes(monkeypatch):
    import comfyui_reblock_plan as plan
    seen = []
    def fake(child, q, k, layout):
        seen.append((child, q.clone(), layout))
        perm = torch.arange(layout.video_tokens - 1, -1, -1).expand(q.shape[0], q.shape[2], -1)
        return perm, None, perm, None
    monkeypatch.setattr(plan, "build_comfy_reblock_permutations", fake)
    layout = packed(65, 65)
    q = torch.arange(layout.sequence_length).reshape(1, -1, 1, 1).expand(1, -1, 2, 128)
    ctrl = ComfySparkController(ComfySparkConfig())
    qp, _, kp, _ = _build_separate_permutations(ctrl, q, q, layout)
    assert seen[0][0] is not seen[1][0]
    assert seen[0][1].shape[1] == seen[1][1].shape[1] == 65
    assert qp[0, 0, :64].tolist() == list(range(64, 0, -1))
    assert qp[0, 0, 64:128].tolist() == list(range(129, 65, -1))
    assert qp[0, 0, 128:].tolist() == [0, 65]
    assert torch.equal(qp, kp)
    children = [v[0] for v in seen]
    _build_separate_permutations(ctrl, q, q, layout)
    assert [v[0] for v in seen[2:]] == children
    ctrl.reset()
    assert ctrl.role_controllers == {}


def test_separate_layout_keeps_static_images_and_audio_outside_roles():
    # Packed native order: text, static image, ref video, audio, target.
    positions = torch.zeros(201, 3)
    positions[5:70, 0] = torch.arange(65)
    positions[74:201, 0] = torch.arange(127) + 100
    native = SimpleNamespace(segments=[(0, 3, "text"), (3, 5, "ref_img"),
                                      (5, 70, "ref_img"), (70, 74, "audio"), (74, 201, "video")],
                             position_ids=positions)
    layout = _make_spark_layout(native, 201, torch.device("cpu"), "sep-video")
    assert layout.role_sizes == (65, 127)
    assert layout.sparse_blocks == 2  # floor(192/64)=3 would incorrectly merge tails.
    assert layout.permutation[:192].tolist() == list(range(5, 70)) + list(range(74, 201))
    assert layout.permutation[192:].tolist() == list(range(5)) + list(range(70, 74))
    assert torch.equal(layout.permutation[layout.inverse_permutation], torch.arange(201))
    assert layout.video_start is None


@pytest.mark.parametrize("scope", ["joint-video", "sep-video"])
def test_no_reference_uses_original_direct_output_path(scope):
    positions = torch.zeros(70, 3)
    positions[6:, 0] = torch.arange(64)
    native = SimpleNamespace(segments=[(0, 6, "text"), (6, 70, "video")], position_ids=positions)
    layout = _make_spark_layout(native, 70, torch.device("cpu"), scope)
    assert layout.role_sizes is None and layout.video_start == 6


def test_multiple_reference_segments_do_not_claim_a_misordered_spatial_grid():
    positions = torch.tensor([[2, 0, 0], [3, 0, 0], [0, 0, 0], [1, 0, 0]])
    assert _role_grid(positions, torch.arange(4)) == (1, 1, 4)
    assert _role_grid(positions, torch.tensor([2, 3, 0, 1])) == (4, 1, 1)


def install_fake_cuda(monkeypatch, function):
    for name in ("spark_h3_kitchen", "spark_h3_kitchen.backends", "spark_h3_kitchen.backends.cuda"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["spark_h3_kitchen.backends.cuda"].spark_attn = function


def test_dispatch_has_shared_budget_two_true_role_means_and_exact_tails(monkeypatch):
    layout = packed(65, 127)
    q = torch.zeros(2, layout.sequence_length, 3, 128, dtype=torch.bfloat16)
    q[:, :65] = 2
    q[:, 65:192] = -3
    q[:, 192:] = 100  # Conditioning must not contaminate either anchor.
    q[:, 64] = 15  # True reference tail must contribute to its mean.
    captured = {}
    def fake(q, k, v, *, query_anchors, reference_blocks, **kwargs):
        captured.update(kwargs, anchors=query_anchors, reference_blocks=reference_blocks)
        return q
    install_fake_cuda(monkeypatch, fake)
    ctrl = ComfySparkController(ComfySparkConfig(topk_mode="topk_blocks", topk_blocks=1))
    ctrl.reblock_enabled = False
    comfy_kitchen_spark_attention(ctrl, q, q, q, layout, 1)
    assert captured["anchors"].shape == (2, 2, 3, 128)
    torch.testing.assert_close(captured["anchors"][0], q[:, :65].mean(1, dtype=torch.float32))
    torch.testing.assert_close(captured["anchors"][1], q[:, 65:192].mean(1, dtype=torch.float32))
    assert captured["reference_blocks"] == 1
    assert captured["sink_blocks"] == captured["sink_q"] == [2, 4]
    assert captured["topk_ratio"] == .5
    assert captured["force_local_blocks"] is True
    assert ctrl.backend == "comfy-kitchen-spark-sep"


@pytest.mark.parametrize("grain", ["query", "block"])
@pytest.mark.parametrize("sizes", [(65, 127), (31, 95), (128, 128)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU and rebuilt spark-h3-kitchen")
def test_cuda_role_anchors_match_dense_at_each_role_center_and_tail(grain, sizes):
    cuda = pytest.importorskip("spark_h3_kitchen.backends.cuda")
    if getattr(cuda._C, "SPARK_SEP_VIDEO_ABI", 0) < 1:
        pytest.skip("requires dual-anchor CUDA wheel")
    ref, target = sizes
    layout = packed(ref, target, device="cuda")
    torch.manual_seed(51)
    q = torch.randn(2, layout.sequence_length, 2, 128, device="cuda", dtype=torch.bfloat16)
    # Reweight is exact at its anchor, up to the existing BF16/INT8 quantization.
    q[:, :ref] = q[:, :1]
    q[:, ref:ref + target] = q[:, ref:ref + 1]
    k, v = torch.randn_like(q), torch.randn_like(q)
    ctrl = ComfySparkController(ComfySparkConfig(topk_ratio=.2, topk_mode="topk_ratio",
                                              tail_granularity=grain, force_local_blocks=False))
    ctrl.reblock_enabled = False
    actual = comfy_kitchen_spark_attention(ctrl, q, k, v, layout, 1)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()).transpose(1, 2)
    torch.testing.assert_close(actual.float(), expected, atol=.04, rtol=.08)
    assert torch.isfinite(actual).all()
