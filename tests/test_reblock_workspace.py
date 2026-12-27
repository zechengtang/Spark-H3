"""Ownership, reuse and end-to-end CPU planner checks for FP32 out=."""
import sys
from types import SimpleNamespace

import pytest
import torch

from comfyui_backend import ComfyPackedLayout, ComfySparkConfig, ComfySparkController
from comfyui_reblock_plan import build_comfy_reblock_permutations
from h3_sparse_attention.mahalanobis_kmeans import (
    batched_cross_metric_factors, estimate_noncentered_second_moment,
)
from h3_sparse_attention.processor import H3SparseAttentionConfig, PackedLayout, _Controller, _sol_attention
from h3_sparse_attention.reblock_workspace import fp32_bmm, with_reblock_workspace
from h3_sparse_attention.spark_integration import _landmark_tree_v2_combined_permutations


@pytest.mark.parametrize("frontend", ["comfyui", "diffusers_bthd", "diffusers_bhtd"])
@pytest.mark.parametrize("reuse", ["q_from_k", "independent"])
def test_planners_reuse_outputs_across_modes_and_recompute_current_inputs(frontend, reuse, monkeypatch):
    # Include a short tail to exercise both planners without a CUDA-only root.
    n = 2051
    ids = torch.arange(n)
    layout_args = (ids, ids, (1, 1, n), n, n, torch.stack((ids * 0, ids * 0, ids), 1))
    if frontend == "comfyui":
        config = ComfySparkConfig(landmark_tree_v2_layout_reuse=reuse)
        controller = ComfySparkController(config)
        layout = ComfyPackedLayout(*layout_args)
        build = build_comfy_reblock_permutations
    else:
        config = H3SparseAttentionConfig.spark(landmark_tree_v2_layout_reuse=reuse)
        controller = _Controller(config)
        layout = PackedLayout(*layout_args)
        # Exercise the actual processor boundary and planner without CUDA attention.
        bthd = frontend == "diffusers_bthd"
        monkeypatch.setitem(sys.modules, "sol_attn", SimpleNamespace(
            get_sol_attn_backend=None, sol_attn=None,
        ))

        def plan(owner, q, k, v, packed, layer, *, return_bthd):
            if not bthd:
                q, k = q.transpose(1, 2), k.transpose(1, 2)
            return _landmark_tree_v2_combined_permutations(owner, q, k, packed)

        method = "spark_attention_bthd" if bthd else "spark_attention"
        monkeypatch.setattr("h3_sparse_attention.spark_integration." + method, plan)

        def build(owner, q, k, packed):
            if not bthd:
                q, k = q.transpose(1, 2), k.transpose(1, 2)
            return _sol_attention(owner, q, k, k, packed, 0, inputs_bthd=bthd)

    gen = torch.Generator().manual_seed(180)
    q, k = torch.randn(2, 1, n, 2, 128, generator=gen, dtype=torch.bfloat16)
    with torch.inference_mode():
        first = build(controller, q, k, layout)[2].clone()
    cache = controller.rope_sol_key_clustering_static
    slots = {name: cache[("reblock_fp32", name)][1] for name in ("m2", "cosine_distance")}
    assert all(t.dtype == torch.float32 and not t.is_inference() for t in slots.values())
    assert slots["m2"].shape == (2, 128, 128)  # Q and K share a single allocation.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(first, build(controller, q, k, layout)[2])
        actual = build(controller, k, q, layout)[2]
    expected = build(type(controller)(config), k, q, layout)[2]
    assert not torch.equal(first, expected)
    assert torch.equal(actual, expected)
    for name, buffer in slots.items():
        assert cache[("reblock_fp32", name)][1] is buffer
    controller.reset()
    assert not controller.rope_sol_key_clustering_static


def test_reusing_gram_does_not_overwrite_factors_or_returned_estimates():
    controller = SimpleNamespace(rope_sol_key_clustering_static={})
    q, k = torch.randn(2, 2, 96, 16, generator=torch.Generator().manual_seed(11))
    ids = torch.arange(0, 96, 2)

    @with_reblock_workspace
    def run(controller, q, k):
        factors = batched_cross_metric_factors(q, k, ids, key_centered=False)
        moments = [
            estimate_noncentered_second_moment(x, estimator, sample_indices=ids, full_chunk_size=11)[0]
            for x in (q, k)
            for estimator in ("hilbert_midpoint", "flat64_midpoint_2", "full")
        ]
        return [*factors, *moments]

    first = run(controller, q, k)
    saved = [t.clone() for t in first]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        run(controller, k, q)
    assert all(torch.equal(t, snapshot) for t, snapshot in zip(first, saved))
    assert len(controller.rope_sol_key_clustering_static) == 1


def test_differentiable_reference_preserves_gradients_under_amp():
    x = torch.randn(2, 9, 4, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result, _ = estimate_noncentered_second_moment(x, "full", full_chunk_size=5)
    assert result.dtype == torch.float32
    result.sum().backward()
    expected = 2 * x.detach().sum(-1, keepdim=True).expand_as(x) / x.shape[1]
    torch.testing.assert_close(x.grad, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_stream_switch_and_graph_capture_do_not_borrow_live_eager_storage():
    @with_reblock_workspace
    def gram(controller, x):
        return fp32_bmm(x.mT, x, slot="m2")

    controller = SimpleNamespace(rope_sol_key_clustering_static={})
    x = torch.randn(2, 128, 32, device="cuda")
    first = gram(controller, x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        eager = gram(controller, x)
        assert first.data_ptr() != eager.data_ptr()
        assert gram(controller, x).data_ptr() == eager.data_ptr()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = gram(controller, x)
        assert captured.data_ptr() != eager.data_ptr()
        x.zero_()
        graph.replay()
        assert torch.equal(captured, torch.zeros_like(captured))
        assert torch.equal(eager, first)
