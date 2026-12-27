"""Outer AMP must not round cosine proxy distances or change capacity routing."""
from types import SimpleNamespace

import pytest
import torch

from h3_sparse_attention.landmark_v2_cosine import (
    _cosine_distances, cosine_proxy_scores_reference, cosine_split_scores, unit,
)
from h3_sparse_attention.landmark_v2_terminal import node_split_reference
from h3_sparse_attention.reblock_workspace import with_reblock_workspace


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_near_tie_keeps_farthest_pair_and_capacity_boundary(dtype):
    # Both reduced precisions round d(0,1) up to 2, tying d(0,2) and moving
    # token 2 ahead of 1 when the first pair wins the tie.
    centers = torch.tensor([[[1., 0.], [-1., .01], [-1., 0.]]], dtype=dtype)
    samples = torch.tensor([[[1., 0.], [0., 1.], [0., -1.], [-1., 0.]]], dtype=dtype)
    ids = torch.arange(4)[None]
    weights = torch.tensor([[2, 1, 1]])
    normalized = unit(centers)
    expected = 1 - torch.bmm(normalized, normalized.transpose(1, 2))
    with torch.autocast("cpu", dtype=dtype):
        distance = _cosine_distances(normalized)
        order = node_split_reference(samples, ids, centers, weights, (2, 2), proxy_iterations=0)
    assert distance.dtype == torch.float32
    assert torch.equal(distance, expected)
    assert distance[0, 0, 1] < distance[0, 0, 2]
    assert torch.equal(order, ids)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_reference_scores_and_routing_match_no_amp(dtype):
    rng = torch.Generator().manual_seed(31)
    samples = torch.randn(2, 128, 32, generator=rng).to(dtype)
    centers = torch.randn(2, 16, 32, generator=rng).to(dtype)
    centers[1].zero_()
    weights = torch.full((2, 16), 8)
    ids = torch.arange(128).expand(2, -1)
    caps = (32,) * 4

    def run():
        return (
            cosine_proxy_scores_reference(samples, centers, weights, caps),
            node_split_reference(samples, ids, centers, weights, caps),
            node_split_reference(samples, ids, centers, weights, caps,
                                 aggregation="max", update_rule="medoid"),
        )

    expected = run()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = run()
    assert actual[0].dtype == torch.float32
    assert torch.isfinite(actual[0]).all()
    for got, baseline in zip(actual, expected):
        assert torch.equal(got, baseline)


def test_only_internal_distance_is_reused_across_inference_modes():
    cache = {}
    controller = SimpleNamespace(rope_sol_key_clustering_static=cache)

    @with_reblock_workspace
    def run(controller, x):
        return _cosine_distances(unit(x)), cosine_split_scores(x, x, -x)

    x = torch.eye(8)[None]
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        distance, scores = run(controller, x)
    with torch.no_grad():
        next_distance, next_scores = run(controller, torch.zeros_like(x[:, :4]))
    assert distance.data_ptr() == next_distance.data_ptr()
    assert torch.equal(next_distance, torch.ones_like(next_distance))
    assert torch.equal(scores, -2 * x)
    assert torch.equal(next_scores, torch.zeros_like(next_scores))
    assert len(cache) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("landmarks", [32, 256])
def test_cuda_fast_proxy_amp_matches_explicit_fp16_scoring(landmarks):
    from h3_sparse_attention.landmark_v2_cosine_fast import build_cosine_directions, fused_cosine_scores

    rng = torch.Generator(device="cuda").manual_seed(42)
    samples = torch.randn(2, 512, 128, device="cuda", dtype=torch.bfloat16, generator=rng)
    centers = samples[:, :landmarks].contiguous()
    centers[0].zero_()
    centers[0, 0, 0] = centers[0, 3, 1] = 1.
    centers[0, 1:3, 0] = -1.
    centers[0, 1, 1] = .01
    weights = torch.full((2, landmarks), 512 // landmarks, device="cuda")
    caps = (64,) * 8

    def run():
        directions, normalized, active = build_cosine_directions(
            centers, weights, caps, return_partition=True)
        scores = fused_cosine_scores(samples, directions.contiguous(), mode="fp16")
        return directions, normalized, active, scores

    expected = run()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = run()
    for got, baseline in zip(actual, expected):
        assert torch.equal(got, baseline)
