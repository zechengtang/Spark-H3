import dataclasses

import pytest
import torch

from h3_sparse_attention.landmark_direction import landmark_direction_factors
from h3_sparse_attention.mahalanobis_kmeans import (
    batched_cross_metric_factors,
    batched_noncentered_metric_factor,
    estimate_noncentered_second_moment,
    flat64_midpoint_sample_indices,
)
from h3_sparse_attention.landmark_tree_v2 import PreparedLandmarkTreeV2Permutation
from h3_sparse_attention.processor import H3SparseAttentionConfig, PackedLayout, _Controller
from h3_sparse_attention.spark_integration import (
    _landmark_tree_v2_combined_permutations,
    _landmark_tree_v2_qk_block_permutations,
    _required_reblock_m2_side,
)


def _direct_m2(x):
    x = x.float()
    return x.transpose(-1, -2) @ x / x.shape[-2]


@pytest.mark.parametrize(
    ("samples_per_block", "expected_first_block"),
    [(1, [32]), (2, [16, 48]), (4, [8, 24, 40, 56])],
)
def test_flat64_midpoint_indices_are_deterministic_real_unique(
    samples_per_block, expected_first_block
):
    indices, weights = flat64_midpoint_sample_indices(
        69, samples_per_block, device="cpu"
    )
    assert indices[:samples_per_block].tolist() == expected_first_block
    assert indices.unique().numel() == indices.numel()
    assert int(indices.min()) >= 0 and int(indices.max()) < 69
    assert torch.isclose(weights.sum(), torch.tensor(1.0))
    # The five-token tail follows the same formula and uses real token ids.
    tail_count = min(samples_per_block, 5)
    expected_tail = [64 + ((2 * j + 1) * 5) // (2 * tail_count)
                     for j in range(tail_count)]
    assert indices[-tail_count:].tolist() == expected_tail


def test_flat64_block_mean_matches_weighted_formula_with_tail():
    torch.manual_seed(1)
    x = torch.randn(2, 69, 5, dtype=torch.bfloat16)
    actual, diagnostics = estimate_noncentered_second_moment(
        x, "flat64_block_mean"
    )
    first = x[:, :64].float().mean(1)
    tail = x[:, 64:].float().mean(1)
    expected = (
        (64 / 69) * first.unsqueeze(2) @ first.unsqueeze(1)
        + (5 / 69) * tail.unsqueeze(2) @ tail.unsqueeze(1)
    )
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert diagnostics["flat64_blocks"] == 2


@pytest.mark.parametrize("count", [1, 2, 4])
def test_flat64_midpoint_moment_matches_explicit_weighted_formula(count):
    torch.manual_seed(2)
    x = torch.randn(2, 71, 6)
    estimator = f"flat64_midpoint_{count}"
    actual, diagnostics = estimate_noncentered_second_moment(x, estimator)
    indices, weights = flat64_midpoint_sample_indices(71, count, device="cpu")
    selected = x.index_select(1, indices).float()
    expected = selected.transpose(1, 2) @ (selected * weights[None, :, None])
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert diagnostics["sample_indices"].tolist() == indices.tolist()


def test_flat64_mean_diag_has_exact_full_m2_diagonal():
    torch.manual_seed(3)
    x = torch.randn(3, 131, 7, dtype=torch.bfloat16)
    actual, diagnostics = estimate_noncentered_second_moment(x, "flat64_mean_diag")
    exact = _direct_m2(x)
    torch.testing.assert_close(
        actual.diagonal(dim1=-2, dim2=-1),
        exact.diagonal(dim1=-2, dim2=-1),
        rtol=2e-6,
        atol=2e-6,
    )
    assert diagnostics["flat64_blocks"] == 3


def test_full_chunked_matches_direct_fp32_reference():
    torch.manual_seed(4)
    x = torch.randn(2, 137, 9, dtype=torch.bfloat16)
    actual, diagnostics = estimate_noncentered_second_moment(
        x, "full", full_chunk_size=17
    )
    torch.testing.assert_close(actual, _direct_m2(x), rtol=2e-6, atol=2e-6)
    assert diagnostics["sample_count"] == 137
    assert diagnostics["full_chunk_size"] == 17


def test_hilbert_estimator_uses_supplied_indices():
    torch.manual_seed(5)
    x = torch.randn(2, 20, 4)
    indices = torch.tensor([1, 6, 12, 19])
    actual, diagnostics = estimate_noncentered_second_moment(
        x, "hilbert_midpoint", sample_indices=indices
    )
    torch.testing.assert_close(actual, _direct_m2(x[:, indices]))
    assert torch.equal(diagnostics["sample_indices"], indices)


def test_landmark_direction_default_path_is_unchanged_and_sides_are_identity():
    torch.manual_seed(6)
    q = torch.randn(2, 40, 8, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    indices = torch.tensor([1, 9, 17, 25, 33])
    legacy = landmark_direction_factors(q, k, indices)
    explicit = landmark_direction_factors(
        q, k, indices, m2_estimator="hilbert_midpoint", m2_side="both"
    )
    assert torch.equal(legacy[0], explicit[0])
    assert torch.equal(legacy[1], explicit[1])

    query_factor, key_factor = landmark_direction_factors(
        q, k, indices, m2_estimator="full", m2_side="query"
    )
    identity = torch.eye(8).expand(2, -1, -1)
    assert torch.equal(query_factor, identity)
    assert not torch.equal(key_factor, identity)


def test_single_metric_factor_is_bitwise_joint_factor_slice():
    torch.manual_seed(61)
    q = torch.randn(3, 73, 8, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    indices = torch.tensor([1, 9, 17, 31, 48, 63, 71])
    joint_query, joint_key = batched_cross_metric_factors(
        q, k, indices, key_centered=False
    )
    assert torch.equal(
        batched_noncentered_metric_factor(q, indices), joint_query
    )
    assert torch.equal(
        batched_noncentered_metric_factor(k, indices), joint_key
    )


@pytest.mark.parametrize(
    ("side", "query_constructed", "key_constructed"),
    [
        ("none", False, False),
        ("query", False, True),
        ("key", True, False),
        ("both", True, True),
    ],
)
def test_m2_side_constructs_only_the_required_opposite_moment(
    side, query_constructed, key_constructed
):
    torch.manual_seed(7)
    q = torch.randn(2, 67, 6)
    k = torch.randn_like(q)
    indices = torch.tensor([5, 21, 42, 63])
    _, _, diagnostics = landmark_direction_factors(
        q,
        k,
        indices,
        m2_estimator="full",
        m2_side=side,
        return_diagnostics=True,
    )
    assert diagnostics["query"]["constructed"] is query_constructed
    assert diagnostics["key"]["constructed"] is key_constructed


def test_config_defaults_and_experiment_validation():
    baseline = H3SparseAttentionConfig.spark(20)
    assert baseline.landmark_tree_v2_m2_side == "both"
    assert baseline.landmark_tree_v2_m2_estimator == "hilbert_midpoint"
    assert baseline.landmark_tree_v2_proxy_iterations == 2
    assert baseline.landmark_tree_v2_proxy_seed_rule == "farthest_pair"
    assert baseline.landmark_tree_v2_proxy_update_rule == "mean"
    assert baseline.landmark_tree_v2_landmark_mode == "midpoint"
    assert not hasattr(baseline, "landmark_tree_v2_landmark_compression")
    assert baseline.landmark_tree_v2_layout_reuse == "q_from_k"
    assert dataclasses.asdict(H3SparseAttentionConfig.spark(
        20,
        landmark_tree_v2_m2_side="none",
        landmark_tree_v2_m2_estimator="full",
        landmark_tree_v2_proxy_iterations=0,
        landmark_tree_v2_proxy_seed_rule="endpoint_order",
        landmark_tree_v2_proxy_update_rule="medoid",
        landmark_tree_v2_layout_reuse="q_from_k",
    ))

    with pytest.raises(ValueError, match="m2_estimator"):
        H3SparseAttentionConfig.spark(20, landmark_tree_v2_m2_estimator="bad")


@pytest.mark.parametrize(
    ("layout_reuse", "requested", "required"),
    [
        ("independent", "both", "both"),
        ("independent", "query", "query"),
        ("q_from_k", "both", "key"),
        ("q_from_k", "key", "key"),
        ("q_from_k", "query", "none"),
        ("q_from_k", "none", "none"),
        ("k_from_q", "both", "query"),
        ("k_from_q", "query", "query"),
        ("k_from_q", "key", "none"),
        ("k_from_q", "none", "none"),
    ],
)
def test_shared_layout_only_requires_source_feature_m2(
    layout_reuse, requested, required
):
    assert _required_reblock_m2_side(requested, layout_reuse) == required


def test_default_spark_reuses_the_independent_key_order():
    # Include a partial block so the comparison covers the protected tail.
    n = 2051
    ids = torch.arange(n)
    positions = torch.stack((ids * 0, ids * 0, ids), dim=1)
    layout = PackedLayout(ids, ids, (1, 1, n), n, n, positions)
    generator = torch.Generator().manual_seed(107)
    q, k = torch.randn(2, 1, n, 2, 128, generator=generator, dtype=torch.bfloat16)

    def plan(**options):
        controller = _Controller(H3SparseAttentionConfig.spark(**options))
        return _landmark_tree_v2_qk_block_permutations(controller, q, k, layout)

    qp, qi, kp, ki, _, _ = plan()
    old_qp, _, old_kp, old_ki, _, _ = plan(landmark_tree_v2_layout_reuse="independent")
    assert not torch.equal(old_qp, old_kp)
    # The planner returns reshaped views of the same underlying indices.
    assert qp.is_set_to(kp)
    assert qi.is_set_to(ki)
    assert torch.equal(kp, old_kp)
    assert torch.equal(ki, old_ki)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_legacy_mean_group2_still_builds_reblock_plan():
    grid = (1, 32, 64)
    tokens = 2048
    ids = torch.arange(tokens, device="cuda")
    positions = torch.stack(
        torch.meshgrid(
            *(torch.arange(size, device="cuda") for size in grid), indexing="ij"
        ), dim=-1,
    ).reshape(tokens, 3)
    layout = PackedLayout(ids, ids.clone(), grid, tokens, tokens, positions)
    torch.manual_seed(106)
    query = torch.randn(1, tokens, 1, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    config = H3SparseAttentionConfig.spark(
        20, landmark_tree_v2_landmark_mode="mean",
        landmark_tree_v2_group_size=2,
    )
    plan, _, permutation, inverse = _landmark_tree_v2_combined_permutations(
        _Controller(config), query, key, layout
    )
    expected = ids.expand_as(permutation)
    assert plan.landmark_mode == "mean"
    assert torch.equal(permutation.sort(1).values, expected)
    assert torch.equal(inverse.gather(1, permutation), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("layout_reuse", ["q_from_k", "k_from_q"])
def test_shared_layout_aliases_qk_indices_without_duplicate_storage(layout_reuse):
    grid = (1, 32, 64)
    tokens = 2048
    ids = torch.arange(tokens, device="cuda")
    positions = torch.stack(
        torch.meshgrid(
            *(torch.arange(size, device="cuda") for size in grid), indexing="ij"
        ), dim=-1,
    ).reshape(tokens, 3)
    layout = PackedLayout(ids, ids.clone(), grid, tokens, tokens, positions)
    torch.manual_seed(107)
    query = torch.randn(1, tokens, 1, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    config = H3SparseAttentionConfig.spark(
        20, landmark_tree_v2_layout_reuse=layout_reuse
    )
    controller = _Controller(config)

    # The third call exercises the captured CUDA-graph path.  Record the input
    # passed into the second run to verify that capture consumes the producer's
    # fixed buffer directly rather than cloning another full transformed input.
    capture_input = {}
    for call in range(3):
        query_perm, query_inv, key_perm, key_inv, _, _ = (
            _landmark_tree_v2_qk_block_permutations(
                controller, query, key, layout
            )
        )
        if call == 0:
            plan = next(
                value
                for value in controller.rope_sol_key_clustering_static.values()
                if isinstance(value, PreparedLandmarkTreeV2Permutation)
            )
            original_run = plan.run

            def record_capture_input(samples, *args, **kwargs):
                capture_input["data_ptr"] = samples.data_ptr()
                return original_run(samples, *args, **kwargs)

            plan.run = record_capture_input

    assert plan.graph_active
    assert capture_input["data_ptr"] == plan.graph_input.data_ptr()
    assert query_perm.data_ptr() == key_perm.data_ptr()
    assert query_inv.data_ptr() == key_inv.data_ptr()
    assert query_perm.shape == (1, 1, tokens)
    assert query_inv.shape == (1, 1, tokens)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("layout_reuse", ["q_from_k", "k_from_q"])
@pytest.mark.parametrize("m2_side", ["both", "query", "key", "none"])
@pytest.mark.parametrize("m2_estimator", ["hilbert_midpoint", "full"])
@pytest.mark.parametrize("tokens", [2048, 2061])
def test_shared_layout_matches_independent_source_bitwise(
    layout_reuse, m2_side, m2_estimator, tokens
):
    grid = (1, 1, tokens)
    ids = torch.arange(tokens, device="cuda")
    positions = torch.stack(
        torch.meshgrid(
            *(torch.arange(size, device="cuda") for size in grid), indexing="ij"
        ), dim=-1,
    ).reshape(tokens, 3)
    layout = PackedLayout(ids, ids.clone(), grid, tokens, tokens, positions)
    torch.manual_seed(109)
    query = torch.randn(1, tokens, 2, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)

    independent = _landmark_tree_v2_combined_permutations(
        _Controller(H3SparseAttentionConfig.spark(
            20,
            landmark_tree_v2_layout_reuse="independent",
            landmark_tree_v2_m2_side=m2_side,
            landmark_tree_v2_m2_estimator=m2_estimator,
        )),
        query,
        key,
        layout,
        expand_shared=False,
    )
    shared = _landmark_tree_v2_combined_permutations(
        _Controller(H3SparseAttentionConfig.spark(
            20,
            landmark_tree_v2_layout_reuse=layout_reuse,
            landmark_tree_v2_m2_side=m2_side,
            landmark_tree_v2_m2_estimator=m2_estimator,
        )),
        query,
        key,
        layout,
        expand_shared=False,
    )
    source = slice(0, 2) if layout_reuse == "q_from_k" else slice(2, 4)
    assert torch.equal(shared[2], independent[2][source])
    assert torch.equal(shared[3], independent[3][source])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_zero_remainder_unweighted_shared_layout_skips_all_m2_and_captures_graph(
    monkeypatch,
):
    import h3_sparse_attention.landmark_direction as landmark_direction

    grid = (1, 32, 64)
    tokens = 2048
    ids = torch.arange(tokens, device="cuda")
    positions = torch.stack(
        torch.meshgrid(
            *(torch.arange(size, device="cuda") for size in grid), indexing="ij"
        ), dim=-1,
    ).reshape(tokens, 3)
    layout = PackedLayout(ids, ids.clone(), grid, tokens, tokens, positions)
    torch.manual_seed(110)
    query = torch.randn(1, tokens, 1, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    controller = _Controller(H3SparseAttentionConfig.spark(
        20,
        landmark_tree_v2_layout_reuse="q_from_k",
        landmark_tree_v2_m2_side="none",
    ))
    calls = []
    original = landmark_direction.landmark_direction_factors

    def record(*args, **kwargs):
        calls.append(kwargs.get("m2_side"))
        return original(*args, **kwargs)

    monkeypatch.setattr(landmark_direction, "landmark_direction_factors", record)
    for _ in range(3):
        _landmark_tree_v2_combined_permutations(
            controller, query, key, layout, expand_shared=False
        )
    plan = next(
        value
        for value in controller.rope_sol_key_clustering_static.values()
        if isinstance(value, PreparedLandmarkTreeV2Permutation)
    )
    assert calls == []
    assert plan.graph_active


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_shared_weighted_source_reuses_transform_for_frozen_tail(monkeypatch):
    import h3_sparse_attention.landmark_direction as landmark_direction

    grid = (1, 1, 2061)
    tokens = 2061
    ids = torch.arange(tokens, device="cuda")
    positions = torch.stack(
        torch.meshgrid(
            *(torch.arange(size, device="cuda") for size in grid), indexing="ij"
        ), dim=-1,
    ).reshape(tokens, 3)
    layout = PackedLayout(ids, ids.clone(), grid, tokens, tokens, positions)
    torch.manual_seed(111)
    query = torch.randn(1, tokens, 1, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    controller = _Controller(H3SparseAttentionConfig.spark(
        20,
        landmark_tree_v2_layout_reuse="q_from_k",
        landmark_tree_v2_m2_side="key",
    ))
    calls = []
    original = landmark_direction.landmark_single_direction_factor

    def record(*args, **kwargs):
        calls.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(landmark_direction, "landmark_single_direction_factor", record)
    _landmark_tree_v2_combined_permutations(
        controller, query, key, layout, expand_shared=False
    )
    assert calls == ["key"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_direct_graph_input_capture_failure_falls_back_to_eager(monkeypatch):
    grid = (1, 16, 64)
    tokens = 1024
    ids = torch.arange(tokens, device="cuda")
    positions = torch.stack(
        torch.meshgrid(
            *(torch.arange(size, device="cuda") for size in grid), indexing="ij"
        ), dim=-1,
    ).reshape(tokens, 3)
    layout = PackedLayout(ids, ids.clone(), grid, tokens, tokens, positions)
    torch.manual_seed(108)
    query = torch.randn(1, tokens, 1, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    controller = _Controller(H3SparseAttentionConfig.spark(20))

    first = _landmark_tree_v2_qk_block_permutations(
        controller, query, key, layout
    )
    plan = next(
        value
        for value in controller.rope_sol_key_clustering_static.values()
        if isinstance(value, PreparedLandmarkTreeV2Permutation)
    )

    def fail_capture():
        raise RuntimeError("injected graph capture failure")

    monkeypatch.setattr(torch.cuda, "CUDAGraph", fail_capture)
    second = _landmark_tree_v2_qk_block_permutations(
        controller, query, key, layout
    )

    assert plan._graph_failed
    assert not plan.graph_active
    assert plan._static_input is None
    for expected, actual in zip(first[:4], second[:4]):
        assert torch.equal(expected, actual)
