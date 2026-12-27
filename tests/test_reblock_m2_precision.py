"""Reblock M2 must keep FP32 Gram products under an enclosing autocast."""

import pytest
import torch

from h3_sparse_attention.landmark_direction import (
    landmark_direction_factors,
    landmark_single_direction_factor,
)
from h3_sparse_attention.mahalanobis_kmeans import (
    M2_ESTIMATORS,
    estimate_noncentered_second_moment,
    hilbert_midpoint_sample_indices,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_hilbert_factors_match_fp32_with_outer_autocast(device, dtype, monkeypatch):
    monkeypatch.setenv("H3_METRIC_FACTOR", "cholesky")
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            pytest.skip("CUDA BF16 required")
    ids = hilbert_midpoint_sample_indices((8, 32, 32), 128, device="cpu").to(device)
    gen = torch.Generator().manual_seed(2026)
    q = torch.randn(1, 8192, 128, generator=gen, dtype=dtype).to(device)
    k = torch.ones_like(q)  # In BF16 the diagonal 1 + 0.001 rounds back to 1.

    def factors():
        return (
            landmark_single_direction_factor(q, k, ids, "key"),
            landmark_single_direction_factor(q, k, ids, "query"),
            *landmark_direction_factors(q, k, ids),
        )

    expected = [factor.clone() for factor in factors()]
    with torch.autocast(device, dtype=dtype):
        actual = factors()
        assert torch.is_autocast_enabled(device)
    for result, reference in zip(actual, expected):
        assert result.dtype == torch.float32
        assert torch.isfinite(result).all()
        assert torch.equal(result, reference)
    constant = actual[1].double()
    torch.testing.assert_close(
        constant @ constant.mT,
        torch.ones_like(constant) + 0.001 * torch.eye(128, device=device),
        rtol=1e-5, atol=2e-6,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("estimator", M2_ESTIMATORS)
def test_estimator_preserves_fp32_even_for_short_tail_blocks(dtype, estimator):
    gen = torch.Generator().manual_seed(64)
    samples = torch.randn(2, 3, 135, 8, generator=gen, dtype=dtype)
    kwargs = dict(
        sample_indices=torch.arange(0, 135, 3), full_chunk_size=17
    )
    reference = estimate_noncentered_second_moment(samples.float(), estimator, **kwargs)[0].clone()
    with torch.autocast("cpu", dtype=dtype):
        actual, _ = estimate_noncentered_second_moment(samples, estimator, **kwargs)
    assert actual.dtype == torch.float32
    assert torch.equal(actual, reference)
