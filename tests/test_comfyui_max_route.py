"""Check independent-max against explicit intersections in original token space."""

import math

import pytest
import torch

import comfyui_max_route as route


def _oracle(q, k, qp, kp, blocks, budget):
    """Score every block pair with Python sets and pack the winners using bitwise OR."""
    batch, tokens, heads, dim = q.shape
    scale = math.log2(math.e) / math.sqrt(dim)
    total = math.ceil(tokens / 64)
    result = torch.zeros(batch, heads, total, math.ceil(total / 32), dtype=torch.int64)
    for b in range(batch):
        for h in range(heads):
            qs, ks = q[b, :, h].double(), k[b, :, h].double()
            qids, kids = (perm[b, h, :64 * blocks].long().reshape(blocks, 64) for perm in (qp, kp))
            # The fixture has integer centroids, so BF16 rounding cannot change the ranking.
            means = (qs[qids].mean(1) @ ks[kids].mean(1).T * scale).tolist()
            paired = ((qs * ks).sum(-1) * scale - 12).tolist()
            key_sets = [set(row) for row in kids.tolist()]
            for i, row in enumerate(qids.tolist()):
                query_set = set(row)
                scores = means[i]
                for j, key_set in enumerate(key_sets):
                    for token in query_set & key_set:
                        scores[j] = max(scores[j], paired[token])
                order = sorted(range(blocks), key=scores.__getitem__, reverse=True)
                assert scores[order[budget - 1]] > scores[order[budget]]
                for j in order[:budget]:
                    result[b, h, i, j // 32] |= 1 << (j % 32)
    return result.int()


def _example(blocks, index_dtype):
    # Two role tails together exceed a full block. Conditioning follows the video.
    complete = 64 * blocks
    video = complete + 81
    q = torch.zeros(2, video + 70, 2, 128, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    qp = torch.empty(2, 2, video, dtype=index_dtype)
    rng = torch.Generator().manual_seed(543)
    for b in range(2):
        for h in range(2):
            qp[b, h] = torch.randperm(video, generator=rng)
    kp = qp.roll(13, dims=-1)
    for b in range(2):
        for h in range(2):
            qi, ki = qp[b, h].long(), kp[b, h].long()
            q[b, qi, h, 0] = 1
            q[b, qi[256:320], h, 0] = -1
            ranks = (torch.arange(blocks) + 5 * b + h) % blocks
            k[b, ki[:complete], h, 0] = ranks.repeat_interleave(64).bfloat16()

            # Opposite signs within each block leave both centroids unchanged.
            # Repeated matches for one K block must keep the strongest peak.
            for pos, peak in [(0, 160), (4, 8), (64, 124), (128, 124), (complete - 2, 512)]:
                pair = qi[pos:pos + 2]
                q[b, pair, h, 1] = torch.tensor([1, -1], dtype=q.dtype)
                k[b, pair, h, 1] = torch.tensor([peak, -peak], dtype=k.dtype)
            # Same packed index but different original tokens must never match.
            q[b, qi[192:194], h, 2] = torch.tensor([64, -64], dtype=q.dtype)
            k[b, ki[192:194], h, 2] = torch.tensor([64, -64], dtype=k.dtype)
    return q, k, qp, kp


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
        reason="Triton route requires a BF16 CUDA device",
    )),
])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_independent_max_mask_matches_original_token_oracle(device, index_dtype, monkeypatch):
    blocks, budget = 34, 3
    inputs = _example(blocks, index_dtype)
    expected = _oracle(*inputs, blocks, budget)
    first = expected[0, 0]
    assert first[0].tolist() == [1, 3]  # K0 replaces K31 alongside K32 and K33.
    # 125 and 126 straddle the K31 cutoff of 31 + 12 * sqrt(128) / log2(e).
    assert first[1].tolist() == [-(1 << 31), 3]
    assert first[2].tolist() == [1 << 2, 3]
    assert first[3].tolist() == first[1].tolist()  # Packed-index decoy.
    assert first[4].tolist() == [7, 0]  # Negative query centroid.
    assert first[blocks - 1].tolist() == first[1].tolist()  # K suffix excluded.
    assert expected[0, 1, 3].tolist() == [-(1 << 30), 1]  # Both bits 30 and 31.

    # Force multiple score slices with a final partial slice.
    monkeypatch.setattr(route, "_SCORE_ELEMENTS", 4 * blocks * 5)
    actual = route.independent_max_mask(
        *(x.to(device) for x in inputs), sparse_blocks=blocks, budget=budget,
    )
    assert actual.is_contiguous() and actual.device.type == device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
