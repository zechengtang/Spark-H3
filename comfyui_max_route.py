"""External BF16 reference for validating native independent-max routing.

Use BF16 centroid products in the original (uncentered) key space. Only
same-position pairs can raise a score. The Kitchen exact and reweight
kernels consume complementary subsets via exact_mask in reference tests.
The ComfyUI node uses native INT8 scoring, diagonal correction and Top-K.
"""
from __future__ import annotations

import math

import torch

_BLOCK = 64
_DIM = 128
_SCALE = math.log2(math.e) / math.sqrt(_DIM)
_SCORE_ELEMENTS = 32 * 1024 * 1024


def _reference_features(q, k, qp, kp, blocks):
    """Small CPU reference for validation without a CUDA installation."""
    n = blocks * _BLOCK
    def gather(x, indices):
        return x.transpose(1, 2).gather(2, indices[..., :n, None].long().expand(-1, -1, -1, _DIM))

    def means(x):
        return x.unflatten(2, (blocks, _BLOCK)).float().mean(3).bfloat16()

    qs = gather(q, qp)
    diag = (qs.float() * gather(k, qp).float()).sum(-1) * _SCALE - 12.0
    owner = torch.full_like(kp, -1, dtype=torch.int32)
    block_ids = torch.arange(n, dtype=torch.int32) // _BLOCK
    owner.scatter_(2, kp[..., :n].long(), block_ids.expand_as(kp[..., :n]))
    return means(qs), means(gather(k, kp)), diag, owner


def _cuda_features(q, k, qp, kp, blocks):
    # Keep the dense Q/K carriers in their existing order. Store two small
    # centroid tables, one scalar per matched pair and an inverse block map.
    batch, tokens, heads, _ = q.shape
    qm = q.new_empty((batch, heads, blocks, _DIM))
    km = torch.empty_like(qm)
    diag = q.new_empty((batch, heads, blocks * _BLOCK), dtype=torch.float32)
    owners = torch.full_like(kp, -1, dtype=torch.int32)
    _features[(blocks, heads, batch)](
        q, k, qp, kp, qm, km, diag, owners, tokens, qp.size(-1), blocks, heads,
        SCALE=_SCALE, num_warps=4,
    )
    return qm, km, diag, owners


@torch.no_grad()
def independent_max_mask(q, k, qp, kp, *, sparse_blocks: int, budget: int):
    """Return a contiguous [B,H,NTB,ceil(NTB/32)] int32 exact-selection mask.

    qp and kp map each packed video position to its pre-Reblock position.
    Only complete blocks compete. In sep-video the two roles' tails can
    together exceed 64 tokens, so the caller provides the prefix length.
    """
    if q.ndim != 4 or k.shape != q.shape or q.shape[-1] != _DIM:
        raise ValueError("independent-max requires matching BTHD Q/K with head_dim=128")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or k.device != q.device:
        raise ValueError("independent-max requires BF16 Q/K on the same device")
    if not q.is_contiguous() or not k.is_contiguous():
        raise ValueError("independent-max requires contiguous Q/K")
    batch, tokens, heads, _ = q.shape
    if qp is None or kp is None or qp.ndim != 3 or qp.shape != kp.shape or qp.shape[:2] != (batch, heads):
        raise ValueError("independent-max requires Q/K permutations [B,H,video_tokens]")
    if any(x.device != q.device or x.dtype not in (torch.int32, torch.int64) for x in (qp, kp)):
        raise ValueError("invalid independent-max permutation dtype or device")
    if not (1 <= budget <= sparse_blocks and sparse_blocks * _BLOCK <= qp.size(-1) <= tokens):
        raise ValueError("invalid independent-max budget or sparse prefix")

    qp, kp = qp.contiguous(), kp.contiguous()
    total = (tokens + _BLOCK - 1) // _BLOCK
    mask = torch.zeros((batch, heads, total, (total + 31) // 32), dtype=torch.int32, device=q.device)
    features = _cuda_features if q.is_cuda else _reference_features
    qm, km, diag, owners = features(q, k, qp, kp, sparse_blocks)
    # Limit the temporary FP32 score map even at long video lengths.
    step = max(1, _SCORE_ELEMENTS // (batch * heads * sparse_blocks))
    with torch.autocast(device_type=q.device.type, enabled=False):
        for start in range(0, sparse_blocks, step):
            stop = min(start + step, sparse_blocks)
            scores = (qm[:, :, start:stop] @ km.transpose(-1, -2)).float().mul_(_SCALE)
            rows = slice(start * _BLOCK, stop * _BLOCK)
            # One original token can be in a complete Q block but the K
            # suffix. It cannot promote any sparse K block. Duplicate owners
            # reduce by maximum, including the unmodified centroid score.
            owner = owners.gather(2, qp[..., rows].long())
            peaks = diag[..., rows].masked_fill(owner < 0, -torch.inf)
            shape = (batch, heads, stop - start, _BLOCK)
            scores.scatter_reduce_(-1, owner.clamp_min_(0).long().view(shape),
                                   peaks.view(shape), "amax", include_self=True)
            ids = scores.topk(budget, dim=-1, sorted=False).indices
            # Distinct selected bits make integer addition equivalent to OR.
            mask[:, :, start:stop].scatter_add_(-1, ids >> 5, 1 << (ids.int() & 31))
            del scores, ids
    return mask


# The route is imported lazily. CPU reference tests need no Triton installation.
if torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _features(Q, K, QP, KP, QM, KM, DIAG, OWNER, T, V, C, H, SCALE: tl.constexpr):
        block = tl.program_id(0)
        head = tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)
        bh = b * H + head
        t = block * 64 + tl.arange(0, 64)
        d = tl.arange(0, 128)
        qi = tl.load(QP + bh * V + t).to(tl.int64)
        ki = tl.load(KP + bh * V + t).to(tl.int64)
        qpos = ((b * T + qi) * H + head) * 128
        kpos = ((b * T + ki) * H + head) * 128
        q = tl.load(Q + qpos[:, None] + d[None, :]).to(tl.float32)
        k = tl.load(K + kpos[:, None] + d[None, :]).to(tl.float32)
        paired = tl.load(K + qpos[:, None] + d[None, :]).to(tl.float32)
        base = (bh * C + block) * 128 + d
        tl.store(QM + base, tl.sum(q, 0) * (1.0 / 64.0))
        tl.store(KM + base, tl.sum(k, 0) * (1.0 / 64.0))
        tl.store(OWNER + bh * V + ki, block)
        tl.store(DIAG + bh * C * 64 + t, tl.sum(q * paired, 1) * SCALE - 12.0)
