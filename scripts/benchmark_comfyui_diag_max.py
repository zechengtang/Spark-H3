#!/usr/bin/env python3
"""Compare three joint-video Spark routes on the same BF16 inputs and permutations.

    python scripts/benchmark_comfyui_diag_max.py --topk-ratio 0.2 --output result.json

Set CUDA_VISIBLE_DEVICES to one free GPU. Optional --input accepts a .pt tensor
dictionary or .safetensors containing q/k/v [B,T,H,128], already in video-first
order, and query_permutation/key_permutation (or qp/kp) [B,H,video_tokens].
Each permutation maps packed positions to original positions. Timing starts
after layout construction and includes route construction, exact attention,
Reweight and output restoration. Mask inspection and replay are untimed.
"""
from __future__ import annotations

import argparse
from importlib import metadata
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import median
import sys
import time
from unittest.mock import patch

import torch


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inputs(args):
    if args.input:
        if args.input.suffix == ".safetensors":
            from safetensors.torch import load_file
            data = load_file(args.input, device="cpu")
        else:
            data = torch.load(args.input, map_location="cpu", weights_only=True)
        q, k, v = (data[name] for name in ("q", "k", "v"))
        qp = data.get("query_permutation", data.get("qp"))
        kp = data.get("key_permutation", data.get("kp"))
    else:
        video = args.video_tokens
        shape = (args.batch, video + args.conditioning_tokens, args.heads, 128)
        rng = torch.Generator().manual_seed(args.seed)
        q, k, v = (torch.randn(shape, generator=rng, dtype=torch.bfloat16) for _ in range(3))
        # Add a nonzero centering offset and sparse, strong same-token peaks.
        q[..., :8].add_(0.5)
        k[..., :8].add_(1.)
        k[:, :video:13].copy_(q[:, :video:13])

        def shuffle():
            rows = [torch.randperm(video, generator=rng, dtype=torch.int32)
                    for _ in range(args.batch * args.heads)]
            return torch.stack(rows).view(args.batch, args.heads, video)

        qp, kp = shuffle(), shuffle()
    require(q.ndim == 4 and q.size(-1) == 128 and min(q.shape) > 0, "Expected BTHD with D=128")
    for x in (q, k, v):
        require(x.shape == q.shape and x.dtype == torch.bfloat16, "Expected matching BF16 Q/K/V")
        lo, hi = torch.aminmax(x)
        require(math.isfinite(lo) and math.isfinite(hi), "Nonfinite input")
    for p in (qp, kp):
        require(isinstance(p, torch.Tensor) and p.ndim == 3 and
                p.shape[:2] == (q.size(0), q.size(2)) and 128 <= p.size(-1) <= q.size(1)
                and p.dtype in (torch.int32, torch.int64), "Invalid video permutation shape or dtype")
        indices = torch.arange(p.size(-1), dtype=p.dtype)
        require(torch.equal(p.sort().values, indices.expand_as(p)), "Not a video permutation")
    require(qp.shape == kp.shape and qp.dtype == kp.dtype, "Expected matching Q/K permutations")
    return tuple(x.contiguous().cuda() for x in (q, k, v, qp, kp))


def capture(cuda, fn, shape):
    # On both supported wheels the sixth positional export is route_bits.
    # Keep a reference before nanobind consumes the DLPack capsule.
    exported = []
    wrap = cuda._wrap_for_dlpack

    def record(tensor):
        exported.append(tensor)
        return wrap(tensor)

    with patch.object(cuda, "_wrap_for_dlpack", record):
        out = fn()
    bits = exported[5]
    require(bits.shape == shape and bits.dtype == torch.int32, "Unexpected route_bits ABI")
    return out, bits.cpu()


def exact_rows(bits, blocks, budget):
    """Invert only the valid video bits. All other Reweight bits must be zero."""
    require(not bits[:, :, blocks:].count_nonzero(), "Suffix queries must be dense")
    valid = (1 << blocks) - 1
    rows = []
    for row in bits[:, :, :blocks].reshape(-1, bits.size(-1)).numpy():
        tail = int.from_bytes(row, "little")
        require(not tail & ~valid, "Suffix or padding routed to Reweight")
        selected = valid ^ tail
        require(selected.bit_count() == budget, "Unexpected exact block count")
        rows.append(selected)
    return rows


def overlap(a, b):
    require(len(a) == len(b) > 0, "Mismatched route lengths")
    common = sum((x & y).bit_count() for x, y in zip(a, b))
    selected = sum(x.bit_count() for x in a)
    changed = sum(x != y for x, y in zip(a, b))
    return dict(rows=len(a), changed_rows=changed, selected=selected, intersection=common,
                replaced=selected - common, overlap=common / selected,
                jaccard=common / (2 * selected - common))


def error(out, ref):
    # Bound FP32 temporary storage even for long real video sequences.
    parts = []
    for x, y in zip(out.flatten().split(1 << 20), ref.flatten().split(1 << 20)):
        x, y = x.float(), y.float()
        d = x - y
        parts.append(torch.stack((d.square().sum(), y.square().sum(), d.abs().max())))
    stats = torch.stack(parts).double()
    require(torch.isfinite(stats).all(), "Nonfinite attention output")
    d2, y2 = stats[:, :2].sum(0).tolist()
    return dict(relative_l2=math.sqrt(d2 / max(y2, 1e-30)), max_abs=stats[:, 2].max().item())


def measure(paths, warmup, repeats):
    orders = list(permutations(paths))
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for i in range(-warmup, repeats):
        sample = {"order": orders[i % len(orders)]}
        for name in sample["order"]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            t = time.perf_counter_ns()
            start.record()
            out = paths[name]()
            end.record()
            torch.cuda.synchronize()
            sample[name] = dict(wall_ms=(time.perf_counter_ns() - t) * 1e-6,
                                cuda_ms=start.elapsed_time(end),
                                peak_bytes=torch.cuda.max_memory_allocated() - baseline)
            del out
        if i >= 0:
            samples.append(sample)
    summary = {}
    for name in paths:
        summary[name] = {k: median(s[name][k] for s in samples) for k in ("cuda_ms", "wall_ms")}
        summary[name]["peak_bytes"] = max(s[name]["peak_bytes"] for s in samples)
    comparisons = {}
    for name in ("external_max", "native_mean"):
        metrics = {k + "_speedup": median(s[name][k] / s["native_max"][k] for s in samples)
                   for k in ("cuda_ms", "wall_ms")}
        metrics["peak_bytes_saved"] = summary[name]["peak_bytes"] - summary["native_max"]["peak_bytes"]
        comparisons["native_max_vs_" + name] = metrics
    return dict(medians_and_peak=summary, paired=comparisons, samples=samples)


@torch.no_grad()
def run(args):
    require(torch.cuda.device_count() == 1, "Expose one CUDA GPU using CUDA_VISIBLE_DEVICES")
    from spark_h3_kitchen.backends import cuda
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from comfyui_max_route import independent_max_mask

    require(getattr(cuda._C, "SPARK_DIAG_MAX_ABI", 0) >= 1, "Need a native diag_max wheel")
    q, k, v, qp, kp = inputs(args)
    batch, tokens, heads, _ = q.shape
    video = qp.size(-1)
    blocks, total = video // 64, (tokens + 63) // 64
    ratio = min(1., args.topk_blocks / blocks) if args.topk_blocks else args.topk_ratio
    # ComfyUI promotes a rounded full budget to 1. Kitchen otherwise clamps
    # _topk_count to at most blocks - 1. Do not compare different budgets.
    budget = max(1, round(blocks * ratio))
    if budget == blocks:
        ratio = 1.
    else:
        require(cuda._topk_count(blocks, ratio) == budget, "Kitchen and reference budgets differ")
    shape = (batch, heads, total, (total + 31) // 32)
    kwargs = dict(video_tokens=video, topk_ratio=ratio, sink_blocks=[blocks, total],
                  sink_q=[blocks, total], force_local_blocks=False, reweight=True,
                  query_permutation=qp, key_permutation=kp, tail_granularity=args.tail_granularity)

    def attention(**extra):
        return cuda.spark_attn(q, k, v, **kwargs, **extra)

    def external():
        if budget == blocks:
            return attention()
        mask = independent_max_mask(q, k, qp, kp, sparse_blocks=blocks, budget=budget)
        return attention(exact_mask=mask)

    paths = dict(external_max=external, native_mean=attention,
                 native_max=lambda: attention(diag_max=True))
    routes, errors = {}, {}
    ref, bits = capture(cuda, external, shape)
    routes["external_max"] = exact_rows(bits, blocks, budget)
    for name in ("native_mean", "native_max"):
        out, bits = capture(cuda, paths[name], shape)
        routes[name] = exact_rows(bits, blocks, budget)
        errors[name + "_vs_external_max"] = error(out, ref)
        if name == "native_max" and budget < blocks:
            # Replay the actual native decision through the external mask ABI.
            # This isolates numerical changes downstream of block selection.
            valid = torch.zeros_like(bits)
            valid[:, :, :blocks, :blocks // 32] = -1
            if blocks % 32:
                valid[:, :, :blocks, blocks // 32] = (1 << (blocks % 32)) - 1
            replay = attention(exact_mask=(valid ^ bits).cuda())
            require(torch.equal(out, replay), "Native output differs from its exact_mask replay")
            del replay
        del out
    del ref
    comparisons = {a + "_vs_" + b: overlap(routes[a], routes[b]) for a, b in (
        ("native_mean", "external_max"), ("native_max", "external_max"), ("native_max", "native_mean"))}
    if not args.input and blocks >= 32 and ratio <= 0.8:
        require(comparisons["native_max_vs_native_mean"]["changed_rows"],
                "Synthetic diagonal peaks did not change any selection")
    props = torch.cuda.get_device_properties(0)
    return dict(device=props.name, uuid=str(getattr(props, "uuid", "")), torch=str(torch.__version__),
                wheel=metadata.version("spark-h3-kitchen"), args=vars(args), shape=list(q.shape),
                video_tokens=video, candidates=blocks, video_tail=video % 64, selected=budget,
                realized_ratio=budget / blocks, route_overlap=comparisons, output_error=errors,
                native_max_mask_replay="bitwise_equal" if budget < blocks else "full_budget",
                timing=measure(paths, args.warmup, args.repeats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--video-tokens", type=int, default=16407)
    parser.add_argument("--conditioning-tokens", type=int, default=137)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=426)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--topk-ratio", type=float, default=.2)
    budget.add_argument("--topk-blocks", type=int)
    parser.add_argument("--tail-granularity", choices=("query", "block"), default="query")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12, help="Use multiples of six for balanced order")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.topk_ratio <= 1 or (args.topk_blocks is not None and args.topk_blocks < 1):
        parser.error("Choose a ratio in (0, 1] or a positive block count")
    if min(args.warmup, args.repeats, args.batch, args.heads) < 1 or args.conditioning_tokens < 0:
        parser.error("Need positive sizes, warmups and repeats, and nonnegative conditioning length")
    if args.video_tokens < 128:
        parser.error("Need two complete video blocks")
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, default=str, allow_nan=False, indent=2) + "\n")
    del report["timing"]["samples"]
    print(json.dumps(report, default=str, allow_nan=False, indent=2))
