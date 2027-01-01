#!/usr/bin/env python3
"""Validate architecture-specific spark-h3-kitchen wheels without installing."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from config import (
    ARCH, CAPABILITY, CUDA_TAG, ELF_ARCH, LOCAL_VERSION, PLATFORM,
    EXTENSION_SUFFIX, release_wheel, wheel_implementation,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_extension(wheel: Path, target: Path) -> Path:
    with zipfile.ZipFile(wheel) as archive:
        names = [name for name in archive.namelist()
                 if name.startswith("spark_h3_kitchen/backends/cuda/_C") and name.endswith(EXTENSION_SUFFIX)]
        if len(names) != 1:
            raise RuntimeError(f"{wheel.name}: expected one {EXTENSION_SUFFIX}, found {names}")
        archive.extractall(target)
    return target / names[0]


def require_native_symbols(extension) -> list[str]:
    required = (
        "spark_attn", "sol_attn_plan",
        "sol_producer_begin", "sol_producer_chunk",
    )
    missing = [name for name in required if not callable(getattr(extension, name, None))]
    if missing:
        raise RuntimeError(f"wheel lacks required native Spark APIs: {', '.join(missing)}")
    if getattr(extension, "SPARK_SEP_VIDEO_ABI", 0) < 1:
        raise RuntimeError("wheel lacks the native SPARK_SEP_VIDEO_ABI marker")
    if getattr(extension, "SPARK_EXACT_MASK_ABI", 0) < 1:
        raise RuntimeError("wheel lacks the native SPARK_EXACT_MASK_ABI marker")
    if getattr(extension, "SPARK_DIAG_MAX_ABI", 0) < 1:
        raise RuntimeError("wheel lacks the native SPARK_DIAG_MAX_ABI marker")
    return list(required)


def check_diag_max(spark_attn, identity) -> None:
    """Require a genuine Top-1 route change and check it against an explicit mask."""
    import torch

    q = torch.zeros((1, 256, 2, 128), device=identity.device, dtype=torch.bfloat16)
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    # Rolling K by one block puts the winning mean (original block 1) at
    # index 0. The opposite peaks in original block 0 cancel in the centroid
    # but each gives a diagonal score of 256 * log2(e)/sqrt(128) - 12.
    q[..., 0] = 1
    k[:, 64:128, :, 0] = 2
    for row, sign in ((0, 1), (1, -1)):
        q[:, row, :, 1] = k[:, row, :, 1] = 16 * sign
        v[:, row, :, 0] = sign
    kwargs = dict(video_tokens=256, topk_ratio=0.25, force_local_blocks=False,
                  query_permutation=identity, key_permutation=identity.roll(-64, -1))
    mean = spark_attn(q, k, v, **kwargs)
    corrected = spark_attn(q, k, v, diag_max=True, **kwargs)
    mask = torch.ones((1, 2, 4, 1), device=q.device, dtype=torch.int32)
    mask[:, :, 0] = 1 << 3
    expected = spark_attn(q, k, v, exact_mask=mask, **kwargs)
    if (not torch.isfinite(corrected).all() or torch.equal(mean, corrected)
            or not torch.equal(corrected, expected)):
        raise RuntimeError("invalid or ignored native Spark diag_max")


def child(wheel: Path) -> None:
    implementation = wheel_implementation(wheel.name)
    if implementation is None:
        raise RuntimeError(f"wrong {PLATFORM} {ARCH}/{CUDA_TAG} wheel name: {wheel.name}")
    # A loaded .pyd remains memory-mapped until this child process exits on
    # Windows, so TemporaryDirectory cannot remove it from inside the child.
    directory = tempfile.mkdtemp(prefix=f"spark-h3-{ARCH}-wheel-")
    try:
        target = Path(directory)
        extension = extract_extension(wheel, target)
        sys.path.insert(0, str(target))

        import torch
        import spark_h3_kitchen as kitchen
        from spark_h3_kitchen.backends import cuda
        from spark_h3_kitchen.backends.cuda import spark_attn

        distributions = list(importlib.metadata.distributions(path=[str(target)]))
        versions = [dist.version for dist in distributions if dist.metadata["Name"].lower() == "spark-h3-kitchen"]
        if len(versions) != 1:
            raise RuntimeError(f"could not identify wheel version: {versions}")
        version = versions[0]
        if version != f"{implementation}+{LOCAL_VERSION}":
            raise RuntimeError(f"wrong backend identity: {version}")
        if Path(cuda._C.__file__).resolve() != extension.resolve():
            raise RuntimeError("wheel audit imported a different CUDA extension")
        native_symbols = require_native_symbols(cuda._C)
        if not {"query_anchors", "reference_blocks"} <= inspect.signature(spark_attn).parameters.keys():
            raise RuntimeError("Spark attention lacks query_anchors support")
        if "exact_mask" not in inspect.signature(spark_attn).parameters:
            raise RuntimeError("Spark attention lacks exact_mask support")
        if "diag_max" not in inspect.signature(spark_attn).parameters:
            raise RuntimeError("Spark attention lacks diag_max support")
        if torch.version.cuda != "13.0" or torch.cuda.get_device_capability() != CAPABILITY:
            raise RuntimeError(
                f"expected CUDA 13.0 / {ARCH}, found {torch.version.cuda} / {torch.cuda.get_device_capability()}"
            )
        kitchen_functions = (
            kitchen.int8_attention,
            kitchen.prequantize_int8_attention,
            kitchen.int8_attention_from_prequantized,
        )
        if (
            not all(callable(function) for function in kitchen_functions)
            or not callable(kitchen.int8_attention_is_available)
            or not kitchen.int8_attention_is_available()
        ):
            raise RuntimeError("Kitchen INT8 attention is unavailable")

        torch.manual_seed(20261012)
        q = torch.randn((1, 256, 2, 128), device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        first = spark_attn(q, k, v, video_tokens=256, topk_ratio=0.5)
        second = spark_attn(q, k, v, video_tokens=256, topk_ratio=0.5)
        anchors = torch.stack([part.float().mean(dim=1) for part in q.chunk(2, dim=1)])
        separated = spark_attn(q, k, v, video_tokens=256, topk_ratio=0.5,
                               query_anchors=anchors, reference_blocks=2)
        # At a fixed 50% budget, changing only the two exact K blocks must
        # affect attention. A wrapper that ignores exact_mask would pass a
        # shape-only or repeatability check.
        identity = torch.arange(256, device=q.device, dtype=torch.int32).expand(1, 2, 256).contiguous()

        def masked(bits):
            mask = torch.full((1, 2, 4, 1), bits, device=q.device, dtype=torch.int32)
            return spark_attn(q, k, v, video_tokens=256, topk_ratio=0.5,
                              query_permutation=identity, key_permutation=identity,
                              query_inverse=identity, force_local_blocks=False, exact_mask=mask)

        left, right = masked(0b0011), masked(0b1100)
        torch.cuda.synchronize()
        if first.shape != q.shape or first.dtype != torch.bfloat16:
            raise RuntimeError(f"unexpected output: {first.shape} {first.dtype}")
        if not bool(torch.isfinite(first).all()) or not torch.equal(first, second):
            raise RuntimeError("native output is non-finite or non-deterministic")
        if separated.shape != q.shape or separated.dtype != q.dtype or not torch.isfinite(separated).all():
            raise RuntimeError("invalid Spark query_anchors output")
        if any(x.shape != q.shape or x.dtype != q.dtype or not torch.isfinite(x).all()
               for x in (left, right)) or torch.equal(left, right):
            raise RuntimeError("invalid or ignored Spark exact_mask")
        check_diag_max(spark_attn, identity)
        print(json.dumps({
            "version": version,
            "module": kitchen.__file__,
            "extension": str(extension),
            "shape": list(first.shape),
            "dtype": str(first.dtype),
            "finite": True,
            "repeat_bitwise": True,
            "kitchen_int8_attention": True,
            "query_anchors": True,
            "exact_mask": True,
            "diag_max": True,
            "native_symbols": native_symbols,
        }))
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheelhouse", type=Path, default=Path(__file__).parent / "wheelhouse")
    parser.add_argument("--report", type=Path, default=Path(__file__).parent / "wheel-validation.json")
    parser.add_argument("--child", type=Path)
    args = parser.parse_args()
    if args.child:
        child(args.child.resolve())
        return

    wheel = release_wheel(args.wheelhouse.resolve())
    with tempfile.TemporaryDirectory(prefix=f"spark-h3-{ARCH}-cuobjdump-") as directory:
        extension = extract_extension(wheel, Path(directory))
        dump = subprocess.check_output(
            ["cuobjdump", "--list-elf", str(extension)],
            text=True, encoding="utf-8", errors="replace", stderr=subprocess.STDOUT,
        )
    architectures = sorted(set(re.findall(r"sm_\d+", dump)))
    if architectures != [ELF_ARCH]:
        raise RuntimeError(f"{wheel.name}: expected only {ELF_ARCH}, found {architectures}")
    raw = subprocess.check_output(
        [sys.executable, str(Path(__file__).resolve()), "--child", str(wheel)],
        text=True, encoding="utf-8", errors="replace",
    )
    smoke = json.loads(raw.strip().splitlines()[-1])
    result = {
        "wheel": str(wheel),
        "sha256": sha256(wheel),
        "architectures": architectures,
        "cubin_count": sum("ELF file" in line for line in dump.splitlines()),
        "smoke": smoke,
    }
    print(f"PASS {wheel.name} sha256={result['sha256']}")
    report = {"valid": True, "architecture": ARCH, "cuda_tag": CUDA_TAG,
              "platform": PLATFORM, "wheels": [result]}
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"REPORT {args.report.resolve()}")


if __name__ == "__main__":
    main()
