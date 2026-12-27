"""Build the isolated Spark-H3 kitchen backend.

This module is intentionally usable on Linux and Windows.  The custom-node
installer imports it for its source fallback, while maintainers use the CLI to
produce release wheels.  The output distribution and import namespace are
``spark-h3-kitchen`` and ``spark_h3_kitchen``; the official ``comfy-kitchen``
installation is never replaced.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from .package_manager import install_command, wheel_command
else:
    # Windows embeddable Python can omit the script directory under ._pth isolation.
    _script_dir = str(Path(__file__).resolve().parent)
    if not sys.path or sys.path[0] != _script_dir:
        sys.path.insert(0, _script_dir)
    from package_manager import install_command, wheel_command

KITCHEN_SOURCE = "https://github.com/Comfy-Org/comfy-kitchen.git"
KITCHEN_IMPLEMENTATION_TARGETS = {
    "0.2.37": {
        "tag": "v0.2.37",
        "revision": "be003b7c23c5b01328657955b8bc5d3f073d868e",
        "patch": "comfy-kitchen-spark-v0.2.36.patch",
        "submodules": ("cutlass", "flash-attention"),
    },
    "0.2.45": {
        "tag": "v0.2.45",
        "revision": "ad95d1c60679cc449d42258892885935eef7d591",
        "patch": "comfy-kitchen-spark-v0.2.45.patch",
        "submodules": ("cutlass",),
    },
}
DEFAULT_KITCHEN_IMPLEMENTATION = "0.2.37"
DEFAULT_ARCHITECTURE = "sm120"
DEFAULT_CUDA_TAG = "cu130"
ARCHITECTURES = {
    "sm86": {"capability": (8, 6), "cuda_archs": "86"},
    "sm89": {"capability": (8, 9), "cuda_archs": "89"},
    "sm120": {"capability": (12, 0), "cuda_archs": "120f"},
}
MINIMUM_CUDA_TAG = 130
# Retain the public constant for existing SM120 release automation.
SPARK_LOCAL_VERSION = "spark.h3.sm120.cu130.2"
CUDA_ARCHS = ARCHITECTURES[DEFAULT_ARCHITECTURE]["cuda_archs"]
SPARK_DISTRIBUTION = "spark-h3-kitchen"
SPARK_IMPORT_PACKAGE = "spark_h3_kitchen"


def _run(command: list[str], *, cwd: Path | None = None, env=None) -> None:
    printable = " ".join(str(part) for part in command)
    print(f"[Spark-H3] {printable}", flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def _patch_path(node_root: Path, kitchen_implementation: str) -> Path:
    if kitchen_implementation not in KITCHEN_IMPLEMENTATION_TARGETS:
        raise ValueError(
            f"unsupported comfy-kitchen implementation {kitchen_implementation!r}; "
            f"expected one of {', '.join(KITCHEN_IMPLEMENTATION_TARGETS)}"
        )
    patch_name = KITCHEN_IMPLEMENTATION_TARGETS[kitchen_implementation]["patch"]
    candidates = (
        node_root / "patches" / patch_name,
        node_root / "comfyui" / "patches" / patch_name,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("the comfy-kitchen Spark patch is missing from this package")


def _architecture(name: str) -> dict:
    try:
        return ARCHITECTURES[name]
    except KeyError as error:
        raise ValueError(
            f"unsupported Spark architecture {name!r}; expected one of "
            f"{', '.join(ARCHITECTURES)}"
        ) from error


def _validate_cuda_tag(cuda_tag: str) -> str:
    match = re.fullmatch(r"cu(\d+)", cuda_tag)
    if match is None or int(match.group(1)) < MINIMUM_CUDA_TAG:
        raise ValueError(
            f"unsupported CUDA tag {cuda_tag!r}; expected cu130 or newer"
        )
    return cuda_tag


def _cuda_architecture(architecture: str, cuda_tag: str) -> str:
    _validate_cuda_tag(cuda_tag)
    return str(_architecture(architecture)["cuda_archs"])


def _spark_local_version(
    architecture: str = DEFAULT_ARCHITECTURE,
    cuda_tag: str = DEFAULT_CUDA_TAG,
) -> str:
    _architecture(architecture)
    _validate_cuda_tag(cuda_tag)
    return f"spark.h3.{architecture}.{cuda_tag}.2"


def architecture_for_capability(capability: tuple[int, int]) -> str:
    for name, target in ARCHITECTURES.items():
        if tuple(target["capability"]) == tuple(capability):
            return name
    raise ValueError(
        f"unsupported Spark GPU architecture SM{capability[0]}{capability[1]}"
    )


def _spark_version(
    kitchen_implementation: str,
    architecture: str = DEFAULT_ARCHITECTURE,
    cuda_tag: str = DEFAULT_CUDA_TAG,
) -> str:
    if kitchen_implementation not in KITCHEN_IMPLEMENTATION_TARGETS:
        raise ValueError(
            f"unsupported comfy-kitchen implementation {kitchen_implementation!r}; "
            f"expected one of {', '.join(KITCHEN_IMPLEMENTATION_TARGETS)}"
        )
    return f"{kitchen_implementation}+{_spark_local_version(architecture, cuda_tag)}"


def _set_local_version(
    source: Path,
    kitchen_implementation: str,
    architecture: str = DEFAULT_ARCHITECTURE,
    cuda_tag: str = DEFAULT_CUDA_TAG,
) -> None:
    pyproject = source / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    old = f'version = "{kitchen_implementation}"'
    new = f'version = "{_spark_version(kitchen_implementation, architecture, cuda_tag)}"'
    if old not in text:
        raise RuntimeError(f"cannot find {old!r} in the pinned comfy-kitchen source")
    pyproject.write_text(text.replace(old, new, 1), encoding="utf-8")


def _isolate_distribution(source: Path) -> None:
    """Move the patched fork out of every comfy-kitchen global namespace.

    Both packages can be imported in one interpreter.  Renaming only the
    distribution would still collide in Python and in ``torch.library``;
    therefore imports, custom-op names, and the native extension package path
    are rewritten together.
    """

    upstream_package = source / "comfy_kitchen"
    isolated_package = source / SPARK_IMPORT_PACKAGE
    if not upstream_package.is_dir():
        raise FileNotFoundError(f"missing upstream package directory: {upstream_package}")
    if isolated_package.exists():
        raise FileExistsError(f"isolated package directory already exists: {isolated_package}")
    shutil.move(str(upstream_package), str(isolated_package))

    text_suffixes = {
        ".cmake", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".in", ".md", ".py", ".toml", ".txt"
    }
    candidates = [source / "MANIFEST.in", source / "README.md", source / "pyproject.toml", source / "setup.py"]
    candidates.extend(
        path for path in isolated_package.rglob("*")
        if path.is_file() and path.suffix.lower() in text_suffixes
    )
    for path in candidates:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        rewritten = text.replace("comfy-kitchen", SPARK_DISTRIBUTION)
        rewritten = rewritten.replace("comfy_kitchen", SPARK_IMPORT_PACKAGE)
        rewritten = rewritten.replace("COMFY_KITCHEN_", "SPARK_H3_KITCHEN_")
        rewritten = rewritten.replace(
            "https://github.com/Comfy-Org/spark-h3-kitchen",
            "https://github.com/zechengtang/Spark-H3",
        )
        if rewritten != text:
            path.write_text(rewritten, encoding="utf-8")


def prepare_source(
    node_root: Path,
    destination: Path,
    *,
    source_url: str,
    kitchen_implementation: str = DEFAULT_KITCHEN_IMPLEMENTATION,
    architecture: str = DEFAULT_ARCHITECTURE,
    cuda_tag: str = DEFAULT_CUDA_TAG,
) -> Path:
    """Clone, pin, patch, and version the backend in ``destination``."""

    if destination.exists():
        raise FileExistsError(f"build destination already exists: {destination}")
    _spark_version(kitchen_implementation, architecture, cuda_tag)
    target = KITCHEN_IMPLEMENTATION_TARGETS[kitchen_implementation]
    _run([
        "git", "clone", "--quiet", "--depth", "1", "--branch", target["tag"],
        source_url, str(destination),
    ])
    _run(["git", "checkout", "--quiet", target["revision"]], cwd=destination)
    local_submodules = os.environ.get("SPARK_COMFY_KITCHEN_SUBMODULE_ROOT")
    submodule_command = ["git"]
    if local_submodules:
        for name in target["submodules"]:
            local_path = Path(local_submodules) / name
            if not local_path.is_dir():
                raise FileNotFoundError(f"local comfy-kitchen submodule is missing: {local_path}")
            _run(
                ["git", "config", f"submodule.third_party/{name}.url", str(local_path)],
                cwd=destination,
            )
        submodule_command += ["-c", "protocol.file.allow=always"]
    _run(
        submodule_command + [
            "submodule", "update", "--init", "--depth", "1", "--quiet",
            *(f"third_party/{name}" for name in target["submodules"]),
        ],
        cwd=destination,
    )
    patch = _patch_path(node_root.resolve(), kitchen_implementation)
    _run(["git", "apply", "--check", str(patch)], cwd=destination)
    _run(["git", "apply", str(patch)], cwd=destination)
    _isolate_distribution(destination)
    _set_local_version(destination, kitchen_implementation, architecture, cuda_tag)
    return destination


def build_wheel(
    node_root: Path,
    output_dir: Path,
    *,
    python: str = sys.executable,
    source_url: str = KITCHEN_SOURCE,
    kitchen_implementation: str = DEFAULT_KITCHEN_IMPLEMENTATION,
    architecture: str = DEFAULT_ARCHITECTURE,
    cuda_tag: str = DEFAULT_CUDA_TAG,
    cuda_archs: str | None = None,
) -> list[Path]:
    """Build one architecture-specific wheel and return the created paths."""

    expected_cuda_archs = _cuda_architecture(architecture, cuda_tag)
    if cuda_archs is not None and cuda_archs != expected_cuda_archs:
        raise ValueError(
            f"CUDA architecture {cuda_archs!r} does not match "
            f"{architecture}/{cuda_tag}; expected {expected_cuda_archs!r}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="spark-h3-kitchen-") as temporary:
        source = prepare_source(
            node_root,
            Path(temporary) / SPARK_IMPORT_PACKAGE,
            source_url=source_url,
            kitchen_implementation=kitchen_implementation,
            architecture=architecture,
            cuda_tag=cuda_tag,
        )
        env = os.environ.copy()
        env["COMFY_CUDA_ARCHS"] = expected_cuda_archs
        env.setdefault("COMFY_BUILD_JOBS", "8")
        _run(
            [*wheel_command(python, output_dir), "."],
            cwd=source,
            env=env,
        )
    wheels = sorted(
        output_dir.glob(
            f"{SPARK_IMPORT_PACKAGE}-{_spark_version(kitchen_implementation, architecture, cuda_tag)}-*.whl"
        )
    )
    if not wheels:
        raise RuntimeError("spark-h3-kitchen build completed without producing a wheel")
    return wheels


def install_from_source(
    node_root: Path,
    *,
    python: str = sys.executable,
    source_url: str = KITCHEN_SOURCE,
    kitchen_implementation: str = DEFAULT_KITCHEN_IMPLEMENTATION,
    architecture: str = DEFAULT_ARCHITECTURE,
    cuda_tag: str = DEFAULT_CUDA_TAG,
    cuda_archs: str | None = None,
) -> None:
    """Compile and install the pinned backend into ``python``."""

    expected_cuda_archs = _cuda_architecture(architecture, cuda_tag)
    if cuda_archs is not None and cuda_archs != expected_cuda_archs:
        raise ValueError(
            f"CUDA architecture {cuda_archs!r} does not match "
            f"{architecture}/{cuda_tag}; expected {expected_cuda_archs!r}"
        )
    with tempfile.TemporaryDirectory(prefix="spark-h3-kitchen-") as temporary:
        source = prepare_source(
            node_root,
            Path(temporary) / SPARK_IMPORT_PACKAGE,
            source_url=source_url,
            kitchen_implementation=kitchen_implementation,
            architecture=architecture,
            cuda_tag=cuda_tag,
        )
        env = os.environ.copy()
        env["COMFY_CUDA_ARCHS"] = expected_cuda_archs
        env.setdefault("COMFY_BUILD_JOBS", "8")
        _run(
            [*install_command(python), "--force-reinstall", "--no-deps", str(source)],
            env=env,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("wheelhouse"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--source-url",
        default=os.environ.get("SPARK_COMFY_KITCHEN_SOURCE", KITCHEN_SOURCE),
    )
    parser.add_argument(
        "--kitchen-implementation",
        choices=tuple(KITCHEN_IMPLEMENTATION_TARGETS),
        default=DEFAULT_KITCHEN_IMPLEMENTATION,
        help="upstream comfy-kitchen source baseline for the isolated package",
    )
    parser.add_argument(
        "--architecture",
        choices=tuple(ARCHITECTURES),
        default=DEFAULT_ARCHITECTURE,
        help="GPU architecture encoded into the spark-h3-kitchen wheel",
    )
    parser.add_argument(
        "--cuda-tag",
        default=DEFAULT_CUDA_TAG,
        help="CUDA toolchain identity encoded into the wheel version (for example cu130)",
    )
    parser.add_argument(
        "--cuda-archs",
        help="advanced CMake CUDA architecture override",
    )
    parser.add_argument("--install", action="store_true", help="install instead of building a wheel")
    args = parser.parse_args(argv)
    node_root = Path(__file__).resolve().parent
    if (node_root / "patches").is_dir():
        pass
    else:
        node_root = node_root.parent
    if args.install:
        install_from_source(
            node_root,
            python=args.python,
            source_url=args.source_url,
            kitchen_implementation=args.kitchen_implementation,
            architecture=args.architecture,
            cuda_tag=args.cuda_tag,
            cuda_archs=args.cuda_archs,
        )
    else:
        for wheel in build_wheel(
            node_root,
            args.output_dir.resolve(),
            python=args.python,
            source_url=args.source_url,
            kitchen_implementation=args.kitchen_implementation,
            architecture=args.architecture,
            cuda_tag=args.cuda_tag,
            cuda_archs=args.cuda_archs,
        ):
            print(wheel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
