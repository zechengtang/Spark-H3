"""Rollback for the two non-editable Kitchen wheel installations only."""
from __future__ import annotations

import os
import shutil
import sys
import sysconfig
import tempfile
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path


def _package_paths(root: Path, module: str) -> list[Path]:
    # These wheels own a package directory and versioned metadata. Some Linux
    # wheel repair tools also put shared libraries in a sibling .libs directory.
    paths = [root / module, root / (module + ".libs")]
    paths.extend(root.glob(f"{module}-[0-9]*.dist-info"))
    return [p for p in paths if p.exists() or p.is_symlink()]


def _install_root(name: str, module: str) -> Path:
    paths = sysconfig.get_paths()
    root = Path(paths["platlib"]).resolve()
    if root != Path(paths["purelib"]).resolve() or any(
        os.environ.get(key) for key in (
            "PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "UV_TARGET", "UV_PREFIX",
        )
    ) or os.environ.get("PIP_USER", "").lower() in ("true", "yes", "on", "1"):
        raise RuntimeError("Kitchen upgrade requires a single Python install directory. "
                           "Use the ComfyUI environment without a redirected install target.")
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        if _package_paths(root, module):
            raise RuntimeError(f"unmanaged {name} files in {root}; repair the environment first")
        return root
    # In particular, never back up a shared parent environment and then try
    # to roll back changes against a different (venv) installation directory.
    if Path(dist.locate_file("")).resolve() != root:
        raise RuntimeError(f"{name} is outside {root}; use its own ComfyUI Python environment")
    owned = _package_paths(root, module)
    names = {p.name for p in owned}
    if (
        module not in names or sum(n.endswith(".dist-info") for n in names) != 1
        or any(p.is_symlink() or getattr(p, "is_junction", lambda: False)()
               or not p.is_dir() for p in owned)
        or not dist.files
        or any(f.parts[0] not in names or ".." in f.parts for f in dist.files)
    ):
        raise RuntimeError(f"cannot safely back up {name} in {root}; expected one non-editable wheel")
    return root


@contextmanager
def protect_kitchen(name: str):
    """Keep a same-filesystem copy, including metadata, through the final probe."""
    if name not in ("spark-h3-kitchen", "comfy-kitchen"):
        raise ValueError(name)
    module = name.replace("-", "_")
    root = _install_root(name, module)
    backup = Path(tempfile.mkdtemp(prefix=".spark-upgrade-", dir=root))
    keep = False
    try:
        old = backup / "original"
        old.mkdir()
        for path in _package_paths(root, module):
            shutil.copytree(path, old / path.name, symlinks=True)
        try:
            yield
        except BaseException:
            # A second interruption must never discard the only good copy.
            keep = True
            try:
                failed = backup / "failed"
                failed.mkdir()
                for path in _package_paths(root, module):
                    path.rename(failed / path.name)
                for path in list(old.iterdir()):
                    path.rename(root / path.name)
            except BaseException as error:
                raise RuntimeError(
                    f"automatic rollback of {name} incomplete. Close ComfyUI and inspect "
                    f"{backup} before retrying."
                ) from error
            keep = False
            print(f"[Spark-H3] rolled back {name}.", file=sys.stderr, flush=True)
            raise
    finally:
        if not keep:
            shutil.rmtree(backup, ignore_errors=True)
