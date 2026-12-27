"""Exercise migration ordering and rollback against a private site-packages tree."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest


@pytest.fixture
def upgrade(tmp_path, monkeypatch):
    site = tmp_path / "site-packages"
    site.mkdir()
    folder = Path(__file__).resolve().parents[1] / "comfyui"
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location("isolated_installer", folder / "install.py")
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    helper = sys.modules[installer.protect_kitchen.__module__]
    monkeypatch.setattr(helper.sysconfig, "get_paths", lambda: {"platlib": str(site), "purelib": str(site)})
    for key in ("PIP_TARGET", "PIP_PREFIX", "PIP_USER", "PIP_ROOT", "UV_TARGET",
                "UV_PREFIX", "SPARK_H3_KERNEL_WHEEL", "SPARK_H3_KERNEL_RELEASE_API"):
        monkeypatch.delenv(key, raising=False)

    def installed(name):
        for dist in metadata.distributions(path=[str(site)]):
            if dist.name == name:
                return dist
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "distribution", installed)
    monkeypatch.setattr(installer, "_installed_kitchen_version",
                        lambda: installed("comfy-kitchen").version)
    monkeypatch.setattr(installer, "_runtime_platform_tag", lambda: "linux-x86_64")
    monkeypatch.setattr(installer, "_validate_runtime", lambda: (13, 0))
    monkeypatch.setattr(installer, "_cuda_capability", lambda: (12, 0))
    monkeypatch.setattr(installer, "_node_root", lambda: tmp_path)
    monkeypatch.setattr(installer, "_backend_available", lambda *_: False)
    monkeypatch.setattr(installer, "_matching_local_wheel", lambda *_: tmp_path / "new.whl")
    monkeypatch.setattr(installer, "_matching_release_wheel", lambda *_: None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail(f"unexpected subprocess {a}"))
    return installer, site


def put(site, name, version):
    module = name.replace("-", "_")
    info = site / f"{module}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (info / "RECORD").write_text(f"{module}/__init__.py,,\n{info.name}/METADATA,,\n")
    for suffix in ("", ".libs"):
        directory = site / (module + suffix)
        directory.mkdir(exist_ok=True)
        (directory / "__init__.py").write_text(version)
    return info


def state(site):
    return {f.relative_to(site): f.read_bytes() for f in site.rglob("*") if f.is_file()}


@pytest.mark.parametrize("old_spark", [True, False])
@pytest.mark.parametrize("fail", ["spark-install", "spark-probe", "host-install", "host-import",
                                   "final-probe", None])
def test_upgrade_order_and_rollback(upgrade, monkeypatch, old_spark, fail):
    installer, site = upgrade
    put(site, "comfy-kitchen", "0.2.36+spark.h3.sm90.cu130.1")
    if old_spark:
        put(site, "spark-h3-kitchen", "0.2.39+spark.h3.sm120.cu130.1")
    (site / "unrelated.py").write_text("preserve")
    before = state(site)
    calls = []
    order = ["spark-install", "spark-probe", "host-install", "host-import", "final-probe"]

    def event(step):
        calls.append(step)
        if fail == step:
            raise RuntimeError("injected failure")

    def install(spec, *, force):
        assert force
        host = spec == "comfy-kitchen===0.2.36"
        assert host or Path(spec).name == "new.whl"
        name = "comfy-kitchen" if host else "spark-h3-kitchen"
        # Simulate a partial package-manager install, including stale metadata.
        put(site, name, "0.2.36" if host else "0.2.37+spark.h3.sm120.cu130.2")
        event("host-install" if host else "spark-install")
        for info in site.glob(name.replace("-", "_") + "-*.dist-info"):
            if ".1.dist-info" in info.name:
                for f in info.iterdir():
                    f.unlink()
                info.rmdir()

    monkeypatch.setattr(installer, "_install", install)
    monkeypatch.setattr(installer, "_validate_official_kitchen", lambda base: event("host-import"))
    monkeypatch.setattr(installer, "_validate_backend", lambda *_: event(
        "final-probe" if "host-import" in calls else "spark-probe"))
    args = ["--skip-dependencies", "--no-source-fallback"]
    if fail:
        with pytest.raises(RuntimeError, match="injected failure"):
            installer.main(args)
        assert calls == order[:order.index(fail) + 1]
        assert state(site) == before
    else:
        assert installer.main(args) == 0
        assert calls == order
        assert installer._installed_kitchen_version() == "0.2.36"
        assert (site / "spark_h3_kitchen/__init__.py").read_text().endswith("cu130.2")
    assert (site / "unrelated.py").read_text() == "preserve"
    assert not list(site.glob(".spark-upgrade-*"))


@pytest.mark.parametrize("host, backend", [("0.2.37", "0.2.45"), ("0.2.45", "0.2.37")])
def test_automatic_rerun_keeps_working_backend(upgrade, monkeypatch, host, backend):
    installer, site = upgrade
    put(site, "comfy-kitchen", host)
    put(site, "spark-h3-kitchen", backend + "+spark.h3.sm120.cu130.2")
    before = state(site)
    monkeypatch.setattr(installer, "_backend_available", lambda version, *_: version == backend)
    monkeypatch.setattr(
        installer, "_matching_local_wheel",
        lambda _, version, *_args: site.parent / "local.whl" if version == "0.2.37" else None,
    )
    monkeypatch.setattr(installer, "protect_kitchen", lambda name: pytest.fail(name))
    assert installer.main(["--skip-dependencies", "--no-source-fallback"]) == 0
    assert state(site) == before


def test_no_wheel_preserves_legacy_host(upgrade, monkeypatch):
    installer, site = upgrade
    put(site, "comfy-kitchen", "0.2.36+spark.h3.sm90.cu130.1")
    before = state(site)
    monkeypatch.setattr(installer, "_matching_local_wheel", lambda *_: None)
    monkeypatch.setattr(installer, "protect_kitchen", lambda name: pytest.fail(name))
    with pytest.raises(RuntimeError, match="no compatible Spark-H3"):
        installer.main(["--skip-dependencies", "--no-source-fallback"])
    assert state(site) == before


@pytest.mark.parametrize("problem", ["external-record", "redirect", "unmanaged", "duplicate"])
def test_unsafe_install_target_fails_before_changes(upgrade, monkeypatch, problem):
    installer, site = upgrade
    if problem == "unmanaged":
        (site / "comfy_kitchen").mkdir()
    else:
        info = put(site, "comfy-kitchen", "0.2.36")
        if problem == "external-record":
            (info / "RECORD").write_text("../other.py,,\n")
        elif problem == "redirect":
            monkeypatch.setenv("PIP_TARGET", str(site.parent))
        elif problem == "duplicate":
            put(site, "comfy-kitchen", "0.2.37")
    before = state(site)
    with pytest.raises(RuntimeError), installer.protect_kitchen("comfy-kitchen"):
        pytest.fail("unsafe backups must be refused")
    assert state(site) == before
    assert not list(site.glob(".spark-upgrade-*"))


def test_interrupted_rollback_retains_only_good_copy(upgrade, monkeypatch):
    installer, site = upgrade
    put(site, "comfy-kitchen", "0.2.36")
    before = state(site)
    rename = Path.rename

    def interrupt_restore(path, target):
        if path.parent.name == "original":
            raise KeyboardInterrupt
        return rename(path, target)

    with (
        pytest.raises(RuntimeError, match="rollback of comfy-kitchen incomplete"),
        installer.protect_kitchen("comfy-kitchen"),
    ):
        monkeypatch.setattr(Path, "rename", interrupt_restore)
        (site / "comfy_kitchen/__init__.py").write_text("broken")
        raise RuntimeError("failed import")
    backup, = site.glob(".spark-upgrade-*")
    assert state(backup / "original") == before


@pytest.mark.parametrize("setting", ["install.user='yes'", "global.prefix='/elsewhere'",
                                      "install.target='/other'", ":env:.root='/wrong'"])
def test_reject_pip_install_redirects(upgrade, monkeypatch, setting):
    installer, _ = upgrade
    manager = sys.modules[installer.install_command.__module__]

    def fake_run(command, **kwargs):
        assert command[-2:] == ["config", "list"]
        return subprocess.CompletedProcess(command, 0, stdout="global.index-url='private'\n" + setting)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="redirects installation") as error:
        manager._check_pip_destination([sys.executable, "-m", "pip"])
    assert "private" not in str(error.value)
