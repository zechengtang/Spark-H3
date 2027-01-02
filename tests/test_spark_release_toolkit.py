"""Cross-architecture identity and planner-source safeguards for release kits."""

from __future__ import annotations

import json
import ast
import hashlib
import importlib.util
import os
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "tools" / "build_spark_release_toolkit.py"


@pytest.mark.skipif(sys.platform == "win32", reason="uses a POSIX nvcc stub")
def test_build_toolkit_checks_actual_nvcc_not_driver(tmp_path, monkeypatch):
    config = types.ModuleType("config")
    for name, value in {
        "ARCH": "sm120", "CAPABILITY": (12, 0), "CUDA_TAG": "cu130",
        "KIT": tmp_path, "PLATFORM": "linux-x86_64",
    }.items():
        setattr(config, name, value)
    monkeypatch.setitem(sys.modules, "config", config)
    spec = importlib.util.spec_from_file_location(
        "spark_test_preflight", ROOT / "tools" / "spark_release_toolkit" / "preflight.py"
    )
    preflight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preflight)

    compiler = tmp_path / "cuda" / "bin" / "nvcc"
    compiler.parent.mkdir(parents=True)
    compiler.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 13.0, V13.0.1'\n", encoding="utf-8")
    compiler.chmod(0o755)
    torch = types.ModuleType("torch")
    torch.version = types.SimpleNamespace(cuda="13.0")
    extension = types.ModuleType("torch.utils.cpp_extension")
    extension.CUDA_HOME = str(compiler.parent.parent)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.utils", types.ModuleType("torch.utils"))
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", extension)
    monkeypatch.setattr(preflight.shutil, "which", lambda name: str(compiler))
    for variable in ("CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT", "CUDA_TOOLKIT_ROOT_DIR",
                     "CUDA_ROOT", "CUDACXX", "CMAKE_CUDA_COMPILER", "CUDA_NVCC_EXECUTABLE"):
        monkeypatch.delenv(variable, raising=False)

    assert preflight.check_build_toolkit()["nvcc_release"] == "13.0"
    compiler.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 13.2, V13.2.1'\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="requires nvcc 13.0"):
        preflight.check_build_toolkit()
    compiler.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 13.0, V13.0.1'\n", encoding="utf-8")
    monkeypatch.setenv("CUDA_PATH", str(tmp_path / "other-cuda"))
    with pytest.raises(RuntimeError, match="CUDA_PATH=.* differs"):
        preflight.check_build_toolkit()
    monkeypatch.delenv("CUDA_PATH")
    torch.version.cuda = "13.2"
    with pytest.raises(RuntimeError, match="requires PyTorch CUDA 13.0"):
        preflight.check_build_toolkit()


def test_validation_preflight_does_not_probe_nvcc(tmp_path, monkeypatch):
    config = types.ModuleType("config")
    for name, value in {
        "ARCH": "sm120", "CAPABILITY": (12, 0), "CUDA_TAG": "cu130",
        "KIT": tmp_path, "PLATFORM": "linux-x86_64",
    }.items():
        setattr(config, name, value)
    monkeypatch.setitem(sys.modules, "config", config)
    spec = importlib.util.spec_from_file_location(
        "spark_test_validation_preflight", ROOT / "tools" / "spark_release_toolkit" / "preflight.py"
    )
    preflight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preflight)
    monkeypatch.setattr(preflight, "verify_packaged_source", lambda: None)
    monkeypatch.setattr(preflight, "require_direct_triton_imports", lambda plugin: {})
    monkeypatch.setattr(preflight, "probe_triton", lambda: {"jit_probe": "pass"})
    def reject_compiler_search(name):
        raise AssertionError(f"validation unexpectedly searched for {name}")
    monkeypatch.setattr(preflight.shutil, "which", reject_compiler_search)
    report = tmp_path / "validation-preflight.json"
    monkeypatch.setattr(sys, "argv", ["preflight.py", "--report", str(report)])

    preflight.main()
    assert json.loads(report.read_text(encoding="utf-8"))["jit_probe"] == "pass"


def test_generated_windows_kits_select_their_own_architecture(tmp_path):
    for arch, capability in (("sm86", [8, 6]), ("sm89", [8, 9]), ("sm120", [12, 0])):
        kit = tmp_path / f"kit-{arch}"
        subprocess.run(
            [sys.executable, str(GENERATOR), "--architecture", arch, "--platform", "windows",
             "--publisher-id", "test-publisher", "--output", str(kit)],
            check=True, capture_output=True, text=True,
        )
        identity = json.loads((kit / "release.json").read_text(encoding="utf-8"))
        assert identity["capability"] == capability
        assert identity["architecture"] == arch
        graph = json.loads((kit / "lightx2v_workflow.json").read_text(encoding="utf-8"))
        nodes = {node["id"]: node for node in graph["nodes"]}
        assert nodes[141]["type"] == f"MiniMaxH3SparkAttention{arch.upper()}"
        assert nodes[141]["properties"]["ver"] == identity["version"] == "0.2.2"
        assert nodes[124]["widgets_values_named"]["steps"] == 8
        assert nodes[141]["widgets_values_named"]["steps"] == 8
        assert nodes[141]["widgets_values_named"]["warmup_steps"] == 2
        assert nodes[141]["widgets_values"][-2:] == ["q_reuse_k", "joint-video"]
        assert {"producer_chunk", "tail_granularity"}.isdisjoint(nodes[141]["widgets_values_named"])
        assert nodes[142]["widgets_values_named"]["lora_name"] == (
            "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
        )
        assert nodes[131]["title"] == "VDN selected prompt 06 · 14.4s"
        assert nodes[131]["widgets_values"][0] == nodes[131]["widgets_values_named"]["prompt"]
        assert hashlib.sha256(
            nodes[131]["widgets_values_named"]["prompt"].encode("utf-8")
        ).hexdigest() == "6adb0fb223bb81430c4c6261dc6cc5b787d7c8eb2955d44d2d9e9d70da950ea3"
        validate_source = (kit / "validate.ps1").read_text(encoding="utf-8")
        assert '$KitchenImplementation = "0.2.45"' in validate_source
        assert '[ValidateSet("0.2.45")]' in validate_source
        assert '$supportedComfySeries = 38..50 | ForEach-Object { "0.$_" }' in validate_source
        assert "supportedBases" not in validate_source
        assert "comfy-kitchen==" not in validate_source
        build_source = (kit / "build.ps1").read_text(encoding="utf-8")
        assert "$KitchenImplementation" in build_source
        assert "--kitchen-implementation" in build_source
        assert "--kitchen-base" not in build_source
        assert '$KitchenImplementation = "0.2.45"' in build_source
        assert '[ValidateSet("all", "0.2.45")]' in build_source
        assert '"0.2.37"' not in build_source + validate_source
        assert '"0.2.39"' not in build_source
        assert "cuda_tag).4-" in build_source and "cuda_tag).4-" in validate_source
        assert '"0.2.40"' not in build_source
        assert "0.38.x-0.50.x" in validate_source
        assert "ExperimentalCudaRuntime" not in validate_source
        assert "TestTorchCuda" not in validate_source
        check = subprocess.run(
            [sys.executable, "-c", "from preflight import verify_packaged_source, require_direct_triton_imports; "
             "verify_packaged_source(); require_direct_triton_imports(__import__('pathlib').Path('ComfyUI-Spark-H3'))"],
            cwd=kit, capture_output=True, text=True,
        )
        assert check.returncode == 0, check.stderr
        with zipfile.ZipFile(kit.with_suffix(".zip")) as archive:
            assert archive.testzip() is None
        node_source = (kit / "ComfyUI-Spark-H3" / "comfyui_nodes.py").read_text(encoding="utf-8")
        node_tree = ast.parse(node_source)
        spark_class = next(
            node for node in node_tree.body
            if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3SparkAttentionSM120"
        )
        patch = next(
            node for node in spark_class.body
            if isinstance(node, ast.FunctionDef) and node.name == "patch"
        )
        accepted_inputs = {argument.arg for argument in patch.args.args} - {"self"}
        env = {**os.environ, "COMFYUI_ROOT": str(kit), "SPARK_WHEEL": str(
            kit / "wheelhouse" /
            f"spark_h3_kitchen-0.2.45+spark.h3.{arch}.cu130.4-cp312-abi3-win_amd64.whl"
        )}
        prompts = subprocess.run(
            [sys.executable, "-c",
             "import json,run_lightx2v_three_variants as b; "
             "print(json.dumps({t['name']:b.formal_prompt(t,'test')['141']['inputs'] for t in b.TIERS}))"],
            cwd=kit, env=env, capture_output=True, text=True,
        )
        assert prompts.returncode == 0, prompts.stderr
        mode_inputs = json.loads(prompts.stdout)
        for tier in ("dense", "fidelity", "speed"):
            assert mode_inputs[tier]["mode"] == tier
            assert {"enabled", "tail_granularity", "producer_chunk"}.isdisjoint(mode_inputs[tier])
            assert mode_inputs[tier]["reblock_layout"] == "q_reuse_k"
            assert mode_inputs[tier]["sparse_scope"] == "joint-video"
            assert set(mode_inputs[tier]) <= accepted_inputs
        assert mode_inputs["fidelity"]["warmup_steps"] == 2
        default_prompt = subprocess.run(
            [sys.executable, "-c",
             "import json,run_lightx2v_three_variants as b; "
             "p=b.formal_prompt(b.TIERS[0],'test'); "
             "print(json.dumps([p['124']['inputs']['steps'],p['142']['inputs']['lora_name']]))"],
            cwd=kit, env=env, capture_output=True, text=True,
        )
        assert default_prompt.returncode == 0, default_prompt.stderr
        assert json.loads(default_prompt.stdout) == [
            8, "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
        ]
        warmups = subprocess.run(
            [sys.executable, "-c",
             "import json,run_lightx2v_three_variants as b; "
             "print(json.dumps({'processes':b.protocol('test')['comfyui_processes'],"
             "'steps':{t['name']:b.warmup_prompt(b.formal_prompt(t,'test'),t,'test')['124']['inputs']['steps'] "
             "for t in b.TIERS}}))"],
            cwd=kit, env=env, capture_output=True, text=True,
        )
        assert warmups.returncode == 0, warmups.stderr
        assert json.loads(warmups.stdout) == {
            "processes": 1, "steps": {"dense": 1, "fidelity": 3, "speed": 1}
        }
        runner_tree = ast.parse((kit / "run_lightx2v_three_variants.py").read_text(encoding="utf-8"))
        runner_main = next(
            node for node in runner_tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        calls = [node.func.id for node in ast.walk(runner_main)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
        assert calls.count("launch_server") == 1
        assert calls.count("stop_server") == 1
        assert not (kit / "run_comfyui_compatibility.py").exists()
        configured = subprocess.run(
            [sys.executable, "-c",
             "import json,run_lightx2v_three_variants as b; "
             "b.BASE_PROMPT['141']['inputs'].update(reblock_layout='independent-max', "
             "tail_granularity='query', producer_chunk=16384); "
             "p={t['name']:b.formal_prompt(t,'test') for t in b.TIERS}; "
             "print(json.dumps({'steps':[(x['124']['inputs']['steps'],x['141']['inputs']['steps']) for x in p.values()],"
             "'loras':[x['142']['inputs']['lora_name'] for x in p.values()],"
             "'spark':p['speed']['141']['inputs'],"
             "'layout':b.protocol('test')['variants']['speed']['reblock_layout'],"
             "'protocol':b.protocol('test')['fixed']}))"],
            cwd=kit,
            env={**env, "SPARK_STEPS": "4", "SPARK_LORA_NAME": "four_step.safetensors"},
            capture_output=True, text=True,
        )
        assert configured.returncode == 0, configured.stderr
        settings = json.loads(configured.stdout)
        assert settings["steps"] == [[4, 4]] * 3
        assert settings["loras"] == ["four_step.safetensors"] * 3
        assert settings["protocol"]["steps"] == 4
        assert settings["protocol"]["lora"] == "four_step.safetensors"
        assert settings["spark"]["reblock_layout"] == settings["layout"] == "independent-max"
        assert {"tail_granularity", "producer_chunk"}.isdisjoint(settings["spark"])
        planner = kit / "ComfyUI-Spark-H3" / "h3_sparse_attention" / "landmark_v2_fused_node.py"
        planner.write_text(planner.read_text(encoding="utf-8") + "\n# local patch\n", encoding="utf-8")
        check = subprocess.run(
            [sys.executable, "-c", "from preflight import verify_packaged_source; verify_packaged_source()"],
            cwd=kit, capture_output=True, text=True,
        )
        assert check.returncode != 0
        assert "planner source changed" in check.stderr


def test_generated_linux_kit_uses_linux_wheels_and_entrypoints(tmp_path):
    kit = tmp_path / "linux-kit"
    subprocess.run(
        [sys.executable, str(GENERATOR), "--architecture", "sm120",
         "--platform", "linux", "--publisher-id", "test-publisher",
         "--output", str(kit)],
        check=True, capture_output=True, text=True,
    )
    identity = json.loads((kit / "release.json").read_text(encoding="utf-8"))
    assert identity["platform"] == "linux-x86_64"
    assert (kit / "build.sh").is_file()
    assert (kit / "validate.sh").is_file()
    assert not (kit / "build.ps1").exists()
    for script in (("build.sh", "validate.sh") if sys.platform.startswith("linux")
                   else ("build.py", "validate.py")):
        command = [str(kit / script), "--help"] if script.endswith(".sh") else [sys.executable, str(kit / script), "--help"]
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        rejected = subprocess.run(
            [*command[:-1], "--kitchen-implementation", "0.2.37"], capture_output=True, text=True
        )
        assert rejected.returncode == 2 and "invalid choice" in rejected.stderr
        if script.startswith("validate"):
            assert "--experimental-cuda-runtime" not in result.stdout
            assert "--test-torch-cuda" not in result.stdout
            assert "--mode {audit,full}" in result.stdout
            assert "--kitchen-implementation {0.2.45}" in result.stdout
        else:
            assert "--kitchen-implementation {all,0.2.45}" in result.stdout

    source = "from config import wheel_implementation, EXTENSION_SUFFIX; " \
             "print(wheel_implementation('spark_h3_kitchen-0.2.37+spark.h3.sm120.cu130.4-cp312-abi3-manylinux_2_17_x86_64.whl')); " \
             "print(wheel_implementation('spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4-cp312-abi3-manylinux_2_17_x86_64.whl')); " \
             "print(wheel_implementation('spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.1-cp312-abi3-linux_x86_64.whl')); " \
             "print(wheel_implementation('spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.2-cp312-abi3-linux_x86_64.whl')); " \
             "print(wheel_implementation('spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.3-cp312-abi3-linux_x86_64.whl')); " \
             "print(wheel_implementation('spark_h3_kitchen-0.2.39+spark.h3.sm120.cu130.4-cp312-abi3-linux_x86_64.whl')); " \
             "print(wheel_implementation('spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4-cp312-abi3-win_amd64.whl')); " \
             "print(wheel_implementation('spark_h3_kitchen-0.2.40+spark.h3.sm120.cu130.4-cp312-abi3-manylinux_2_17_x86_64.whl')); " \
             "print(EXTENSION_SUFFIX)"
    check = subprocess.run([sys.executable, "-c", source], cwd=kit,
                           capture_output=True, text=True)
    assert check.returncode == 0, check.stderr
    assert check.stdout.splitlines() == ["None", "0.2.45", *["None"] * 6, ".so"]
    supported_versions = [f"0.{minor}.0" for minor in range(38, 51)]
    supported_versions.extend(["0.41.3", "0.49.3", "0.50.99"])
    for version in [*supported_versions, "0.37.99", "0.51.0", "1.0.0"]:
        (kit / "comfyui_version.py").write_text(f'__version__ = "{version}"\n')
        check = subprocess.run(
            [sys.executable, "-c", "from validate import comfy_identity; from pathlib import Path; comfy_identity(Path('.'))"],
            cwd=kit, capture_output=True, text=True,
        )
        if version in supported_versions:
            assert check.returncode == 0, check.stderr
        else:
            assert check.returncode != 0
            assert f"unsupported ComfyUI {version}" in check.stderr
    extension_wheel = kit / "wheelhouse" / "synthetic.whl"
    with zipfile.ZipFile(extension_wheel, "w") as archive:
        archive.writestr("spark_h3_kitchen/backends/cuda/_C.abi3.so", b"linux")
        archive.writestr("spark_h3_kitchen/backends/cuda/_C.abi3.pyd", b"windows")
    extraction = subprocess.run(
        [sys.executable, "-c",
         "from pathlib import Path; import tempfile; from validate_wheels import extract_extension; "
         "print(extract_extension(Path('wheelhouse/synthetic.whl'), Path(tempfile.mkdtemp())).name)"],
        cwd=kit, capture_output=True, text=True,
    )
    assert extraction.returncode == 0, extraction.stderr
    assert extraction.stdout.strip() == "_C.abi3.so"
    release_wheel = kit / "wheelhouse" / (
        "spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4-cp312-abi3-linux_x86_64.whl"
    )
    extension_wheel.rename(release_wheel)
    audit = kit / "results-audit" / "wheel-validation.json"
    audit.parent.mkdir()
    audit.write_text(json.dumps({
        "valid": True, "architecture": "sm120", "platform": "linux-x86_64",
        "wheels": [{"wheel": str(release_wheel),
                    "sha256": hashlib.sha256(release_wheel.read_bytes()).hexdigest()}],
    }), encoding="utf-8")
    package = subprocess.run([sys.executable, "bundle.py"], cwd=kit,
                             capture_output=True, text=True)
    assert package.returncode == 0, package.stderr
    assert json.loads(package.stdout)["wheel_audit"] == str(audit.resolve())
    full_audit = kit / "results-full" / "wheel-validation.json"
    full_audit.parent.mkdir()
    full_audit.write_bytes(audit.read_bytes())
    package = subprocess.run([sys.executable, "bundle.py"], cwd=kit,
                             capture_output=True, text=True)
    assert package.returncode == 0, package.stderr
    assert json.loads(package.stdout)["wheel_audit"] == str(full_audit.resolve())
    release = kit / "release" / "ComfyUI-Spark-H3-linux-sm120-cu130.zip"
    with zipfile.ZipFile(release) as archive:
        assert archive.testzip() is None
        assert f"ComfyUI-Spark-H3/wheelhouse/{release_wheel.name}" in archive.namelist()
        packaged_identity = json.loads(archive.read("ComfyUI-Spark-H3/spark_h3_build.json"))
        assert packaged_identity["platform"] == "linux-x86_64"
        assert packaged_identity["kernel_wheel_sha256"] == {
            release_wheel.name: hashlib.sha256(release_wheel.read_bytes()).hexdigest()
        }
    with zipfile.ZipFile(kit.with_suffix(".zip")) as archive:
        assert archive.testzip() is None


def test_kit_accepts_only_one_045_wheel_and_rejects_stale_mixes(tmp_path):
    kit = tmp_path / "kit"
    command = [sys.executable, str(GENERATOR), "--architecture", "sm120", "--platform", "linux",
               "--publisher-id", "test-publisher", "--output", str(kit)]
    current = tmp_path / "spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4-cp312-abi3-linux_x86_64.whl"
    retired = tmp_path / current.name.replace("0.2.45", "0.2.37")
    for path in (current, retired):
        path.write_bytes(b"filename and selection checks only")
    for args in (["--wheel", str(retired)], ["--wheel", str(current), "--wheel", str(retired)]):
        result = subprocess.run([*command, *args], capture_output=True, text=True)
        assert result.returncode != 0
        assert "0.2.45" in result.stderr
        assert not kit.exists()
    subprocess.run([*command, "--wheel", str(current)], capture_output=True, text=True, check=True)
    assert json.loads((kit / "release.json").read_text())["included_wheels"] == [current.name]
    assert [p.name for p in (kit / "ComfyUI-Spark-H3/patches").glob("*.patch")] == [
        "comfy-kitchen-spark-v0.2.45.patch"
    ]
    defaults = subprocess.run(
        [sys.executable, "-c", """
import build, sys, validate
from unittest.mock import patch
for args in ([], ["--kitchen-implementation", "all"], ["--kitchen-implementation", "0.2.45"]):
    with patch.object(sys, "argv", ["build.py", *args]), patch.object(build, "build", return_value=[]) as call:
        build.main()
        assert call.call_args.args[1] == ("0.2.45",)
with patch.object(sys, "argv", ["validate.py"]), patch.object(validate, "validate") as call:
    validate.main()
    assert call.call_args.args[-1] == "0.2.45"
"""], cwd=kit, capture_output=True, text=True,
    )
    assert defaults.returncode == 0, defaults.stderr
    (kit / "wheelhouse" / retired.name).write_bytes(retired.read_bytes())
    for script in ("validate_wheels.py", "bundle.py"):
        result = subprocess.run([sys.executable, script], cwd=kit, capture_output=True, text=True)
        assert result.returncode != 0
        assert "expected exactly one" in result.stderr and "0.2.45" in result.stderr
    result = subprocess.run(
        [sys.executable, "validate_wheels.py", "--child", str(retired)],
        cwd=kit, capture_output=True, text=True,
    )
    assert result.returncode != 0 and "wheel name" in result.stderr


def test_wheel_audit_requires_native_api_dual_anchors_exact_mask_and_diag_max(monkeypatch):
    config = types.ModuleType("config")
    for name, value in {
        "ARCH": "sm120", "CAPABILITY": (12, 0), "CUDA_TAG": "cu130",
        "ELF_ARCH": "sm_120", "LOCAL_VERSION": "spark.h3.sm120.cu130.4",
        "PLATFORM": "linux-x86_64", "EXTENSION_SUFFIX": ".so",
        "wheel_implementation": lambda _: "0.2.45",
        "release_wheel": lambda _: None,
    }.items():
        setattr(config, name, value)
    monkeypatch.setitem(sys.modules, "config", config)
    spec = importlib.util.spec_from_file_location(
        "spark_test_wheel_symbols", ROOT / "tools/spark_release_toolkit/validate_wheels.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    extension = types.SimpleNamespace(**{
        name: lambda: None for name in
        ("spark_attn", "sol_attn_plan", "sol_producer_begin", "sol_producer_chunk")
    })
    with pytest.raises(RuntimeError, match="SPARK_SEP_VIDEO_ABI"):
        module.require_native_symbols(extension)
    extension.SPARK_SEP_VIDEO_ABI = 1
    with pytest.raises(RuntimeError, match="SPARK_EXACT_MASK_ABI"):
        module.require_native_symbols(extension)
    extension.SPARK_EXACT_MASK_ABI = 1
    with pytest.raises(RuntimeError, match="SPARK_DIAG_MAX_ABI"):
        module.require_native_symbols(extension)
    extension.SPARK_DIAG_MAX_ABI = 1
    assert "spark_attn" in module.require_native_symbols(extension)
    extension.spark_attn = None
    with pytest.raises(RuntimeError, match="spark_attn"):
        module.require_native_symbols(extension)
