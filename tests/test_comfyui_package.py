from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import sys
import zipfile
from contextlib import nullcontext
from itertools import pairwise
from pathlib import Path
from types import ModuleType

import pytest
import tomllib

ROOT = Path(__file__).resolve().parents[1]
RETIRED_BENCHMARK_NODES = (
    "SaveMiniMaxH3AVLatentCache",
    "LoadMiniMaxH3AVLatentCache",
    "SaveVideoLosslessUltrafast",
)


@pytest.fixture(autouse=True)
def isolate_package_commands(monkeypatch):
    """Do not let unit tests invoke a package manager in the pytest environment."""
    for variable in (
        "SPARK_H3_KERNEL_WHEEL",
        "SPARK_H3_KERNEL_RELEASE_API",
        "SPARK_COMFY_KITCHEN_SOURCE",
        "SPARK_COMFY_KITCHEN_SUBMODULE_ROOT",
    ):
        monkeypatch.delenv(variable, raising=False)
    run = subprocess.run

    def guarded_run(args, *positional, **kwargs):
        if isinstance(args, (list, tuple)) and args:
            program = Path(args[0]).stem.lower()
            managers = {"uv", "pip", "pip3"}
            invokes_module = any(
                flag == "-m" and module in managers for flag, module in pairwise(args)
            )
            # Only the offline integration test creates temporary virtual environments.
            offline_venv = (
                program == "uv" and args[1:2] == ["venv"]
                and (kwargs.get("env") or {}).get("UV_OFFLINE") == "1"
            )
            if invokes_module or (program in managers and not offline_venv):
                pytest.fail(f"unexpected package manager invocation: {args!r}")
        return run(args, *positional, **kwargs)

    monkeypatch.setattr(subprocess, "run", guarded_run)


def _load(name: str, path: Path, *, mock_host=True):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    original_path = sys.path[:]
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = original_path
    if path.name == "install.py":
        # Tests supply their own host metadata and never back up a real installation.
        if mock_host:
            module._installed_kitchen_version = lambda: None
        module.protect_kitchen = lambda _name: nullcontext()
        module.install_command = lambda *_args, **_kwargs: pytest.fail("unexpected real installation")
    return module


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required")
def test_sparse_scope_workflow_loading():
    result = subprocess.run(
        ["node", "--test", str(ROOT / "tests/comfyui_sparse_scope.cjs")],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_source_workflows_match_current_release():
    builder = _load("workflow_builder", ROOT / "tools/build_comfyui_package.py")
    paths = sorted((ROOT / "workflows").glob("spark_h3_*.json"))
    paths.append(ROOT / "tools/spark_release_toolkit/lightx2v_workflow.json")
    for path in paths:
        workflow = json.loads(path.read_text(encoding="utf-8"))
        spark, = [
            node for node in workflow["nodes"]
            if node["type"].startswith("MiniMaxH3SparkAttention")
        ]
        assert spark["properties"]["ver"] == builder.DEFAULT_VERSION, path
        fields = [item["name"] for item in spark["inputs"] if item["name"] != "model"]
        values = dict(zip(fields, spark["widgets_values"], strict=True))
        assert values == spark["widgets_values_named"], path
        assert fields[-3:] == ["dense_backend", "reblock_layout", "sparse_scope"], path
        assert values["reblock_layout"] == "q_reuse_k" and values["sparse_scope"] == "joint-video", path
        assert {"producer_chunk", "tail_granularity"}.isdisjoint(fields), path


def test_package_workflow_preserves_independent_max(tmp_path):
    builder = _load("layout_builder", ROOT / "tools/build_comfyui_package.py")
    workflow = json.loads((ROOT / "workflows" / builder.WORKFLOWS[0]).read_text(encoding="utf-8"))
    spark, = [node for node in workflow["nodes"] if node["type"] == builder.PACKAGE_SPARK_NODE]
    spark["widgets_values_named"]["reblock_layout"] = "independent-max"
    source = tmp_path / "source.json"
    source.write_text(json.dumps(workflow), encoding="utf-8")
    for arch, node_type in builder.PACKAGE_SPARK_NODES.items():
        target = tmp_path / f"{arch}.json"
        builder.write_workflow(source, target, architecture=arch, version=builder.DEFAULT_VERSION)
        graph = json.loads(target.read_text(encoding="utf-8"))
        node, = [n for n in graph["nodes"] if n["type"] == node_type]
        assert node["widgets_values"][-2:] == ["independent-max", "joint-video"]
        assert node["widgets_values_named"]["reblock_layout"] == "independent-max"


def test_standalone_package_is_small_complete_and_importable(tmp_path):
    builder = _load("build_comfyui_package", ROOT / "tools/build_comfyui_package.py")
    package = builder.assemble(
        tmp_path,
        version="0.1.7",
        publisher_id="test-publisher",
        platform_tag="linux-x86_64",
    )
    assert (package / "__init__.py").is_file()
    assert (package / "comfyui_backend.py").is_file()
    readme = (package / "README.md").read_text(encoding="utf-8")
    assert "](INSTALL.zh-CN.md)" in readme
    assert (package / "INSTALL.zh-CN.md").is_file()
    assert (package / "kitchen_upgrade.py").is_file()
    assert (package / "package_manager.py").is_file()
    assert "packaging>=24" in (package / "requirements.txt").read_text()
    mode_widgets = package / "web/spark_mode_widgets.js"
    assert mode_widgets.is_file()
    mode_widget_source = mode_widgets.read_text(encoding="utf-8")
    assert 'speed: { warmup_mode: "warmup_ratio", warmup_ratio: 0.0 }' in mode_widget_source
    assert 'fidelity: { warmup_mode: "warmup_ratio", warmup_ratio: 0.2 }' in mode_widget_source
    assert 'mode.value = "custom"' in mode_widget_source
    assert '"双采高分辨率二阶段：建议使用 mode=speed → 一键切换"' in mode_widget_source
    assert '"Dense warmup 加速：可使用 dense_backend=kitchen → 一键切换"' in mode_widget_source
    assert "0.98MP / 2MP 保真度优先 → 试用 independent-max" in mode_widget_source
    assert "0.98 / 2 MP · Try independent-max for higher fidelity" in mode_widget_source
    path = Path("locales/zh/nodeDefs.json")
    assert (package / path).read_bytes() == (ROOT / path).read_bytes()
    assert not (package / "locales/zh-TW").exists()
    assert "显存友好型分块 Spark-Attn" in mode_widget_source
    assert "memory-friendly chunked Spark-Attn" in mode_widget_source
    assert "installRef2VAHint" not in mode_widget_source
    assert "_sparkRef2VAHint" not in mode_widget_source
    assert "{ serialize: false }" in mode_widget_source
    node_source = (package / "comfyui_nodes.py").read_text(encoding="utf-8")
    assert 'range(0, tokens, producer_chunk)' in node_source
    assert not (package / "comfyui_ref2va.py").exists()
    assert (package / "h3_sparse_attention/landmark_tree_v2.py").is_file()
    assert (package / "h3_sparse_attention/reblock_workspace.py").is_file()
    assert (package / "comfyui_max_route.py").is_file()
    assert not (package / "h3_sparse_attention/spark_reweight_sm89.py").exists()
    assert not (package / "h3_sparse_attention/processor.py").exists()
    assert not (package / "h3_sparse_attention/spark_integration.py").exists()
    assert not list(package.rglob("spark_reweight_sm*.py"))
    assert not (package / "sol_attn").exists()
    assert {p.name for p in (package / "patches").glob("*.patch")} == {
        "comfy-kitchen-spark-v0.2.45.patch"
    }
    for patch in (package / "patches").glob("*.patch"):
        source = patch.read_text(encoding="utf-8")
        assert "query_anchors:" in source and 'm.attr("SPARK_SEP_VIDEO_ABI")' in source
        assert "exact_mask" in source and 'm.attr("SPARK_EXACT_MASK_ABI")' in source
        assert "diag_max" in source and 'm.attr("SPARK_DIAG_MAX_ABI")' in source
    # Check the assembled files too. Retired paths used to be shipped through
    # both Python and the native patches, even if hidden from the node schema.
    retired = (
        "drop_k", "keep_k", "chunk_path", "spark_split", "spark_attn_chunked",
        "spark_carrier_reblock", "MiniMaxH3BSAAllExactScheduled", "H3_SPARK_MEMORY_TRACE",
        *RETIRED_BENCHMARK_NODES,
    )
    for path in package.rglob("*"):
        if not path.is_file():
            continue
        assert "spark_split" not in path.name.lower()
        if path.suffix in {".py", ".js", ".json", ".patch"}:
            text = path.read_text(encoding="utf-8").lower()
            for token in retired:
                assert token.lower() not in text, (path, token)
    assert not list(package.rglob("__pycache__"))
    assert (package / "assets/adaln_curve_projection.safetensors").is_file()
    assert json.loads((package / "spark_h3_build.json").read_text()) == {
        "architecture": "sm120",
        "backend_release_tag": "comfyui-v0.1.7",
        "cuda_tag": "cu130",
        "kernel_wheels": [],
        "platform": "linux-x86_64",
    }
    assert (package / "convert_larryvrh_lora_comfyui.py").is_file()
    assert sum(path.stat().st_size for path in package.rglob("*") if path.is_file()) < 3_000_000

    metadata = tomllib.loads((package / "pyproject.toml").read_text(encoding="utf-8"))
    assert metadata["project"]["version"] == "0.1.7"
    assert "Operating System :: OS Independent" in metadata["project"]["classifiers"]
    assert "Operating System :: POSIX :: Linux" not in metadata["project"]["classifiers"]
    assert metadata["tool"]["comfy"]["PublisherId"] == "test-publisher"
    assert metadata["tool"]["comfy"]["requires-comfyui"] == (
        ">=0.38.0,<0.49.0,!=0.41.*"
    )

    assert {
        "spark_h3_vdn8_14p4s_t2va.json",
        "spark_h3_lightx2v_768p_8step_lora_14p4s_t2va.json",
        "spark_h3_larryvrh_8step_lora_14p4s_t2va.json",
        "spark_h3_dmad_4step_lora_5p2s_t2va.json",
        "spark_h3_lbh_official_lightx2v_4step_5p2s_i2va.json",
    } == {path.name for path in (package / "workflows").glob("*.json")}
    for workflow_path in (package / "workflows").glob("*.json"):
        workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
        spark_nodes = [
            node
            for node in workflow["nodes"]
            if node.get("type") == "MiniMaxH3SparkAttentionSM120"
        ]
        assert len(spark_nodes) == 1
        spark = spark_nodes[0]
        assert spark["properties"]["cnr_id"] == "comfyui-spark-h3"
        assert spark["properties"]["ver"] == "0.1.7"
        assert spark["widgets_values_named"]["reblock_layout"] == "q_reuse_k"
        assert spark["widgets_values_named"]["topk_mode"] == "topk_ratio"
        assert spark["widgets_values_named"]["dense_backend"] == "inherit"
        assert spark["widgets_values_named"]["dense_layers"] == 0
        expected_mode = (
            "speed"
            if workflow_path.name
            == "spark_h3_lbh_official_lightx2v_4step_5p2s_i2va.json"
            else "fidelity"
        )
        assert spark["widgets_values_named"]["mode"] == expected_mode
        expected_warmup_ratio = 0.0 if expected_mode == "speed" else 0.2
        assert spark["widgets_values_named"]["warmup_mode"] == "warmup_ratio"
        assert spark["widgets_values_named"]["warmup_ratio"] == expected_warmup_ratio
        assert spark["widgets_values_named"]["warmup_steps"] == {
            "spark_h3_vdn8_14p4s_t2va.json": 4,
            "spark_h3_lightx2v_768p_8step_lora_14p4s_t2va.json": 2,
            "spark_h3_larryvrh_8step_lora_14p4s_t2va.json": 2,
            "spark_h3_dmad_4step_lora_5p2s_t2va.json": 1,
            "spark_h3_lbh_official_lightx2v_4step_5p2s_i2va.json": 0,
        }[workflow_path.name]
        assert math.ceil(
            spark["widgets_values_named"]["steps"]
            * spark["widgets_values_named"]["warmup_ratio"]
        ) == {
            "spark_h3_vdn8_14p4s_t2va.json": 4,
            "spark_h3_lightx2v_768p_8step_lora_14p4s_t2va.json": 2,
            "spark_h3_larryvrh_8step_lora_14p4s_t2va.json": 2,
            "spark_h3_dmad_4step_lora_5p2s_t2va.json": 1,
            "spark_h3_lbh_official_lightx2v_4step_5p2s_i2va.json": 0,
        }[workflow_path.name]
        expected_topk = (
            0.1
            if workflow_path.name
            == "spark_h3_lbh_official_lightx2v_4step_5p2s_i2va.json"
            else 0.2
        )
        assert spark["widgets_values_named"]["topk_ratio"] == expected_topk
        assert [entry["name"] for entry in spark["inputs"]] == [
            "model",
            "mode",
            "steps",
            "warmup_mode",
            "warmup_ratio",
            "warmup_steps",
            "topk_mode",
            "topk_ratio",
            "topk_blocks",
            "dense_layers",
            "min_tokens",
            "strict",
            "dense_backend",
            "reblock_layout",
            "sparse_scope",
        ]
        video_vae = next(
            node
            for node in workflow["nodes"]
            if node.get("type") == "VAELoader"
            and "video_vae" in node.get("widgets_values", [""])[0]
        )
        assert video_vae["widgets_values"] == [
            "minimax_h3_video_vae_fp16.safetensors"
        ]
        larry_nodes = [node for node in workflow["nodes"] if node.get("id") == 142]
        if workflow_path.name == "spark_h3_larryvrh_8step_lora_14p4s_t2va.json":
            assert len(larry_nodes) == 1
            assert larry_nodes[0]["type"] == "LoraLoaderModelOnly"
            assert larry_nodes[0]["widgets_values_named"] == {
                "lora_name": "minimax_h3_turbo_v4_step600_ema_comfyui_curve_bf16.safetensors",
                "strength_model": 1.0,
            }
            sampler = next(node for node in workflow["nodes"] if node.get("id") == 123)
            assert sampler["type"] == "KSamplerSelect"
            assert sampler["widgets_values_named"]["sampler_name"] == "euler"

        dmad_nodes = [
            node for node in workflow["nodes"]
            if node.get("type") == "MiniMaxH3DMADSampler"
        ]
        lbh_nodes = [
            node for node in workflow["nodes"]
            if node.get("type") == "MinimaxH3LatentUpscaler3D"
        ]
        if workflow_path.name == "spark_h3_dmad_4step_lora_5p2s_t2va.json":
            assert len(dmad_nodes) == 1
        else:
            assert not dmad_nodes
        if (
            workflow_path.name
            == "spark_h3_lbh_official_lightx2v_4step_5p2s_i2va.json"
        ):
            assert len(lbh_nodes) == 1
            assert lbh_nodes[0]["widgets_values"][0] == (
                "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"
            )
            assert lbh_nodes[0]["widgets_values"] == [
                "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors",
                "target dimensions",
                1344,
                768,
                32,
                False,
                True,
                "cuda",
                "fp16",
            ]
            assert lbh_nodes[0]["widgets_values_named"] == {
                "model_name": "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors",
                "mode": "target dimensions",
                "mode.width": 1344,
                "mode.height": 768,
                "align": 32,
                "enable_temporal_chunking": False,
                "force_unload": True,
                "device": "cuda",
                "precision": "fp16",
            }
            assert spark["widgets_values_named"]["steps"] == 3
            assert spark["widgets_values_named"]["mode"] == "speed"
            assert spark["widgets_values_named"]["warmup_mode"] == "warmup_ratio"
            assert spark["widgets_values_named"]["warmup_ratio"] == 0.0
            assert spark["widgets_values_named"]["warmup_steps"] == 0
            assert spark["widgets_values_named"]["topk_ratio"] == 0.1
            assert any(
                node.get("type") == "LTXVSeparateAVLatent"
                for node in workflow["nodes"]
            )
            assert any(
                node.get("type") == "LTXVConcatAVLatent"
                for node in workflow["nodes"]
            )
            split = next(
                node for node in workflow["nodes"]
                if node.get("type") == "SplitSigmas"
            )
            assert split["widgets_values"] == [4]
            high_sigmas = next(
                node for node in workflow["nodes"]
                if node.get("type") == "ManualSigmas"
                and node.get("title") == "3 step Sigmas"
            )
            assert high_sigmas["widgets_values"] == [
                "0.9035, 0.6316, 0.3158, 0.0000"
            ]
            lora = next(
                node for node in workflow["nodes"]
                if node.get("type") == "LoraLoaderModelOnly"
            )
            assert "lightx2v_turbo_4step_v0.1" in lora["widgets_values"][0]
        else:
            assert not lbh_nodes

    probe = """
import importlib.util
from pathlib import Path
import sys
root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location(
    'comfyui_spark_h3_package', root / '__init__.py',
    submodule_search_locations=[str(root)],
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert 'MiniMaxH3SparkAttentionSM120' in module.NODE_CLASS_MAPPINGS
assert 'MiniMaxH3SolAttentionSM120' in module.NODE_CLASS_MAPPINGS
assert 'MiniMaxH3SparkAttentionSM86' not in module.NODE_CLASS_MAPPINGS
assert 'MiniMaxH3SparkAttentionSM89' not in module.NODE_CLASS_MAPPINGS
assert 'MiniMaxH3SparkAttentionSM86' not in module.NODE_DISPLAY_NAME_MAPPINGS
assert 'MiniMaxH3SparkAttentionSM89' not in module.NODE_DISPLAY_NAME_MAPPINGS
assert set(module.NODE_CLASS_MAPPINGS) == set(module.NODE_DISPLAY_NAME_MAPPINGS)
assert 'MiniMaxH3Ref2VA12FPS480P' not in module.NODE_CLASS_MAPPINGS
spark_inputs = module.NODE_CLASS_MAPPINGS[
    'MiniMaxH3SparkAttentionSM120'
].INPUT_TYPES()
assert {'producer_chunk', 'tail_granularity'}.isdisjoint(spark_inputs['required'])
assert {'producer_chunk', 'tail_granularity'}.isdisjoint(spark_inputs['optional'])
layouts, layout_settings = spark_inputs['optional']['reblock_layout']
assert layouts == ['q_reuse_k', 'independent', 'independent-max']
assert layout_settings['default'] == 'q_reuse_k'
sol_inputs = module.NODE_CLASS_MAPPINGS['MiniMaxH3SolAttentionSM120'].INPUT_TYPES()
assert {'producer_chunk', 'tail_granularity', 'reblock_layout'}.isdisjoint(sol_inputs['optional'])
for workflow_path in (root / 'workflows').glob('*.json'):
    workflow = __import__('json').loads(workflow_path.read_text(encoding='utf-8'))
    spark_nodes = [
        node['type'] for node in workflow['nodes']
        if node.get('type', '').startswith('MiniMaxH3SparkAttention')
    ]
    assert spark_nodes == ['MiniMaxH3SparkAttentionSM120']
    assert spark_nodes[0] in module.NODE_CLASS_MAPPINGS
    spark, = [n for n in workflow['nodes'] if n['type'] == spark_nodes[0]]
    assert [i['name'] for i in spark['inputs']] == [*spark_inputs['required'], *spark_inputs['optional']]
reblock = __import__(
    'comfyui_spark_h3_package.comfyui_reblock_plan', fromlist=['unused']
)
assert reblock.__package__ == 'comfyui_spark_h3_package'
"""
    subprocess.run([sys.executable, "-I", "-c", probe, str(package)], check=True)


def test_standalone_zip_has_one_installable_root(tmp_path):
    builder = _load("build_comfyui_package_zip", ROOT / "tools/build_comfyui_package.py")
    wheel = (
        tmp_path
        / "spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4-cp312-abi3-linux_x86_64.whl"
    )
    wheel.write_bytes(wheel.name.encode())
    package = builder.assemble(
        tmp_path,
        version="0.1.0",
        publisher_id="test",
        kernel_wheels=(wheel,),
        platform_tag="linux-x86_64",
    )
    archive = builder.make_zip(
        package,
        tmp_path,
        version="0.1.0",
        platform_tag="linux-x86_64",
    )
    assert archive.name == "ComfyUI-Spark-H3-0.1.0-linux-x86_64-sm120.zip"
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
    assert names
    assert all(name.startswith("ComfyUI-Spark-H3/") for name in names)
    assert "ComfyUI-Spark-H3/install.py" in names
    assert "ComfyUI-Spark-H3/package_manager.py" in names
    assert "ComfyUI-Spark-H3/pyproject.toml" in names
    assert [name for name in names if name.endswith(".whl")] == [
        "ComfyUI-Spark-H3/wheelhouse/" + wheel.name
    ]
    identity = json.loads((package / "spark_h3_build.json").read_text())
    assert identity["kernel_wheels"] == [wheel.name]
    assert identity["kernel_wheel_sha256"] == {
        wheel.name: hashlib.sha256(wheel.read_bytes()).hexdigest()
    }


@pytest.mark.parametrize("extra_version", ["0.2.37", "0.2.45"])
def test_platform_archive_rejects_multiple_backend_wheels(tmp_path, extra_version):
    builder = _load("spark_single_backend_package", ROOT / "tools/build_comfyui_package.py")
    wheel = tmp_path / "spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4-cp312-abi3-linux_x86_64.whl"
    extra = wheel.with_name(wheel.name.replace("0.2.45", extra_version).replace("-cp312-", "-1-cp312-"))
    for path in (wheel, extra):
        path.touch()
    with pytest.raises(ValueError, match="single spark-h3-kitchen"):
        builder.assemble(
            tmp_path, version="0.2.2", publisher_id="test",
            kernel_wheels=(wheel, extra), platform_tag="linux-x86_64",
        )


@pytest.mark.parametrize("distribution", ["--registry", "--platform=linux-x86_64"])
@pytest.mark.parametrize(
    "args, version, tag",
    [
        ([], "0.2.2", "comfyui-v0.2.2"),
        (["--version", "0.3.0"], "0.3.0", "comfyui-v0.3.0"),
        (["--version", "0.3.0", "--backend-release-tag", "comfyui-v0.2.1"],
         "0.3.0", "comfyui-v0.2.1"),
    ],
)
def test_package_cli_selects_matching_backend(tmp_path, distribution, args, version, tag):
    builder = _load("cli_builder", ROOT / "tools/build_comfyui_package.py")
    assert builder.main([
        distribution, "--publisher-id", "test", "--no-zip",
        "--output-dir", str(tmp_path), *args,
    ]) == 0
    package = tmp_path / builder.PACKAGE_NAME
    assert tomllib.loads((package / "pyproject.toml").read_text())["project"]["version"] == version
    identity = json.loads((package / "spark_h3_build.json").read_text())
    assert identity["backend_release_tag"] == tag


def test_registry_package_routes_kitchen_wheels_to_releases(tmp_path):
    builder = _load(
        "build_comfyui_registry_package", ROOT / "tools/build_comfyui_package.py"
    )
    package = builder.assemble_registry(
        tmp_path / "output",
        version="0.1.3",
        publisher_id="zechengtang",
    )
    metadata = tomllib.loads((package / "pyproject.toml").read_text())
    assert metadata["project"]["name"] == "comfyui-spark-h3"
    assert metadata["project"]["version"] == "0.1.3"
    assert metadata["project"]["requires-python"] == ">=3.12"
    assert metadata["tool"]["comfy"]["PublisherId"] == "zechengtang"
    assert metadata["tool"]["comfy"]["requires-comfyui"] == ">=0.38.0,<0.49.0,!=0.41.*"
    assert not (package / "wheelhouse").exists()
    identity = json.loads((package / "spark_h3_build.json").read_text())
    assert identity["distribution"] == "registry"
    assert identity["architectures"] == ["sm120", "sm86", "sm89"]
    assert identity["platforms"] == ["linux-x86_64", "windows-x86_64"]
    assert identity["kernel_wheels"] == []
    assert identity["backend_source"] == "github-release"
    assert identity["backend_release_tag"] == "comfyui-v0.1.3"
    assert (package / "package_manager.py").read_bytes() == (
        ROOT / "comfyui/package_manager.py"
    ).read_bytes()

    workflows = list((package / "workflows").glob("*.json"))
    assert len(workflows) == 15
    workflow_nodes = set()
    for workflow_path in workflows:
        workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
        spark, = [
            node for node in workflow["nodes"]
            if node.get("type", "").startswith("MiniMaxH3SparkAttention")
        ]
        workflow_nodes.add(spark["type"])
        assert spark["properties"]["Node name for S&R"] == spark["type"]
        fields = [item["name"] for item in spark["inputs"] if item["name"] != "model"]
        assert dict(zip(fields, spark["widgets_values"], strict=True)) == spark["widgets_values_named"]
        assert {"tail_granularity", "producer_chunk"}.isdisjoint(fields)
        assert spark["widgets_values"][-2:] == ["q_reuse_k", "joint-video"]
    assert workflow_nodes == {
        "MiniMaxH3SparkAttentionSM86",
        "MiniMaxH3SparkAttentionSM89",
        "MiniMaxH3SparkAttentionSM120",
    }

    source = (package / "__init__.py").read_text(encoding="utf-8")
    assert "_HIDDEN_ARCHITECTURE_NODES" not in source
    archive = builder.make_registry_zip(
        package, tmp_path / "output", version="0.1.3"
    )
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        path = "locales/zh/nodeDefs.json"
        assert bundle.read(path) == (ROOT / path).read_bytes()
        assert not any(name.startswith("locales/zh-TW/") for name in names)
        assert not any(name.endswith(".whl") for name in names)
        assert [name for name in names if name.endswith(".patch")] == [
            "patches/comfy-kitchen-spark-v0.2.45.patch"
        ]
        for name in names:
            if name.endswith((".py", ".js", ".json")):
                content = bundle.read(name)
                for node in RETIRED_BENCHMARK_NODES:
                    assert node.encode() not in content, (name, node)
    assert "pyproject.toml" in names
    assert "package_manager.py" in names
    assert "kitchen_upgrade.py" in names
    assert not any(name.startswith("ComfyUI-Spark-H3/") for name in names)
    for script in ("install.py", "kernel_builder.py"):
        subprocess.run(
            [sys.executable, str(package / script), "--help"],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )


@pytest.mark.parametrize("distribution", ("standalone", "registry"))
@pytest.mark.parametrize("isolated", (False, True), ids=("normal", "isolated"))
@pytest.mark.parametrize("script", ("install.py", "kernel_builder.py"))
def test_packaged_scripts_run_outside_package(tmp_path, distribution, isolated, script):
    builder = _load(
        "spark_package_script_entrypoints", ROOT / "tools/build_comfyui_package.py"
    )
    if distribution == "registry":
        package = builder.assemble_registry(tmp_path / "build", version="0.1.0")
        archive = builder.make_registry_zip(package, tmp_path, version="0.1.0")
    else:
        package = builder.assemble(
            tmp_path / "build",
            version="0.1.0",
            publisher_id="test",
            architecture="sm86",
            platform_tag="windows-x86_64",
        )
        archive = builder.make_zip(
            package,
            tmp_path,
            version="0.1.0",
            architecture="sm86",
            platform_tag="windows-x86_64",
        )
    unpacked = tmp_path / "portable install 中文"
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(unpacked)
    package = unpacked if distribution == "registry" else unpacked / builder.PACKAGE_NAME

    # -I reproduces the missing script directory in Windows embeddable Python.
    # Run the real CLI from outside the package, without adding it to sys.path.
    command = [sys.executable]
    if isolated:
        command.append("-I")
    command.extend((str((package / script).relative_to(tmp_path)), "--help"))
    result = subprocess.run(
        command,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--kitchen-implementation {0.2.45}" in result.stdout


def test_installer_routes_release_archive_to_matching_kitchen_wheel(tmp_path, monkeypatch):
    installer = _load("spark_comfyui_installer_release_archive", ROOT / "comfyui/install.py")
    from packaging.tags import sys_tags

    wheel_tag = next(sys_tags())
    matching = f"spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4-{wheel_tag}.whl"
    other = f"spark_h3_kitchen-0.2.37+spark.h3.sm120.cu130.4-{wheel_tag}.whl"
    archive_path = tmp_path / "ComfyUI-Spark-H3-0.2.0-linux-x86_64-sm120-cu130.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(f"ComfyUI-Spark-H3/wheelhouse/{matching}", b"matching-wheel")
        archive.writestr(f"ComfyUI-Spark-H3/wheelhouse/{other}", b"other-wheel")

    release = {"assets": [{"name": archive_path.name, "browser_download_url": archive_path.as_uri()}]}
    monkeypatch.setattr(installer.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(json.dumps(release).encode()))
    monkeypatch.setattr(installer, "_runtime_platform_tag", lambda: "linux-x86_64")
    url = installer._matching_release_wheel("https://example.invalid/release", "0.2.45", "sm120", "cu130")
    assert url == archive_path.as_uri()
    installed = []
    monkeypatch.setattr(installer.urllib.request, "urlopen", lambda *_args, **_kwargs: archive_path.open("rb"))
    monkeypatch.setattr(installer, "_install", lambda path, **_kwargs: installed.append((Path(path).name, Path(path).read_bytes())))
    assert installer._install_release_asset(url, "0.2.45", "sm120", "cu130") == "0.2.45"
    assert installed == [(matching, b"matching-wheel")]
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(f"wheelhouse/{other}", b"other-wheel")
        archive.writestr(f"wheelhouse/{matching.replace('cu130.4', 'cu130.1')}", b"obsolete")
        archive.writestr(f"wheelhouse/{matching.replace('cu130.4', 'cu130.3')}", b"obsolete-mask-only")
    assert installer._install_release_asset(url, "0.2.45", "sm120", "cu130") is None
    assert installed == [(matching, b"matching-wheel")]
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(f"wheelhouse/{matching}", b"matching-wheel")
        archive.writestr(f"elsewhere/{matching}", b"duplicate")
    with pytest.raises(RuntimeError, match="expected one matching"):
        installer._install_release_asset(url, "0.2.45", "sm120", "cu130")
    assert installed == [(matching, b"matching-wheel")]


@pytest.mark.parametrize("pinned_tag", [None, "comfyui-v0.2.0"])
def test_installer_uses_matching_or_explicit_backend_release(
    tmp_path, monkeypatch, capsys, pinned_tag
):
    installer = _load("spark_comfyui_installer_registry_route", ROOT / "comfyui/install.py")
    monkeypatch.setattr(installer, "_runtime_platform_tag", lambda: "linux-x86_64")
    if pinned_tag:
        (tmp_path / "spark_h3_build.json").write_text(json.dumps({
            "distribution": "registry",
            "architectures": ["sm120"],
            "platforms": [installer._runtime_platform_tag()],
            "cuda_tag": "cu130",
            "kernel_wheels": [],
            "backend_release_tag": pinned_tag,
        }), encoding="utf-8")
    monkeypatch.setattr(installer, "_node_root", lambda: tmp_path)
    monkeypatch.setattr(installer, "_validate_runtime", lambda **_kwargs: (13, 0))
    monkeypatch.setattr(installer, "_cuda_capability", lambda: (12, 0))
    monkeypatch.setattr(installer, "_backend_available", lambda *_args: False)
    monkeypatch.setattr(installer, "_validate_backend", lambda *_args: None)
    calls = []
    monkeypatch.setattr(installer, "_matching_release_wheel", lambda *args: calls.append(args) or "https://example.invalid/release.zip")
    monkeypatch.setattr(installer, "_install_release_asset", lambda *args: calls.append(args) or args[1])
    assert installer.main(
        ["--skip-dependencies", "--kitchen-base", "0.2.39"]
    ) == 0
    assert calls == [
        (installer.RELEASE_API_PREFIX + (pinned_tag or "comfyui-v0.2.2"), "0.2.45", "sm120", "cu130"),
        ("https://example.invalid/release.zip", "0.2.45", "sm120", "cu130"),
    ]
    assert "--kitchen-base is deprecated and ignored" in capsys.readouterr().err


def test_release_package_accepts_only_cu130_or_newer():
    builder = _load(
        "build_comfyui_package_release_cuda", ROOT / "tools/build_comfyui_package.py"
    )
    assert builder.RELEASE_CUDA_TAGS == ("cu130",)
    with pytest.raises(ValueError, match="expected cu130 or newer"):
        builder.validate_cuda_tag("cu120")
    builder.validate_cuda_tag("cu130")
    builder.validate_cuda_tag("cu131")


@pytest.mark.parametrize("implementation, revision", [
    ("0.2.37", 1), ("0.2.45", 1), ("0.2.37", 2), ("0.2.45", 2),
    ("0.2.37", 3), ("0.2.45", 3), ("0.2.37", 4), ("0.2.39", 4), ("0.2.45rc1", 4),
])
def test_release_package_rejects_stale_or_unsupported_implementations(implementation, revision):
    builder = _load("spark_package_unsupported", ROOT / "tools/build_comfyui_package.py")
    wheel = Path(f"spark_h3_kitchen-{implementation}+spark.h3.sm120.cu130.{revision}-cp312-abi3-linux_x86_64.whl")
    with pytest.raises(ValueError, match="expected implementation"):
        builder._validate_kernel_wheel(wheel, architecture="sm120", cuda_tag="cu130", platform_tag="linux-x86_64")


def test_release_package_rejects_wrong_cuda_or_architecture_wheel(tmp_path):
    builder = _load(
        "build_comfyui_package_wheel_identity", ROOT / "tools/build_comfyui_package.py"
    )
    cu131 = (
        tmp_path
        / "spark_h3_kitchen-0.2.45+spark.h3.sm120.cu131.4-cp312-abi3-linux_x86_64.whl"
    )
    cu131.touch()
    with pytest.raises(ValueError, match="does not match sm120/cu130"):
        builder.assemble(
            tmp_path / "wrong-cuda",
            version="0.1.7",
            publisher_id="test",
            kernel_wheels=(cu131,),
            architecture="sm120",
            cuda_tag="cu130",
            platform_tag="linux-x86_64",
        )

    redundant_040 = (
        tmp_path
        / "spark_h3_kitchen-0.2.40+spark.h3.sm120.cu130.4-cp312-abi3-linux_x86_64.whl"
    )
    redundant_040.touch()
    with pytest.raises(ValueError, match="expected implementation"):
        builder.assemble(
            tmp_path / "redundant-040",
            version="0.1.7",
            publisher_id="test",
            kernel_wheels=(redundant_040,),
            architecture="sm120",
            cuda_tag="cu130",
            platform_tag="linux-x86_64",
        )

    cu131_package = builder.assemble(
        tmp_path / "cu131-package",
        version="0.1.7",
        publisher_id="test",
        architecture="sm120",
        cuda_tag="cu131",
        platform_tag="linux-x86_64",
    )
    with pytest.raises(ValueError, match="package CUDA tag 'cu131'"):
        builder.make_zip(
            cu131_package,
            tmp_path,
            version="0.1.7",
            architecture="sm120",
            cuda_tag="cu130",
            platform_tag="linux-x86_64",
        )

    sm89 = (
        tmp_path
        / "spark_h3_kitchen-0.2.45+spark.h3.sm89.cu130.4-cp312-abi3-linux_x86_64.whl"
    )
    sm89.touch()
    with pytest.raises(ValueError, match="does not match sm120/cu130"):
        builder.assemble(
            tmp_path / "wrong-architecture",
            version="0.1.7",
            publisher_id="test",
            kernel_wheels=(sm89,),
            architecture="sm120",
            cuda_tag="cu130",
            platform_tag="linux-x86_64",
        )


def test_release_package_isolates_linux_and_windows_wheels(tmp_path):
    builder = _load(
        "build_comfyui_package_platform_identity",
        ROOT / "tools/build_comfyui_package.py",
    )
    windows_wheel = (
        tmp_path
        / "spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4-cp312-abi3-win_amd64.whl"
    )
    windows_wheel.touch()
    with pytest.raises(ValueError, match="does not match platform linux-x86_64"):
        builder.assemble(
            tmp_path / "wrong-platform",
            version="0.1.7",
            publisher_id="test",
            kernel_wheels=(windows_wheel,),
            architecture="sm120",
            cuda_tag="cu130",
            platform_tag="linux-x86_64",
        )

    windows_package = builder.assemble(
        tmp_path / "windows-package",
        version="0.1.7",
        publisher_id="test",
        kernel_wheels=(windows_wheel,),
        architecture="sm120",
        cuda_tag="cu130",
        platform_tag="windows-x86_64",
    )
    assert json.loads(
        (windows_package / "spark_h3_build.json").read_text(encoding="utf-8")
    )["platform"] == "windows-x86_64"
    windows_archive = builder.make_zip(
        windows_package,
        tmp_path,
        version="0.1.7",
        architecture="sm120",
        cuda_tag="cu130",
        platform_tag="windows-x86_64",
    )
    assert windows_archive.name == (
        "ComfyUI-Spark-H3-0.1.7-windows-x86_64-sm120-cu130.zip"
    )
    with pytest.raises(ValueError, match="package platform 'windows-x86_64'"):
        builder.make_zip(
            windows_package,
            tmp_path,
            version="0.1.7",
            architecture="sm120",
            cuda_tag="cu130",
            platform_tag="linux-x86_64",
        )

    assert builder._wheel_platform_matches(
        "manylinux_2_28_x86_64", "linux-x86_64"
    )
    assert not builder._wheel_platform_matches("win_amd64", "linux-x86_64")
    assert not builder._wheel_platform_matches(
        "linux_x86_64", "windows-x86_64"
    )


def test_sm89_package_rewrites_workflows_and_archive_name(tmp_path):
    builder = _load("build_comfyui_package_sm89", ROOT / "tools/build_comfyui_package.py")
    package = builder.assemble(
        tmp_path,
        version="0.1.7",
        publisher_id="test",
        architecture="sm89",
        platform_tag="linux-x86_64",
    )
    for workflow_path in (package / "workflows").glob("*.json"):
        workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
        spark = next(
            node
            for node in workflow["nodes"]
            if node.get("type") == "MiniMaxH3SparkAttentionSM89"
        )
        assert spark["properties"]["ver"] == "0.1.7"
        assert spark["properties"]["Node name for S&R"] == spark["type"]
        assert "title" not in spark
    probe = """
import importlib.util
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location(
    'comfyui_spark_h3_sm89_package', root / '__init__.py',
    submodule_search_locations=[str(root)],
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert 'MiniMaxH3SparkAttentionSM89' in module.NODE_CLASS_MAPPINGS
assert 'MiniMaxH3SparkAttentionSM120' not in module.NODE_CLASS_MAPPINGS
assert 'MiniMaxH3SolAttentionSM120' not in module.NODE_CLASS_MAPPINGS
assert 'MiniMaxH3SparkAttentionSM120' not in module.NODE_DISPLAY_NAME_MAPPINGS
assert 'MiniMaxH3SolAttentionSM120' not in module.NODE_DISPLAY_NAME_MAPPINGS
assert set(module.NODE_CLASS_MAPPINGS) == set(module.NODE_DISPLAY_NAME_MAPPINGS)
for workflow_path in (root / 'workflows').glob('*.json'):
    workflow = json.loads(workflow_path.read_text(encoding='utf-8'))
    spark_nodes = [
        node['type'] for node in workflow['nodes']
        if node.get('type', '').startswith('MiniMaxH3SparkAttention')
    ]
    assert spark_nodes == ['MiniMaxH3SparkAttentionSM89']
    assert spark_nodes[0] in module.NODE_CLASS_MAPPINGS
"""
    subprocess.run([sys.executable, "-I", "-c", probe, str(package)], check=True)
    archive = builder.make_zip(
        package,
        tmp_path,
        version="0.1.7",
        architecture="sm89",
        platform_tag="linux-x86_64",
    )
    assert archive.name == "ComfyUI-Spark-H3-0.1.7-linux-x86_64-sm89.zip"
    tagged = builder.make_zip(
        package,
        tmp_path,
        version="0.1.7",
        architecture="sm89",
        cuda_tag="cu130",
        platform_tag="linux-x86_64",
    )
    assert tagged.name == "ComfyUI-Spark-H3-0.1.7-linux-x86_64-sm89-cu130.zip"
    newer_cuda_package = builder.assemble(
        tmp_path / "cu131-sm89",
        version="0.1.7",
        publisher_id="test",
        architecture="sm89",
        cuda_tag="cu131",
        platform_tag="linux-x86_64",
    )
    newer_cuda = builder.make_zip(
        newer_cuda_package,
        tmp_path,
        version="0.1.7",
        architecture="sm89",
        cuda_tag="cu131",
        platform_tag="linux-x86_64",
    )
    assert newer_cuda.name == (
        "ComfyUI-Spark-H3-0.1.7-linux-x86_64-sm89-cu131.zip"
    )


@pytest.mark.parametrize(
    ("architecture", "registered", "hidden"),
    (
        (
            "sm86",
            "MiniMaxH3SparkAttentionSM86",
            (
                "MiniMaxH3SparkAttentionSM89",
                "MiniMaxH3SparkAttentionSM120",
                "MiniMaxH3SolAttentionSM120",
            ),
        ),
        (
            "sm89",
            "MiniMaxH3SparkAttentionSM89",
            (
                "MiniMaxH3SparkAttentionSM86",
                "MiniMaxH3SparkAttentionSM120",
                "MiniMaxH3SolAttentionSM120",
            ),
        ),
        (
            "sm120",
            "MiniMaxH3SparkAttentionSM120",
            ("MiniMaxH3SparkAttentionSM86", "MiniMaxH3SparkAttentionSM89"),
        ),
    ),
)
def test_release_package_registers_only_target_architecture_nodes(
    tmp_path, architecture, registered, hidden
):
    builder = _load(
        f"build_comfyui_package_node_isolation_{architecture}",
        ROOT / "tools/build_comfyui_package.py",
    )
    package = builder.assemble(
        tmp_path / architecture,
        version="0.1.7",
        publisher_id="test",
        architecture=architecture,
        platform_tag="linux-x86_64",
    )
    probe = """
import importlib.util
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
registered = sys.argv[2]
hidden = json.loads(sys.argv[3])
spec = importlib.util.spec_from_file_location(
    f'comfyui_spark_h3_isolated_{registered}', root / '__init__.py',
    submodule_search_locations=[str(root)],
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert registered in module.NODE_CLASS_MAPPINGS
assert registered in module.NODE_DISPLAY_NAME_MAPPINGS
assert all(name not in module.NODE_CLASS_MAPPINGS for name in hidden)
assert all(name not in module.NODE_DISPLAY_NAME_MAPPINGS for name in hidden)
for workflow_path in (root / 'workflows').glob('*.json'):
    workflow = json.loads(workflow_path.read_text(encoding='utf-8'))
    spark_nodes = [
        node for node in workflow['nodes']
        if node.get('type', '').startswith('MiniMaxH3SparkAttention')
    ]
    assert len(spark_nodes) == 1
    assert spark_nodes[0]['type'] == registered
    assert spark_nodes[0]['type'] in module.NODE_CLASS_MAPPINGS
"""
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            probe,
            str(package),
            registered,
            json.dumps(hidden),
        ],
        check=True,
    )
    archive = builder.make_zip(
        package,
        tmp_path,
        version="0.1.7",
        architecture=architecture,
        cuda_tag="cu130",
        platform_tag="linux-x86_64",
    )
    assert archive.name == (
        f"ComfyUI-Spark-H3-0.1.7-linux-x86_64-{architecture}-cu130.zip"
    )


def test_kernel_builder_applies_distinct_local_versions(tmp_path):
    kernel_builder = _load("spark_kernel_builder", ROOT / "comfyui/kernel_builder.py")
    assert tuple(kernel_builder.KITCHEN_IMPLEMENTATION_TARGETS) == ("0.2.45",)
    assert kernel_builder.DEFAULT_KITCHEN_IMPLEMENTATION == "0.2.45"
    assert kernel_builder.SPARK_LOCAL_VERSION == "spark.h3.sm120.cu130.4"
    target = kernel_builder.KITCHEN_IMPLEMENTATION_TARGETS["0.2.45"]
    assert target["revision"] == "ad95d1c60679cc449d42258892885935eef7d591"
    for retired in ("0.2.37", "0.2.39", "0.2.40"):
        with pytest.raises(ValueError, match="unsupported comfy-kitchen implementation"):
            kernel_builder._spark_version(retired)
    for arch in ("sm120", "sm89", "sm86"):
        source = tmp_path / arch
        source.mkdir()
        pyproject = source / "pyproject.toml"
        pyproject.write_text('[project]\nversion = "0.2.45"\n', encoding="utf-8")
        kernel_builder._set_local_version(source, "0.2.45", arch)
        assert f'version = "0.2.45+spark.h3.{arch}.cu130.4"' in pyproject.read_text(encoding="utf-8")

    assert kernel_builder.ARCHITECTURES["sm86"]["cuda_archs"] == "86"
    assert kernel_builder.ARCHITECTURES["sm89"]["cuda_archs"] == "89"
    assert kernel_builder.ARCHITECTURES["sm120"]["cuda_archs"] == "120f"
    with pytest.raises(ValueError, match="expected cu130 or newer"):
        kernel_builder._cuda_architecture("sm120", "cu120")
    assert kernel_builder._cuda_architecture("sm120", "cu130") == "120f"
    assert kernel_builder._cuda_architecture("sm120", "cu131") == "120f"
    assert kernel_builder._cuda_architecture("sm86", "cu130") == "86"
    assert kernel_builder._cuda_architecture("sm89", "cu130") == "89"
    assert kernel_builder.architecture_for_capability((8, 6)) == "sm86"
    assert kernel_builder.architecture_for_capability((8, 9)) == "sm89"
    assert kernel_builder.architecture_for_capability((12, 0)) == "sm120"


@pytest.mark.parametrize("local", [True, False])
def test_kernel_builder_initializes_only_required_top_level_submodules(tmp_path, monkeypatch, local):
    submodules = ["cutlass"]
    kernel_builder = _load(
        "spark_kernel_builder_submodules", ROOT / "comfyui/kernel_builder.py"
    )
    destination = tmp_path / "source"
    calls = []
    if local:
        for name in submodules:
            (tmp_path / name).mkdir()
        monkeypatch.setenv("SPARK_COMFY_KITCHEN_SUBMODULE_ROOT", str(tmp_path))
    else:
        monkeypatch.delenv("SPARK_COMFY_KITCHEN_SUBMODULE_ROOT", raising=False)

    def run(command, *, cwd=None, env=None):
        del env
        calls.append((command, cwd))
        if command[:2] == ["git", "clone"]:
            destination.mkdir()

    monkeypatch.setattr(kernel_builder, "_run", run)
    monkeypatch.setattr(kernel_builder, "_patch_path", lambda _root, _base: tmp_path / "patch")
    monkeypatch.setattr(kernel_builder, "_isolate_distribution", lambda *_args: None)
    monkeypatch.setattr(kernel_builder, "_set_local_version", lambda *_args, **_kwargs: None)
    kernel_builder.prepare_source(
        tmp_path,
        destination,
        source_url="https://example.invalid/comfy-kitchen.git",
    )

    clone = calls[0][0]
    assert "--recursive" not in clone
    assert clone[clone.index("--branch") + 1] == "v0.2.45"
    submodule = next(command for command, _cwd in calls if "submodule" in command)
    assert "--recursive" not in submodule
    assert [path for path in submodule if path.startswith("third_party/")] == [
        f"third_party/{name}" for name in submodules
    ]
    assert ("protocol.file.allow=always" in submodule) == local


def test_kernel_builder_isolates_distribution_and_torch_ops(tmp_path):
    kernel_builder = _load(
        "spark_kernel_builder_isolation", ROOT / "comfyui/kernel_builder.py"
    )
    package = tmp_path / "comfy_kitchen"
    package.mkdir()
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "comfy-kitchen"\nversion = "0.2.45"\n'
        '[project.urls]\nHomepage = "https://github.com/Comfy-Org/comfy-kitchen"\n'
        '[tool.setuptools.packages.find]\ninclude = ["comfy_kitchen*"]\n',
        encoding="utf-8",
    )
    (tmp_path / "setup.py").write_text(
        'package = "comfy_kitchen.backends.cuda"\n', encoding="utf-8"
    )
    (package / "__init__.py").write_text(
        'import comfy_kitchen\n'
        '@torch.library.custom_op("comfy_kitchen::int8_attention", mutates_args=())\n'
        'def op(): pass\n'
        'value = torch.ops.comfy_kitchen.int8_attention\n'
        'flag = os.environ.get("COMFY_KITCHEN_DISABLE_CUDA")\n',
        encoding="utf-8",
    )

    kernel_builder._isolate_distribution(tmp_path)

    assert not package.exists()
    isolated = tmp_path / "spark_h3_kitchen"
    assert isolated.is_dir()
    combined = (tmp_path / "pyproject.toml").read_text() + (
        isolated / "__init__.py"
    ).read_text()
    assert 'name = "spark-h3-kitchen"' in combined
    assert "https://github.com/zechengtang/Spark-H3" in combined
    assert "https://github.com/Comfy-Org/spark-h3-kitchen" not in combined
    assert "spark_h3_kitchen::int8_attention" in combined
    assert "torch.ops.spark_h3_kitchen.int8_attention" in combined
    assert "SPARK_H3_KITCHEN_DISABLE_CUDA" in combined
    assert "COMFY_KITCHEN_DISABLE_CUDA" not in combined
    assert "comfy_kitchen::" not in combined


def test_kernel_builder_recognizes_an_existing_release_wheel(tmp_path, monkeypatch):
    kernel_builder = _load("spark_kernel_builder_repeat", ROOT / "comfyui/kernel_builder.py")
    expected = (
        tmp_path
        / "spark_h3_kitchen-0.2.45+spark.h3.sm120.cu131.4-cp312-abi3-linux_x86_64.whl"
    )
    expected.touch()

    class TemporarySource:
        def __enter__(self):
            return str(tmp_path / "temporary")

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(kernel_builder.tempfile, "TemporaryDirectory", lambda **_kwargs: TemporarySource())
    monkeypatch.setattr(kernel_builder, "prepare_source", lambda *_args, **_kwargs: tmp_path)
    monkeypatch.setattr(
        kernel_builder, "wheel_command", lambda *_args: ["test-builder"]
    )
    run_calls = []
    monkeypatch.setattr(
        kernel_builder,
        "_run",
        lambda *_args, **kwargs: run_calls.append(kwargs),
    )
    assert kernel_builder.build_wheel(
        ROOT,
        tmp_path,
        kitchen_implementation="0.2.45",
        cuda_tag="cu131",
        cuda_archs="120f",
    ) == [expected]
    assert run_calls[-1]["env"]["COMFY_CUDA_ARCHS"] == "120f"
    with pytest.raises(ValueError, match="does not match sm120/cu130"):
        kernel_builder.build_wheel(
            ROOT,
            tmp_path,
            kitchen_implementation="0.2.45",
            cuda_tag="cu130",
            cuda_archs="120a",
        )


def test_installer_selects_matching_implementation_from_local_wheels(tmp_path):
    installer = _load("spark_comfyui_installer", ROOT / "comfyui/install.py")
    from packaging.tags import sys_tags
    tag = next(iter(sys_tags()))
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    assert installer.SUPPORTED_KITCHEN_IMPLEMENTATIONS == ("0.2.45",)
    current = wheelhouse / f"spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4-{tag}.whl"
    current.touch()
    for retired in ("0.2.37", "0.2.39"):
        wheel = current.with_name(current.name.replace("0.2.45", retired))
        wheel.touch()
        assert installer._matching_local_wheel(tmp_path, retired) is None
        assert not installer._wheel_matches(wheel.name, retired)
        assert not installer._wheel_matches(wheel.name, "0.2.45")
    assert installer._matching_local_wheel(tmp_path, "0.2.45") == current
    for rev in (1, 2, 3):
        assert not installer._wheel_matches(current.name.replace("cu130.4", f"cu130.{rev}"), "0.2.45")
    official = f"comfy_kitchen-0.2.45+spark.h3.sm120.cu130.4-{tag}.whl"
    assert not installer._wheel_matches(official, "0.2.45")

    cu131 = (
        wheelhouse
        / f"spark_h3_kitchen-0.2.45+spark.h3.sm120.cu131.4-{tag}.whl"
    )
    cu131.touch()
    assert installer._matching_local_wheel(
        tmp_path, "0.2.45", "sm120", "cu131"
    ) == cu131
    assert not installer._wheel_matches(cu131.name, "0.2.45", "sm120", "cu130")
    assert not installer._wheel_matches(
        current.name, "0.2.45", "sm120", "cu131"
    )

    sm89 = (
        wheelhouse
        / f"spark_h3_kitchen-0.2.45+spark.h3.sm89.cu130.4-{tag}.whl"
    )
    sm89.touch()
    assert installer._matching_local_wheel(tmp_path, "0.2.45", "sm89") == sm89
    assert not installer._wheel_matches(sm89.name, "0.2.45", "sm120")
    assert not installer._wheel_matches(current.name, "0.2.45", "sm89")

    sm86 = (
        wheelhouse
        / f"spark_h3_kitchen-0.2.45+spark.h3.sm86.cu130.4-{tag}.whl"
    )
    sm86.touch()
    assert installer._matching_local_wheel(tmp_path, "0.2.45", "sm86") == sm86
    assert not installer._wheel_matches(sm86.name, "0.2.45", "sm89")


def _upgrade_package(root, monkeypatch, *, hashed=True):
    """Build a deterministic Linux wheelhouse, even when the test host is macOS."""
    from packaging import tags

    installer = _load("spark_upgrade_installer", ROOT / "comfyui/install.py")
    tag = tags.Tag("cp312", "abi3", "linux_x86_64")
    monkeypatch.setattr(tags, "sys_tags", lambda: iter([tag]))
    monkeypatch.setattr(installer, "_node_root", lambda: root)
    monkeypatch.setattr(installer, "_runtime_platform_tag", lambda: "linux-x86_64")
    monkeypatch.setattr(installer, "_validate_runtime", lambda: (13, 0))
    monkeypatch.setattr(installer, "_cuda_capability", lambda: (12, 0))
    monkeypatch.setattr(installer, "_backend_available", lambda *_args: False)
    monkeypatch.setattr(installer, "_matching_release_wheel", lambda *_args: pytest.fail("unexpected download"))
    wheelhouse = root / "wheelhouse"
    wheelhouse.mkdir()
    current = wheelhouse / f"spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4-{tag}.whl"
    current.write_bytes(b"current isolated wheel")
    legacy = [
        wheelhouse / f"{package}-{version}+spark.h3.sm120.cu130.1-{tag}.whl"
        for package, version in (
            ("spark_h3_kitchen", "0.2.37"),
            ("spark_h3_kitchen", "0.2.39"),
            ("comfy_kitchen", "0.2.36"),
            ("comfy_kitchen", "0.2.37"),
            ("comfy_kitchen", "0.2.39"),
        )
    ]
    legacy.append(wheelhouse / f"comfy_kitchen-0.2.37+spark.h3.1-{tag}.whl")
    legacy.append(wheelhouse / f"spark_h3_kitchen-0.2.37+spark.h3.sm120.cu130.4-{tag}.whl")
    legacy.extend(
        wheelhouse / f"spark_h3_kitchen-{implementation}+spark.h3.sm120.cu130.{build}-{tag}.whl"
        for implementation in ("0.2.37", "0.2.45")
        for build in (2, 3)
    )
    for wheel in legacy:
        wheel.write_bytes(wheel.name.encode())
    identity = {
        "architecture": "sm120", "cuda_tag": "cu130", "platform": "linux-x86_64",
        "kernel_wheels": [current.name],
    }
    if hashed:
        identity["kernel_wheel_sha256"] = {current.name: hashlib.sha256(current.read_bytes()).hexdigest()}
    (root / "spark_h3_build.json").write_text(json.dumps(identity), encoding="utf-8")
    return installer, current, legacy


def _check_upgrade_package(installer, root):
    installer._validate_package_identity(
        root, architecture="sm120", cuda_tag="cu130", platform_tag="linux-x86_64"
    )


@pytest.mark.parametrize("hashed", [True, False])
def test_upgrade_keeps_but_never_installs_legacy_wheels(tmp_path, monkeypatch, hashed):
    installer, current, legacy = _upgrade_package(tmp_path, monkeypatch, hashed=hashed)
    _check_upgrade_package(installer, tmp_path)
    assert installer._matching_local_wheel(tmp_path, "0.2.37") is None
    assert installer._matching_local_wheel(tmp_path, "0.2.39") is None
    assert installer._matching_local_wheel(tmp_path, "0.2.45") == current

    calls = []
    monkeypatch.setattr(installer, "_install", lambda path, **kwargs: calls.append((path, kwargs)))
    monkeypatch.setattr(installer, "_validate_backend", lambda *args: calls.append(args))
    assert installer.main(["--skip-dependencies", "--no-source-fallback"]) == 0
    assert calls == [(str(current), {"force": True}), ("0.2.45", "sm120", "cu130")]
    for wheel in legacy:
        assert wheel.read_bytes() == wheel.name.encode()


@pytest.mark.parametrize("hashed", [True, False])
def test_upgrade_old_wheel_cannot_replace_a_missing_listed_wheel(tmp_path, monkeypatch, hashed):
    installer, current, legacy = _upgrade_package(tmp_path, monkeypatch, hashed=hashed)
    current.unlink()
    with pytest.raises(RuntimeError):
        _check_upgrade_package(installer, tmp_path)
    assert all(wheel.is_file() for wheel in legacy)


def test_upgrade_candidate_search_is_limited_to_the_manifest(tmp_path, monkeypatch):
    installer, current, _ = _upgrade_package(tmp_path, monkeypatch)
    # Same version and platform, but a different wheel build tag.
    stray = current.with_name(current.name.replace("-cp312-", "-1-cp312-"))
    stray.write_bytes(b"compatible filename, absent from manifest")
    assert installer._wheel_matches(stray.name, "0.2.45")
    assert installer._matching_local_wheel(tmp_path, "0.2.45") == current


def test_upgrade_standalone_node_requires_a_manifest(tmp_path, monkeypatch):
    installer, _, _ = _upgrade_package(tmp_path, monkeypatch)
    monkeypatch.setattr(installer, "__file__", str(tmp_path / "install.py"))
    (tmp_path / "spark_h3_build.json").unlink()
    with pytest.raises(RuntimeError, match="build identity is missing"):
        _check_upgrade_package(installer, tmp_path)


@pytest.mark.parametrize("extra", [
    "unrelated_package-1.0-py3-none-any.whl",
    "broken.whl",
    "spark_h3_kitchen-0.2.45+spark.h3.sm86.cu130.4-cp312-abi3-linux_x86_64.whl",
    "spark_h3_kitchen-0.2.40+spark.h3.sm120.cu130.1-cp312-abi3-linux_x86_64.whl",
    "spark_h3_kitchen-0.2.37+spark.h3.sm120.cu130.9-cp312-abi3-linux_x86_64.whl",
    "comfy_kitchen-0.2.36-cp312-abi3-linux_x86_64.whl",
])
def test_upgrade_rejects_unrecognized_extra_wheels(tmp_path, monkeypatch, extra):
    installer, current, _ = _upgrade_package(tmp_path, monkeypatch)
    unexpected = current.with_name(extra)
    unexpected.write_bytes(b"unrecognized wheel")
    with pytest.raises(RuntimeError):
        _check_upgrade_package(installer, tmp_path)
    assert unexpected.read_bytes() == b"unrecognized wheel"


@pytest.mark.parametrize("damage", ["changed-wheel", "missing-digest", "invalid-digest"])
def test_upgrade_rejects_damaged_listed_wheel_or_checksum(tmp_path, monkeypatch, damage):
    installer, current, _ = _upgrade_package(tmp_path, monkeypatch)
    if damage == "changed-wheel":
        current.write_bytes(b"tampered")
    else:
        manifest = tmp_path / "spark_h3_build.json"
        identity = json.loads(manifest.read_text())
        identity["kernel_wheel_sha256"] = {} if damage == "missing-digest" else {current.name: "invalid"}
        manifest.write_text(json.dumps(identity))
    with pytest.raises(RuntimeError):
        _check_upgrade_package(installer, tmp_path)


@pytest.mark.parametrize("target", ["listed", "legacy", "wheelhouse"])
def test_upgrade_rejects_symlinked_wheels_and_wheelhouse(tmp_path, monkeypatch, target):
    installer, current, legacy = _upgrade_package(tmp_path, monkeypatch)
    link = {"listed": current, "legacy": legacy[0], "wheelhouse": current.parent}[target]
    destination = tmp_path / "outside"
    link.rename(destination)
    try:
        link.symlink_to(destination, target_is_directory=destination.is_dir())
    except OSError as error:
        pytest.skip(f"cannot create symlink on this host: {error}")
    with pytest.raises(RuntimeError):
        _check_upgrade_package(installer, tmp_path)
    assert link.is_symlink() and destination.exists()


@pytest.fixture
def offline_installer(tmp_path, monkeypatch):
    installer, _, _ = _upgrade_package(tmp_path, monkeypatch)

    def unexpected(*_args, **_kwargs):
        pytest.fail("offline preflight must not install, download or compile anything")

    def installed_version(name):
        if name == "packaging":
            return "24.2"
        if name == "spark-h3-kitchen":
            raise installer.metadata.PackageNotFoundError(name)
        unexpected()

    monkeypatch.setattr(installer.metadata, "version", installed_version)
    monkeypatch.setattr(installer, "_install_requirements", unexpected)
    monkeypatch.setattr(installer, "_install", unexpected)
    monkeypatch.setattr(installer, "_install_release_asset", unexpected)
    monkeypatch.setattr(installer.urllib.request, "urlopen", unexpected)
    kernel_builder = ModuleType("kernel_builder")
    kernel_builder.install_from_source = unexpected
    monkeypatch.setitem(sys.modules, "kernel_builder", kernel_builder)
    return installer


def test_offline_rejects_source_build(offline_installer, capsys):
    with pytest.raises(SystemExit) as error:
        offline_installer.main(["--offline", "--source"])
    assert error.value.code == 2
    assert "--offline" in capsys.readouterr().err


def test_offline_requires_local_wheels_and_never_falls_back(offline_installer, tmp_path):
    url = "https://example.invalid/spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4-cp312-abi3-linux_x86_64.whl"
    with pytest.raises(RuntimeError, match="local --wheel"):
        offline_installer.main(["--offline", "--wheel", url])
    # A Registry overlay can leave an old .37 wheel in an otherwise empty wheelhouse.
    (tmp_path / "wheelhouse" / Path(url).name).unlink()
    (tmp_path / "spark_h3_build.json").write_text(json.dumps({
        "distribution": "registry", "architectures": ["sm120"],
        "platforms": ["linux-x86_64"], "cuda_tag": "cu130", "kernel_wheels": [],
    }))
    with pytest.raises(RuntimeError, match="no compatible local"):
        offline_installer.main(["--offline", "--kitchen-implementation", "0.2.45"])


@pytest.mark.parametrize("retired", ("0.2.37", "0.2.39"))
def test_rejects_explicit_retired_implementations(offline_installer, tmp_path, retired):
    with pytest.raises(SystemExit) as error:
        offline_installer.main(["--offline", "--kitchen-implementation", retired])
    assert error.value.code == 2
    wheel = tmp_path / f"spark_h3_kitchen-{retired}+spark.h3.sm120.cu130.4-cp312-abi3-linux_x86_64.whl"
    wheel.touch()
    with pytest.raises(RuntimeError, match="unsupported spark-h3-kitchen implementation|does not match"):
        offline_installer.main(["--offline", "--wheel", str(wheel)])
    with pytest.raises(RuntimeError, match="does not match"):
        offline_installer.main(["--offline", "--wheel", str(wheel), "--kitchen-implementation", "0.2.45"])


@pytest.mark.parametrize("issue", [
    "not-provided", "missing-file", "wrong-package", "wrong-version", "spark-local",
    "wrong-platform", "wrong-name-in-metadata", "wrong-version-in-metadata",
    "missing-metadata", "duplicate-metadata", "bad-zip",
])
def test_offline_rejects_missing_or_mislabeled_official_wheel_before_install(
    tmp_path, monkeypatch, offline_installer, issue
):
    monkeypatch.setattr(offline_installer, "_installed_kitchen_version", lambda: "0.2.36+spark.h3.sm120.cu130.1")
    filename = {
        "wrong-package": "spark_h3_kitchen-0.2.36-cp312-abi3-linux_x86_64.whl",
        "wrong-version": "comfy_kitchen-0.2.39-cp312-abi3-linux_x86_64.whl",
        "spark-local": "comfy_kitchen-0.2.36+spark.h3.sm120.cu130.1-cp312-abi3-linux_x86_64.whl",
        "wrong-platform": "comfy_kitchen-0.2.36-cp312-abi3-win_amd64.whl",
    }.get(issue, "comfy_kitchen-0.2.36-cp312-abi3-linux_x86_64.whl")
    official = tmp_path / filename
    arguments = ["--offline"]
    if issue != "not-provided":
        arguments.extend(["--official-kitchen-wheel", str(official)])
    if issue == "bad-zip":
        official.write_bytes(b"not a zip")
    elif issue not in ("missing-file", "not-provided"):
        name = "spark-h3-kitchen" if issue == "wrong-name-in-metadata" else "comfy-kitchen"
        version = "0.2.36+spark.h3.sm120.cu130.1" if issue == "wrong-version-in-metadata" else "0.2.36"
        metadata = f"Name: {name}\nVersion: {version}\n"
        with zipfile.ZipFile(official, "w") as archive:
            if issue != "missing-metadata":
                archive.writestr("comfy_kitchen-0.2.36.dist-info/METADATA", metadata)
            if issue == "duplicate-metadata":
                archive.writestr("other-0.2.36.dist-info/METADATA", metadata)
    with pytest.raises(RuntimeError, match="--official-kitchen-wheel|invalid official"):
        offline_installer.main(arguments)


def test_offline_migration_uses_local_official_wheel_and_scopes_environment(
    tmp_path, monkeypatch, offline_installer
):
    official = tmp_path / "comfy_kitchen-0.2.36-cp312-abi3-linux_x86_64.whl"
    with zipfile.ZipFile(official, "w") as archive:
        archive.writestr("comfy_kitchen-0.2.36.dist-info/METADATA", "Name: comfy-kitchen\nVersion: 0.2.36\n")
    monkeypatch.delenv("PIP_NO_INDEX", raising=False)
    monkeypatch.setenv("UV_OFFLINE", "0")
    installed = []

    def install(path, *, force):
        assert force and Path(path).is_file()
        assert os.environ["PIP_NO_INDEX"] == os.environ["UV_OFFLINE"] == "1"
        installed.append(Path(path))

    monkeypatch.setattr(offline_installer, "_install", install)
    monkeypatch.setattr(
        offline_installer, "_installed_kitchen_version",
        lambda: "0.2.36" if official in installed else "0.2.36+spark.h3.sm120.cu130.1",
    )
    monkeypatch.setattr(offline_installer, "_validate_backend", lambda *_args: None)
    validated = []
    monkeypatch.setattr(offline_installer, "_validate_official_kitchen", validated.append)
    assert offline_installer.main(["--offline", "--official-kitchen-wheel", str(official)]) == 0
    assert installed == [next((tmp_path / "wheelhouse").glob("*0.2.45+*cu130.4-*.whl")), official]
    assert validated == ["0.2.36"]
    assert "PIP_NO_INDEX" not in os.environ and os.environ["UV_OFFLINE"] == "0"


def test_installer_resolves_implementation_without_host_kitchen(monkeypatch):
    installer = _load("spark_comfyui_installer_implementation", ROOT / "comfyui/install.py", mock_host=False)
    monkeypatch.setattr(
        installer.metadata,
        "version",
        lambda _name: (_ for _ in ()).throw(installer.metadata.PackageNotFoundError()),
    )
    assert installer._resolve_kitchen_implementation() == "0.2.45"
    assert installer._resolve_kitchen_implementation("0.2.45") == "0.2.45"
    for retired in ("0.2.37", "0.2.39", "0.2.40"):
        with pytest.raises(RuntimeError, match="unsupported spark-h3-kitchen implementation"):
            installer._resolve_kitchen_implementation(retired)


@pytest.mark.parametrize("host", [
    "invalid", "0.2.37", "0.2.39", "0.2.44", "0.2.45rc1", "0.2.45", "0.2.45+cu130", "0.2.100",
])
def test_installer_resolves_45_independently_of_host(monkeypatch, host):
    installer = _load("spark_installer_host", ROOT / "comfyui/install.py")
    monkeypatch.setattr(installer, "_installed_kitchen_version", lambda: host)
    assert installer._resolve_kitchen_implementation() == "0.2.45"
    assert installer._resolve_kitchen_implementation("0.2.45") == "0.2.45"


@pytest.mark.parametrize(
    ("version", "expected"),
    (
        (None, False),
        ("0.2.37", False),
        ("0.2.39+cu130", False),
        ("0.2.35+spark.h3.sm120.cu130.1", True),
        ("0.2.36+spark.h3.sm86.cu130.1", True),
        ("0.2.37+spark.h3.sm89.cu131.1", True),
        ("0.2.39+spark.h3.sm120.cu130.1", True),
    ),
)
def test_installer_detects_legacy_replacement_wheels_by_local_identity(version, expected):
    installer = _load("spark_comfyui_installer_legacy_identity", ROOT / "comfyui/install.py")
    assert installer._is_legacy_spark_kitchen(version) is expected


def test_installer_restores_legacy_kitchen_and_validates_official_package(monkeypatch, capsys):
    installer = _load("spark_comfyui_installer_legacy_restore", ROOT / "comfyui/install.py")
    versions = iter(("0.2.39+spark.h3.sm120.cu130.1", "0.2.39"))
    monkeypatch.setattr(installer, "_installed_kitchen_version", lambda: next(versions))
    validated = []
    monkeypatch.setattr(installer, "_validate_official_kitchen", validated.append)
    installs = []
    monkeypatch.setattr(
        installer,
        "_install",
        lambda specification, **kwargs: installs.append((specification, kwargs)),
    )

    assert installer._restore_legacy_kitchen()
    assert installs == [("comfy-kitchen===0.2.39", {"force": True})]
    assert validated == ["0.2.39"]
    output = capsys.readouterr().out
    assert "detected legacy comfy-kitchen replacement" in output
    assert "restored official comfy-kitchen" in output


def test_installer_does_not_reinstall_official_kitchen(monkeypatch):
    installer = _load("spark_comfyui_installer_official_noop", ROOT / "comfyui/install.py")
    monkeypatch.setattr(installer, "_installed_kitchen_version", lambda: "0.2.40")
    monkeypatch.setattr(
        installer,
        "_install",
        lambda *_args, **_kwargs: pytest.fail("official comfy-kitchen must not be reinstalled"),
    )
    assert not installer._restore_legacy_kitchen()


def test_installer_fails_if_legacy_kitchen_restore_does_not_clean_identity(monkeypatch):
    installer = _load("spark_comfyui_installer_legacy_restore_failure", ROOT / "comfyui/install.py")
    legacy = "0.2.37+spark.h3.sm89.cu130.1"
    monkeypatch.setattr(installer, "_installed_kitchen_version", lambda: legacy)
    monkeypatch.setattr(installer, "_install", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        installer, "_validate_official_kitchen", lambda *_args: pytest.fail("stale identity was accepted")
    )
    with pytest.raises(RuntimeError, match="failed to restore the official comfy-kitchen"):
        installer._restore_legacy_kitchen()


def test_installer_requires_cu130_or_newer(monkeypatch, capsys):
    installer = _load("spark_comfyui_installer_cuda", ROOT / "comfyui/install.py")
    torch_stub = ModuleType("torch")
    torch_stub.__version__ = "2.12.0+cu120"
    torch_stub.version = ModuleType("torch.version")
    torch_stub.version.cuda = "12.0"
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "triton", ModuleType("triton"))

    with pytest.raises(RuntimeError, match="requires PyTorch CUDA 13.0 or newer"):
        installer._validate_runtime()
    torch_stub.version.cuda = "13.0"
    torch_stub.__version__ = "2.11.9+cu130"
    assert installer._validate_runtime() == (13, 0)
    torch_stub.__version__ = "2.12.0+cu130"
    assert installer._validate_runtime() == (13, 0)
    torch_stub.__version__ = "2.13.0+cu130"
    assert installer._validate_runtime() == (13, 0)
    torch_stub.version.cuda = "13.2"
    assert installer._validate_runtime() == (13, 2)
    assert "newer than the cu130 wheel target" in capsys.readouterr().err


def test_installer_validates_runtime_and_package_platform(monkeypatch, tmp_path):
    installer = _load(
        "spark_comfyui_installer_platform", ROOT / "comfyui/install.py"
    )
    monkeypatch.setattr(installer.sys, "platform", "linux")
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    assert installer._runtime_platform_tag() == "linux-x86_64"
    monkeypatch.setattr(installer.sys, "platform", "win32")
    monkeypatch.setattr(installer.platform, "machine", lambda: "AMD64")
    assert installer._runtime_platform_tag() == "windows-x86_64"

    identity = {
        "architecture": "sm89",
        "cuda_tag": "cu130",
        "platform": "windows-x86_64",
        "kernel_wheels": [],
    }
    (tmp_path / "spark_h3_build.json").write_text(
        json.dumps(identity), encoding="utf-8"
    )
    installer._validate_package_identity(
        tmp_path,
        architecture="sm89",
        cuda_tag="cu130",
        platform_tag="windows-x86_64",
    )
    with pytest.raises(RuntimeError, match="platform='windows-x86_64'"):
        installer._validate_package_identity(
            tmp_path,
            architecture="sm89",
            cuda_tag="cu130",
            platform_tag="linux-x86_64",
        )

    registry_identity = {
        "distribution": "registry",
        "architectures": ["sm86", "sm89", "sm120"],
        "cuda_tag": "cu130",
        "platforms": ["linux-x86_64", "windows-x86_64"],
        "kernel_wheels": [],
    }
    (tmp_path / "spark_h3_build.json").write_text(
        json.dumps(registry_identity), encoding="utf-8"
    )
    installer._validate_package_identity(
        tmp_path,
        architecture="sm86",
        cuda_tag="cu130",
        platform_tag="linux-x86_64",
    )
    with pytest.raises(RuntimeError, match="does not support sm90"):
        installer._validate_package_identity(
            tmp_path,
            architecture="sm90",
            cuda_tag="cu130",
            platform_tag="linux-x86_64",
        )


@pytest.mark.parametrize(
    ("cuda_version", "capability", "extra_args", "expected"),
    (
        ((13, 0), (12, 0), (), ("sm120", "cu130", None)),
        ((13, 0), (8, 6), ("--kitchen-implementation", "0.2.45"), ("sm86", "cu130", None)),
        ((13, 0), (8, 9), (), ("sm89", "cu130", None)),
        ((13, 2), (12, 0), (), ("sm120", "cu132", None)),
    ),
)
def test_installer_source_build_routes_isolated_identity(
    monkeypatch, cuda_version, capability, extra_args, expected
):
    installer = _load(
        f"spark_comfyui_installer_route_{capability}_{cuda_version}",
        ROOT / "comfyui/install.py",
    )
    monkeypatch.setattr(installer, "_runtime_platform_tag", lambda: "linux-x86_64")
    monkeypatch.setattr(installer, "_install", lambda *_args, **_kwargs: pytest.fail("unexpected install"))
    monkeypatch.setattr(
        installer, "_restore_legacy_kitchen", lambda *_args: pytest.fail("no legacy backend in this test")
    )
    calls = []
    monkeypatch.setattr(
        installer,
        "_validate_runtime",
        lambda: cuda_version,
    )
    monkeypatch.setattr(installer, "_cuda_capability", lambda: capability)
    monkeypatch.setattr(installer, "_backend_available", lambda *_args: False)
    monkeypatch.setattr(installer, "_validate_backend", lambda *_args: None)
    monkeypatch.setattr(
        installer,
        "_install_requirements",
        lambda _root: pytest.fail("--skip-dependencies must skip requirements"),
    )
    kernel_builder = ModuleType("kernel_builder")
    kernel_builder.install_from_source = lambda *_args, **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "kernel_builder", kernel_builder)

    assert installer.main(
        [
            "--source",
            "--skip-dependencies",
            *extra_args,
        ]
    ) == 0
    assert len(calls) == 1
    assert calls[0]["kitchen_implementation"] == "0.2.45"
    assert (
        calls[0]["architecture"],
        calls[0]["cuda_tag"],
        calls[0]["cuda_archs"],
    ) == expected


@pytest.mark.parametrize("cuda_version", ((13, 2), (13, 3), (14, 0)))
@pytest.mark.parametrize("explicit_wheel", (False, True))
@pytest.mark.parametrize(
    ("host", "implementation"),
    (("0.2.37", None), ("0.2.45", None), ("0.2.37", "0.2.45")),
)
def test_installer_automatically_tries_cu130_wheel_on_newer_cuda(
    tmp_path, monkeypatch, cuda_version, explicit_wheel,
    host, implementation
):
    installer = _load("spark_comfyui_installer_newer_cuda", ROOT / "comfyui/install.py")
    monkeypatch.setattr(installer, "_installed_kitchen_version", lambda: host)
    monkeypatch.setattr(installer, "_runtime_platform_tag", lambda: "linux-x86_64")
    from packaging.tags import sys_tags

    wheel_tag = next(sys_tags())
    wheel = tmp_path / "wheelhouse" / (
        f"spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4-{wheel_tag}.whl"
    )
    wheel.parent.mkdir()
    wheel.touch()
    (tmp_path / "spark_h3_build.json").write_text(json.dumps({
        "architecture": "sm120", "cuda_tag": "cu130",
        "platform": installer._runtime_platform_tag(),
        "kernel_wheels": [wheel.name],
    }), encoding="utf-8")
    monkeypatch.setattr(installer, "_node_root", lambda: tmp_path)
    monkeypatch.setattr(installer, "_validate_runtime", lambda **_kwargs: cuda_version)
    monkeypatch.setattr(installer, "_cuda_capability", lambda: (12, 0))
    monkeypatch.setattr(installer, "_backend_available", lambda *_args: False)
    monkeypatch.setattr(installer, "_matching_release_wheel", lambda *_args: (_ for _ in ()).throw(AssertionError("unexpected download")))
    installed = []
    monkeypatch.setattr(
        installer,
        "_restore_legacy_kitchen",
        lambda *_args: pytest.fail("clean official Kitchen must be left untouched"),
    )
    monkeypatch.setattr(installer, "_install", lambda path, **_kwargs: installed.append(path))
    monkeypatch.setattr(installer, "_validate_backend", lambda *args: installed.append(args))
    arguments = ["--skip-dependencies"]
    if implementation is not None:
        arguments += ["--kitchen-implementation", implementation]
    if explicit_wheel:
        arguments += ["--wheel", str(wheel)]
    assert installer.main(arguments) == 0
    assert installed == [
        str(wheel),
        ("0.2.45", "sm120", "cu130"),
    ]


def test_installer_backend_probe_ignores_stale_parent_modules(tmp_path, monkeypatch):
    installer = _load("spark_comfyui_installer_probe", ROOT / "comfyui/install.py")
    package = tmp_path / "spark_h3_kitchen" / "backends"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text(
        "def int8_attention(): return None\n"
        "def prequantize_int8_attention(): return None\n"
        "def int8_attention_from_prequantized(): return None\n"
        "def int8_attention_is_available(): return True\n",
        encoding="utf-8",
    )
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "cuda.py").write_text(
        "class Native:\n"
        "    SPARK_SEP_VIDEO_ABI = 1\n"
        "    SPARK_EXACT_MASK_ABI = 1\n"
        "    SPARK_DIAG_MAX_ABI = 1\n"
        "    def spark_attn(self):\n        return None\n"
        "_C = Native()\n"
        "def spark_attn(query_anchors=None, reference_blocks=-1, exact_mask=None, diag_max=False):\n"
        "    return None\n",
        encoding="utf-8",
    )
    dist_info = tmp_path / "spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\n"
        "Name: spark-h3-kitchen\n"
        "Version: 0.2.45+spark.h3.sm120.cu130.4\n",
        encoding="utf-8",
    )
    existing_pythonpath = installer.os.environ.get("PYTHONPATH")
    pythonpath = str(tmp_path)
    if existing_pythonpath:
        pythonpath += installer.os.pathsep + existing_pythonpath
    monkeypatch.setenv("PYTHONPATH", pythonpath)

    # Model the first installer check having loaded spark-h3-kitchen in
    # this process.  The fresh subprocess must see the updated package on disk
    # instead of these stale module objects.
    monkeypatch.setitem(sys.modules, "spark_h3_kitchen", ModuleType("spark_h3_kitchen"))
    monkeypatch.setitem(
        sys.modules, "spark_h3_kitchen.backends", ModuleType("spark_h3_kitchen.backends")
    )
    monkeypatch.setitem(
        sys.modules,
        "spark_h3_kitchen.backends.cuda",
        ModuleType("spark_h3_kitchen.backends.cuda"),
    )

    assert installer._backend_available("0.2.45")
    assert not installer._backend_available("0.2.36")
    assert not installer._backend_available("0.2.37")
    metadata = dist_info / "METADATA"
    current = metadata.read_text()
    metadata.write_text(current.replace("cu130.4", "cu130.1"))
    assert not installer._backend_available("0.2.45")
    metadata.write_text(current.replace("cu130.4", "cu130.2"))
    assert not installer._backend_available("0.2.45")
    metadata.write_text(current.replace("cu130.4", "cu130.3"))
    assert not installer._backend_available("0.2.45")
    metadata.write_text(current)
    source = (package / "cuda.py").read_text()
    (package / "cuda.py").write_text(source.replace("query_anchors=None, ", ""))
    assert not installer._backend_available("0.2.45")
    (package / "cuda.py").write_text(source.replace("SPARK_SEP_VIDEO_ABI", "OLD_ABI"))
    assert not installer._backend_available("0.2.45")
    (package / "cuda.py").write_text(source.replace(", exact_mask=None", ""))
    assert not installer._backend_available("0.2.45")
    (package / "cuda.py").write_text(source.replace("SPARK_EXACT_MASK_ABI", "OLD_MASK_ABI"))
    assert not installer._backend_available("0.2.45")
    (package / "cuda.py").write_text(source.replace(", diag_max=False", ""))
    assert not installer._backend_available("0.2.45")
    (package / "cuda.py").write_text(source.replace("SPARK_DIAG_MAX_ABI", "OLD_PEAK_ABI"))
    assert not installer._backend_available("0.2.45")


def test_installer_validation_does_not_reimport_cached_backend(monkeypatch, capsys):
    installer = _load("spark_comfyui_installer_validate", ROOT / "comfyui/install.py")
    monkeypatch.setattr(
        installer, "_backend_available", lambda _base, _architecture, _cuda_tag: True
    )
    stale = ModuleType("spark_h3_kitchen.backends.cuda")
    monkeypatch.setitem(sys.modules, "spark_h3_kitchen.backends.cuda", stale)

    installer._validate_backend("0.2.45")

    assert "SM120 CU130 backend is ready" in capsys.readouterr().out


@pytest.mark.parametrize("tool", ("path-uv", "module-uv", "pip", "broken-path-uv"))
def test_package_manager_selects_existing_tools(monkeypatch, tmp_path, tool):
    manager = _load("spark_package_manager", ROOT / "comfyui/package_manager.py")
    python = str(tmp_path / "ComfyUI env" / "python")
    uv = str(tmp_path / "tools" / "uv")
    probes = []
    monkeypatch.setattr(
        manager.shutil,
        "which",
        lambda name: (
            uv if name == "uv" and tool in {"path-uv", "broken-path-uv"} else None
        ),
    )

    def available(command):
        probes.append(command)
        if tool == "path-uv":
            return True  # Both uv and pip exist; PATH uv must win.
        if tool in {"module-uv", "broken-path-uv"}:
            return command == [python, "-m", "uv"]
        return command == [python, "-m", "pip"]

    monkeypatch.setattr(manager, "_available", available)
    monkeypatch.setattr(manager, "_check_pip_destination", lambda _: None)
    if tool == "pip":
        prefix = [python, "-m", "pip"]
        expected_install = [*prefix, "install"]
        expected_build = [*prefix, "wheel", "--no-deps", "--wheel-dir", str(tmp_path)]
    else:
        prefix = [uv] if tool == "path-uv" else [python, "-m", "uv"]
        expected_install = [*prefix, "pip", "install", "--python", python]
        expected_build = [
            *prefix,
            "build",
            "--wheel",
            "--python",
            python,
            "--out-dir",
            str(tmp_path),
        ]
    assert manager.install_command(python) == expected_install
    assert manager.wheel_command(python, tmp_path) == expected_build
    if tool == "path-uv":
        assert probes == [[uv], [uv]]


@pytest.mark.parametrize(
    "failure",
    (
        FileNotFoundError(),
        subprocess.TimeoutExpired("uv", 5),
        subprocess.CalledProcessError(1, "uv"),
    ),
)
def test_package_manager_treats_failed_probes_as_unavailable(monkeypatch, failure):
    manager = _load("spark_package_manager_probe", ROOT / "comfyui/package_manager.py")

    def run(*_args, **kwargs):
        assert kwargs["timeout"] == 5
        raise failure

    monkeypatch.setattr(manager.subprocess, "run", run)
    assert not manager._available(["uv"])


def test_package_manager_reports_missing_tools_without_bootstrap(monkeypatch):
    manager = _load(
        "spark_package_manager_missing", ROOT / "comfyui/package_manager.py"
    )
    monkeypatch.setattr(manager.shutil, "which", lambda _name: None)
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(manager.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="no usable uv or pip"):
        manager.install_command(sys.executable)
    assert calls == [
        [sys.executable, "-m", "uv", "--version"],
        [sys.executable, "-m", "pip", "--version"],
    ]


def test_installer_preserves_install_arguments(monkeypatch, tmp_path):
    installer = _load("spark_installer_commands", ROOT / "comfyui/install.py")
    prefix = ["uv", "pip", "install", "--python", sys.executable]
    targets = []

    def install_command(python):
        targets.append(python)
        return prefix[:]

    monkeypatch.setattr(installer, "install_command", install_command)
    calls = []
    monkeypatch.setattr(
        installer.subprocess,
        "run",
        lambda command, **kwargs: calls.append((command, kwargs)),
    )
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("packaging>=24\n", encoding="utf-8")
    installer._install_requirements(tmp_path)
    wheel = str(tmp_path / "backend wheel.whl")
    installer._install(wheel, force=True)
    assert targets == [sys.executable, sys.executable]
    assert calls == [
        ([*prefix, f"-r{requirements}"], {"check": True}),
        ([*prefix, "--force-reinstall", "--no-deps", wheel], {"check": True}),
    ]


def test_installer_does_not_retry_failed_installs_with_another_tool(monkeypatch):
    installer = _load("spark_installer_failure", ROOT / "comfyui/install.py")
    selections = []

    def install_command(python):
        selections.append(python)
        return ["uv", "pip", "install", "--python", python]

    monkeypatch.setattr(installer, "install_command", install_command)
    calls = []
    failure = subprocess.CalledProcessError(2, "uv pip install")

    def run(command, **_kwargs):
        calls.append(command)
        raise failure

    monkeypatch.setattr(installer.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError) as error:
        installer._install("backend.whl", force=True)
    assert error.value is failure
    assert selections == [sys.executable]
    assert len(calls) == 1


@pytest.mark.parametrize("use_uv", (True, False))
@pytest.mark.parametrize("operation", ("build", "install"))
def test_kernel_builder_preserves_target_and_cuda_settings(
    monkeypatch,
    tmp_path,
    use_uv,
    operation,
):
    kernel = _load("spark_kernel_commands", ROOT / "comfyui/kernel_builder.py")
    manager = sys.modules[kernel.install_command.__module__]
    python = str(tmp_path / "target env" / "python")
    prefix = ["uv"] if use_uv else [python, "-m", "pip"]
    monkeypatch.setattr(manager, "_select", lambda _python: (prefix, use_uv))
    monkeypatch.setattr(manager, "_check_pip_destination", lambda _: None)
    source = tmp_path / "source"
    monkeypatch.setattr(kernel, "prepare_source", lambda *_args, **_kwargs: source)
    calls = []
    monkeypatch.setattr(
        kernel,
        "_run",
        lambda command, **kwargs: calls.append((command, kwargs)),
    )
    kwargs = {
        "python": python,
        "kitchen_implementation": "0.2.45",
        "architecture": "sm89",
    }
    if operation == "build":
        output = tmp_path / "wheels"
        output.mkdir()
        wheel = (
            output
            / "spark_h3_kitchen-0.2.45+spark.h3.sm89.cu130.4-cp312-abi3-linux_x86_64.whl"
        )
        wheel.touch()
        assert kernel.build_wheel(ROOT, output, **kwargs) == [wheel]
        expected = (
            [
                *prefix,
                "build",
                "--wheel",
                "--python",
                python,
                "--out-dir",
                str(output),
                ".",
            ]
            if use_uv
            else [*prefix, "wheel", "--no-deps", "--wheel-dir", str(output), "."]
        )
        assert calls[0][1]["cwd"] == source
    else:
        kernel.install_from_source(ROOT, **kwargs)
        expected = (
            [*prefix, "pip", "install", "--python", python]
            if use_uv
            else [*prefix, "install"]
        )
        expected += ["--force-reinstall", "--no-deps", str(source)]
    assert len(calls) == 1
    assert calls[0][0] == expected
    assert calls[0][1]["env"]["COMFY_CUDA_ARCHS"] == "89"


@pytest.mark.parametrize("distribution", ("standalone", "registry"))
def test_packaged_installer_uses_uv_without_pip(tmp_path, distribution):
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is required for the no-pip integration test")
    builder = _load("spark_package_uv", ROOT / "tools/build_comfyui_package.py")
    if distribution == "registry":
        package = builder.assemble_registry(
            tmp_path / "build",
            version="0.1.0",
        )
        archive = builder.make_registry_zip(package, tmp_path, version="0.1.0")
    else:
        package = builder.assemble(
            tmp_path / "build",
            version="0.1.0",
            publisher_id="test",
            platform_tag="linux-x86_64",
        )
        archive = builder.make_zip(
            package,
            tmp_path,
            version="0.1.0",
            platform_tag="linux-x86_64",
        )
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(unpacked)
    package = (
        unpacked if distribution == "registry" else unpacked / builder.PACKAGE_NAME
    )

    # Use a small local wheel; this checks installation without CUDA or a network.
    wheel = tmp_path / "spark_installer_fixture-1.0-py3-none-any.whl"
    info = "spark_installer_fixture-1.0.dist-info"
    files = {
        "spark_installer_fixture.py": "VALUE = 42\n",
        f"{info}/METADATA": "Metadata-Version: 2.1\nName: spark-installer-fixture\nVersion: 1.0\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    files[f"{info}/RECORD"] = "".join(
        f"{name},,\n" for name in (*files, f"{info}/RECORD")
    )
    with zipfile.ZipFile(wheel, "w") as bundle:
        for name, content in files.items():
            bundle.writestr(name, content)
    (package / "requirements.txt").write_text(wheel.as_uri() + "\n", encoding="utf-8")
    backend_asset = wheel
    if distribution == "registry":
        backend_asset = tmp_path / "release.zip"
        with zipfile.ZipFile(backend_asset, "w") as bundle:
            bundle.write(wheel, f"ComfyUI-Spark-H3/wheelhouse/{wheel.name}")

    env = dict(
        os.environ,
        UV_OFFLINE="1",
        UV_NO_INDEX="1",
        UV_CACHE_DIR=str(tmp_path / "uv-cache"),
        UV_PYTHON_DOWNLOADS="never",
    )
    target = tmp_path / "ComfyUI env"
    other = tmp_path / "other project" / ".venv"
    for venv in (target, other):
        subprocess.run(
            [uv, "venv", "--python", sys.executable, str(venv)],
            check=True,
            capture_output=True,
            env=env,
        )
    relative_python = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    python = target / relative_python
    env["VIRTUAL_ENV"] = str(other)
    probe = """
import importlib.util
from pathlib import Path
import sys
assert importlib.util.find_spec('pip') is None
assert importlib.util.find_spec('spark_installer_fixture') is None
sys.path.insert(0, sys.argv[1])
import install as installer
installer._install_requirements(Path(sys.argv[1]))
installer._wheel_matches = lambda name, *_args: name == Path(sys.argv[3]).name
installer._install_release_asset(Path(sys.argv[2]).as_uri(), '0.2.45', 'sm120', 'cu130')
import spark_installer_fixture
assert spark_installer_fixture.VALUE == 42
assert Path(spark_installer_fixture.__file__).is_relative_to(sys.prefix)
assert importlib.util.find_spec('pip') is None
"""
    subprocess.run(
        [str(python), "-I", "-c", probe, str(package), str(backend_asset), str(wheel)],
        cwd=other.parent,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            str(other / relative_python),
            "-I",
            "-c",
            "import importlib.util; assert importlib.util.find_spec('spark_installer_fixture') is None; assert importlib.util.find_spec('pip') is None",
        ],
        check=True,
        capture_output=True,
    )
