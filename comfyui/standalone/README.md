# ComfyUI Spark-H3

This package installs independent Spark-H3 nodes for ComfyUI's native
MiniMax-H3 model. Choose the archive for your GPU and operating system.
It includes the node, installation tools and example workflows. Install
ComfyUI and model weights separately.

For published benchmarks see the
[v0.2.1 release documentation](https://github.com/zechengtang/Spark-H3/blob/comfyui-v0.2.1/comfyui/standalone/README.md).

## Supported configuration

- ComfyUI 0.38.x-0.40.x or 0.42.x-0.48.x with native MiniMax-H3 support
- NVIDIA SM86 (GeForce RTX 30 series), SM89 (GeForce RTX 40 series), or SM120 GPU (GeForce RTX 50 series and
  RTX PRO 5000/6000 Blackwell)
- PyTorch CUDA 13.0 and CUDA BF16 execution
- Linux x86_64 or Windows x86_64. Check the archive for the available builds.

The isolated `spark-h3-kitchen` package runs alongside ComfyUI's official
`comfy-kitchen` dependency.
Install or update dependencies with that ComfyUI release's `requirements.txt`.

Model weights are not bundled. Use ComfyUI's native MiniMax-H3 model files.

## Installation

This guide covers builds from the current source tree. They require `.2`
backend wheels. The [v0.2.1 archives](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.1)
contain older wheels. Use their bundled installer and
[versioned instructions](https://github.com/zechengtang/Spark-H3/blob/comfyui-v0.2.1/comfyui/standalone/README.md)
if you use that release. For a source build, supply a matching new wheel
or use the source build instructions below.

Chinese instructions: [ComfyUI 中文安装指南](../INSTALL.zh-CN.md).

The Comfy Registry package contains the node and workflows, without bundled
backend wheels. When installed through ComfyUI Manager, its `install.py` runs
in the ComfyUI Python environment and selects the isolated spark-h3-kitchen
wheel from the selected GitHub Release archive using the requested independent
implementation, operating system, GPU architecture, and CUDA version.
This requires access to GitHub Releases during installation. A matching local wheel can be
supplied with `install.py --offline --wheel` for offline installation.

The archive names identify the operating system, GPU architecture and CUDA version.

| GPU | CUDA toolkit | Release archive |
| --- | --- | --- |
| SM86 (GeForce RTX 30 series) | 13.0 | `ComfyUI-Spark-H3-<version>-linux-x86_64-sm86-cu130.zip` |
| SM120 (GeForce RTX 50 series; RTX PRO 5000/6000 Blackwell) | 13.0 | `ComfyUI-Spark-H3-<version>-linux-x86_64-sm120-cu130.zip` |
| SM89 (GeForce RTX 40 series) | 13.0 | `ComfyUI-Spark-H3-<version>-linux-x86_64-sm89-cu130.zip` |
| SM86 (GeForce RTX 30 series) | 13.0 | `ComfyUI-Spark-H3-<version>-windows-x86_64-sm86-cu130.zip` |
| SM120 (GeForce RTX 50 series; RTX PRO 5000/6000 Blackwell) | 13.0 | `ComfyUI-Spark-H3-<version>-windows-x86_64-sm120-cu130.zip` |
| SM89 (GeForce RTX 40 series) | 13.0 | `ComfyUI-Spark-H3-<version>-windows-x86_64-sm89-cu130.zip` |

The installer prefers 0.2.45 when the host has `comfy-kitchen>=0.2.45`.
On older hosts or when the version is unknown, it defaults to 0.2.37.
An automatic reinstall keeps a compatible 0.2.45 backend already in use.
Automatic selection can fall back to 0.2.37 when a local or release archive
has only that matching wheel. Check `spark_h3_build.json` and `wheelhouse/`
for the specific wheels in your ZIP. The installer checks the `.2` build suffix,
the Python `query_anchors` and `reference_blocks` parameters and native
`SPARK_SEP_VIDEO_ABI` support. It rejects older `.1` wheels.

Stop ComfyUI and back up the old node directory outside `custom_nodes` before
upgrading. Extract into a clean directory when possible. If you already extracted
over an older release, the installer leaves recognized obsolete Spark wheels in
place and selects bundled wheels only from the current manifest. New ZIPs include
SHA-256 checksums. Extract a clean ZIP if any listed wheel is missing or damaged
or an unknown wheel is present.

The installer keeps an official `comfy-kitchen` untouched. With an older
replacement such as `0.2.36+spark.h3.sm120.cu130.1`, it first verifies the
isolated backend, restores the exact public release (here 0.2.36) from your
configured index, checks its import, then probes the backend again. If you
also upgrade ComfyUI, install that release's requirements first.

For offline upgrades, provision `packaging>=24` beforehand and use `--offline`
with a matching bundled wheel or a local `--wheel`. Only users with a legacy
replacement need an additional trusted official wheel matching its public
version. Store that file outside the node's wheelhouse. For example, on Linux

```bash
python install.py --offline \
  --official-kitchen-wheel /path/to/comfy_kitchen-0.2.36-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```

Offline mode disables dependency installation, online lookup and source
fallback. `--skip-dependencies` skips only requirements.txt. Use regular wheel
installations in the same Python environment, without editable installs,
user-site packages or redirected install locations.

If installation or a probe fails, the installer rolls back changes to the
Kitchen packages. Keep the reported backup directory if recovery is interrupted.
The backup excludes unrelated dependencies and manually extracted node files.
Restore the old node directory separately when reverting the node itself. A
forced termination or power loss can prevent automatic recovery.

SM86 wheels use the `+spark.h3.sm86.cu130.2` local version and compile for
CUDA architecture `86`. SM89 wheels use the `+spark.h3.sm89.cu130.2` local version and contain code
compiled for CUDA architecture `89`. SM120 wheels use
`+spark.h3.sm120.cu130.2` and compile for `120f`. The installer rejects a wheel
for a different architecture. On a newer PyTorch CUDA runtime, it tries the
packaged cu130 wheel and checks the native entry point after installation.

The archive and its `spark_h3_build.json` also encode the target platform.
Linux packages accept `linux_x86_64` or compatible manylinux wheel tags;
Windows packages accept only `win_amd64`. A package built for the other OS is
rejected before backend installation. The Windows CUDA 13.0 packages have been
validated independently on SM89 and SM120 hardware.
The Linux SM86 CUDA 13.0 package has been validated on an RTX 3090.

Do not mix the architecture-specific backend versions or CUDA archives.

For a release ZIP, stop ComfyUI, extract
the package under `ComfyUI/custom_nodes`, and use the same Python interpreter
that starts ComfyUI:

```bash
cd /path/to/ComfyUI/custom_nodes
unzip /path/to/ComfyUI-Spark-H3-<version>-linux-x86_64-sm120-cu130.zip  # SM120 example
/path/to/ComfyUI/.venv/bin/python ComfyUI-Spark-H3/install.py
```

For the official Windows portable package, open PowerShell in
`ComfyUI_windows_portable` and run:

```powershell
.\python_embeded\python.exe .\ComfyUI\custom_nodes\ComfyUI-Spark-H3\install.py
```

If an older package reports `ModuleNotFoundError: No module named 'package_manager'`,
use this compatibility command from the same directory:

```powershell
.\python_embeded\python.exe -c "import sys, runpy; d=r'.\ComfyUI\custom_nodes\ComfyUI-Spark-H3'; sys.path.insert(0, d); sys.argv=[d+r'\install.py']; runpy.run_path(sys.argv[0], run_name='__main__')"
```

The portable interpreter's `._pth` isolation omits the script directory. This
command adds it only for the current process; no edits to `python*._pth` are
needed. The current installer handles this path automatically.

The installer prefers `uv` on PATH, then the target Python's `uv` module,
then its existing `pip`. uv operations explicitly target the ComfyUI Python.
uv-managed environments do not need pip. The installer does not install
either tool automatically. ComfyUI Manager runs the same installer.

For a supported environment that needs a local source build:

```bash
/path/to/ComfyUI/.venv/bin/python ComfyUI-Spark-H3/install.py --source
```

The installer checks the existing environment, the package's `wheelhouse`, and
the matching release wheel in that order. It compiles the pinned backend only
when no compatible wheel is available or `--source` is supplied. Source
compilation requires Git, CMake, Ninja, a C++ compiler, and a matching CUDA
`nvcc`.

The installer does not check the PyTorch version number; it requires a CUDA-enabled PyTorch build with `torch.version.cuda >= 13.0`.
It automatically tries the packaged cu130 wheel on newer runtimes without an
extra flag. It checks the wheel's platform, Python tag, GPU architecture and
independent implementation, then probes both Spark CUDA and Kitchen INT8
attention after installation.
A successful install does not establish full workflow or performance
compatibility on the newer runtime.

An explicit selection requires the requested version. To require 0.2.45, run

```bash
/path/to/ComfyUI/.venv/bin/python ComfyUI-Spark-H3/install.py \
  --kitchen-implementation 0.2.45
```

This option names the upstream source baseline used by the isolated
`spark-h3-kitchen` package. It neither requires nor changes the corresponding
official `comfy-kitchen` version in the target environment.

Restart ComfyUI after installation. ComfyUI Manager can also install the node
after registry publication, but Manager is optional and is not bundled by this
package.

All supported ComfyUI lines retain ComfyUI's default `cudaMallocAsync`
allocator; no `--disable-cuda-malloc` launch flag is required. The node keeps
only its allocation-heavy reblock planner out of a private PyTorch CUDA graph
to avoid captured-allocation lifetime failures. Spark's attention CUDA kernel
still runs normally.

If only `fidelity` runs out of GPU memory while the same workflow succeeds in
`dense` and `speed`, try adding `--disable-cuda-malloc` to the ComfyUI launch
command as a temporary workaround. This is a ComfyUI startup flag, not a node
setting.

## Repository independence and offline boundary

Each release ZIP contains the architecture/CUDA wheel combination named in the
table above, with wheels compatible with ComfyUI 0.38.x-0.40.x and 0.42.x-0.48.x. On Linux
or Windows x86_64 with CPython 3.12+ it does not clone or import code from the MiniMax-H3, Spark-H3,
Diffusers, `comfy-aimdo`, or `comfy-kitchen` repositories. It reuses the
PyTorch, Triton, CUDA integration, and native MiniMax-H3 implementation already
provided by ComfyUI.

ComfyUI and model weights are not bundled. Python 3.10/3.11 and other wheel
tags require a matching wheel or the source-build fallback, which
downloads the pinned `comfy-kitchen` source. Optional example
workflows can require separately downloaded LoRAs or third-party nodes; the
core Spark-H3 node does not.

To install a wheel supplied out of band:

```bash
python install.py --wheel /path/to/spark_h3_kitchen-0.2.37+spark.h3.sm120.cu130.2-*.whl
```

## Nodes

- **MiniMax H3 Spark Attention (SM86)**
- **MiniMax H3 Spark Attention (SM89)**
- **MiniMax H3 Spark Attention (SM120)**
- **MiniMax H3 Sol Attention (Official Compatibility)**

Use the Spark node whose architecture matches the installed wheel.
The current source adds `sep-video` and migrates old `target-video`
settings to `joint-video`. Back up saved workflows before opening
them with a new node version. No extra producer library is required.

## Example workflows

The package keeps five examples under `workflows/`:

- Native MiniMax-H3, 20 steps and no LoRA (minimal baseline).
- LightX2V 768p 8-step LoRA (the LoRA is downloaded separately).
- Larryvrh v4 8-step LoRA (requires the separately downloaded LoRA converted
  with `convert_larryvrh_lora_comfyui.py`; no Larryvrh custom node).
- DMAD 4-step LoRA with the bundled re-noise sampler (the upstream LoRA must be
  converted separately).
- LBH's official two-pass LightX2V 4-step workflow (requires the separately
  installed `LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler` node and LBH
  upscaler checkpoint).

All five examples use the official `minimax_h3_video_vae_fp16.safetensors`.
Install any optional LoRAs and third-party nodes separately.

The published Larryvrh weight must be converted once before loading that
workflow. The converter and its small projection asset are included in this
package; it does not require the Larryvrh custom node or the MiniMax-H3 source
repository:

```bash
python convert_larryvrh_lora_comfyui.py \
  --input /path/to/minimax_h3_turbo_v4_step600_ema.safetensors \
  --output /path/to/ComfyUI/models/loras/minimax_h3_turbo_v4_step600_ema_comfyui_curve_bf16.safetensors
```

## Backend wheel maintenance

From this custom-node directory:

```bash
python kernel_builder.py --kitchen-implementation 0.2.37 --output-dir ../spark-wheels
python kernel_builder.py --kitchen-implementation 0.2.45 --output-dir ../spark-wheels
```

The builder pins the selected upstream revision, applies the bundled Spark
patch, marks a default release wheel as either
`0.2.37+spark.h3.sm120.cu130.2` or `0.2.45+spark.h3.sm120.cu130.2`, and
compiles only the selected architecture. One custom-node ZIP can contain both
wheels and the installer chooses the requested implementation family.
