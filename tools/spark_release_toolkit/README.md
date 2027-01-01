# Spark-H3 Linux and Windows release kit

The generator creates one kit for one GPU architecture (`sm86`, `sm89`, or
`sm120`) and one target platform (`linux` or `windows`). Check
`release.json` before building. Native CUDA wheels must be built and validated
on the target operating system with the same Python used by ComfyUI.

## Generate a kit

Run this command from the Spark-H3 repository root.

```bash
python tools/build_spark_release_toolkit.py --architecture sm120 --platform linux --publisher-id YOUR_ID
```

For Windows, use `--platform windows`. The generator can run on either
host, but building and executing a kit requires its target platform. Each kit
contains the custom node source, workflow, build tools, validators, and a
`wheelhouse/` for one matching `spark-h3-kitchen` wheel. To include an existing
wheel, pass `--wheel /path/to/wheel.whl` when generating the kit.

## Linux

Use a ComfyUI Python with CUDA 13.0, torch 2.12.x and compatible Triton 3.7.x.
Install CUDA 13.0 Toolkit, `git`, `g++`, `cuobjdump`, `ffprobe`, and `ffmpeg` (for
full video validation and comparison). Run these commands in the generated kit.

```bash
./build.sh --python /path/to/comfyui/bin/python
./validate.sh --python /path/to/comfyui/bin/python --comfyui-root /path/to/ComfyUI --mode full
/path/to/comfyui/bin/python ./bundle.py
```

## Windows

Use the same Python for every step. It requires CUDA 13.0, torch 2.12.x and
compatible `triton-windows` 3.7.x. Use a VS 2022 x64 developer PowerShell
with CUDA 13.0 Toolkit, `cuobjdump` and Git.

```powershell
./build.ps1 -Python C:\path\to\python.exe
./validate.ps1 -ComfyUIRoot C:\path\to\ComfyUI -Python C:\path\to\python.exe -Mode full
& C:\path\to\python.exe ./bundle.py
```

## Build and validation options

Spark-H3 0.2.2 builds and validates only the isolated `spark-h3-kitchen`
0.2.45 backend with the `.4` build suffix. ComfyUI keeps its official
`comfy-kitchen` installation. To skip compilation, place exactly one matching
Spark wheel in `wheelhouse/`. The implementation flag is optional. For older
build scripts, `--kitchen-implementation all` on Linux and
`-KitchenImplementation all` on Windows both build only 0.2.45.

The wheel audit checks the dual-anchor API and switches between
complementary `exact_mask` values at a
50% budget. It then shifts the K permutation by one block and selects one of
four blocks at a 25% budget. Native `diag_max` must change the mean-route
output and match the explicit reference mask's output exactly. Builds `.3`
and earlier lack native `diag_max`. The validation workflow still defaults
to `q_reuse_k` and `joint-video`. The `full` runner accepts ComfyUI
0.38.x–0.40.x and 0.42.x–0.48.x.
Wheel-only `audit` skips the ComfyUI version check. On Windows, supply
`-ComfyUIRoot` even in `audit` mode.

Full validation requires `requests`, `websocket-client`, `ffprobe` and
`ffmpeg` with `drawtext` and `libx264`. Both platforms default to the
LightX2V v1.0 768p 8-step LoRA with eight sampler steps and VDN selected
prompt 06.
Put the LoRA under ComfyUI `models/loras/` first. Linux `--steps` and
`--lora-name`, and Windows `-Steps` and `-LoraName`, override those defaults.
Full validation also saves `outputs/dense_fidelity_speed_side_by_side.mp4`
and records its path and media properties in `summary.json`.
Dense, Fidelity, and Speed reuse one ComfyUI process and run their own short
same-shape sampler warmup immediately before each measured run. Warmup time is
excluded from the sampler speedups. Each result records the process ID.
The console prints Fidelity and Speed speedups relative to Dense, and
`speedup_report.json` stores the measured sampler times and ratios.

Validation requires `torch.version.cuda == 13.0`, torch 2.12.x, and Triton
3.7.x. A newer NVIDIA driver can report a higher CUDA version in `nvidia-smi`
while PyTorch still uses the cu130 runtime.
Build preflight requires the CUDA Toolkit used by PyTorch, `nvcc` on `PATH`,
and the wheel tag to agree on CUDA 13.0, then pins that Toolkit for compilation.
Use `full` mode to audit wheels and check workflow behavior, or `audit` to
check the wheels alone. Validating existing wheels requires `cuobjdump` for
the cubin audit and can run without `nvcc`.

### Required files under ComfyUI `models/` for full validation

- `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors`
- `loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors`
- `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`
- `vae/minimax_h3_video_vae_fp16.safetensors`
- `vae/minimax_h3_audio_vae_fp32.safetensors`

## Bundle a release

`bundle.py` checks wheel hashes against a passing `wheel-validation.json`.
It looks in `results-full/` first, then `results-audit/`. Pass `--audit-report`
with the report path when using a custom results directory.
Review the video results separately before publishing. The default output is
a local archive and a SHA-256 report under `release/`. For GitHub Release
assets, use `--output` to include the version, full platform, architecture
and CUDA tag from `release.json` in the filename, for example
`release/ComfyUI-Spark-H3-0.2.2-linux-x86_64-sm120-cu130.zip`.
