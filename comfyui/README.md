# Spark-H3 ComfyUI Nodes

<p align="center">
  <a href="README.md"><strong>English</strong></a> |
  <a href="README.zh-CN.md">简体中文</a>
</p>

Spark-H3 provides **MiniMax H3 Spark Attention (SM86)**, **MiniMax H3 Spark
Attention (SM89)**, and **MiniMax H3 Spark Attention (SM120)** nodes for
ComfyUI's native MiniMax-H3 implementation.
Place the matching node between the model loader and `BasicGuider`, and apply
only one attention patch to a model. The current release targets Linux or Windows x86_64, NVIDIA
SM86 (GeForce RTX 30 series), SM89 (GeForce RTX 40 series), or SM120 (GeForce RTX 50 series and RTX PRO
5000/6000 Blackwell), and CUDA BF16 execution.

## Installation

[Spark-H3 v0.2.1](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.1)
supports ComfyUI 0.38.x–0.40.x and 0.42.x–0.48.x. Download the ZIP for your
operating system and GPU, then follow the [installation guide](standalone/README.md#installation)
or the [Chinese instructions](INSTALL.zh-CN.md). Run the installer with the
Python interpreter that starts ComfyUI.

## Models and Workflows

Download the native model files from the
[Comfy-Org MiniMax-H3 repository](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main).
Place the diffusion model under `models/diffusion_models`, the text encoder
under `models/text_encoders`, and the video and audio VAEs under `models/vae`.
You can also reuse an existing model directory through `extra_model_paths.yaml`.
The examples use the official `minimax_h3_video_vae_fp16.safetensors` by default.
The VAE choice does not change the Spark attention algorithm.

Start with the native workflow in the ZIP's `workflows/` directory. Drag the JSON
onto the canvas and check the model filenames. The repository examples linked
below use the SM120 node. For SM86 or SM89, use the matching packaged example
or replace the Spark node with the one for your GPU.

| Example workflow | Duration | Configuration |
| --- | --- | --- |
| [Native MiniMax-H3](../workflows/spark_h3_vdn8_14p4s_t2va.json) | 14.4 s | 20 steps, no LoRA or extra nodes |
| [LightX2V 8-step LoRA](../workflows/spark_h3_lightx2v_768p_8step_lora_14p4s_t2va.json) | 14.4 s | [Download the LoRA](https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/main) and use `res_multistep` |
| [Larryvrh 8-step LoRA](../workflows/spark_h3_larryvrh_8step_lora_14p4s_t2va.json) | 14.4 s | [Download the LoRA](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora), [convert it](#larryvrh) and use `euler` |
| [DMAD 4-step LoRA](../workflows/spark_h3_dmad_4step_lora_5p2s_t2va.json) | 5.2 s | [Convert the LoRA](#dmad) and use the bundled re-noise sampler |
| [Official LBH two-pass + LightX2V 4-step](../workflows/spark_h3_lbh_official_lightx2v_4step_5p2s_i2va.json) | 5.2 s | Requires the [LBH node and latent upscaler](#lbh) |
| [Alibaba-PAI PDD Acc FL2VA 8-step](../workflows/spark_h3_alibaba_pai_acc_fl2va_8step_lora_5p2s_t2va.json) | 5.2 s | Repository only. Use the [PDD Apply node and its sigmas](#alibaba-pai) |

The ZIP includes the first five workflows. Download extra weights and
third-party nodes separately. Put standard LoRAs under `models/loras`.
The first three examples use the same three-shot VDN prompt, seed and
1344×768 resolution (345 frames at 24 FPS).

## Spark settings

All six examples use `topk_mode=topk_ratio` and `reblock_layout=q_reuse_k`.
The default `topk_ratio=0.2` selects 20% of candidate video blocks. LBH uses
10% on its high-resolution pass. Set `steps` to the sampler's actual number
of model evaluations. With the default `strict=true`, unsupported inputs
raise an error. See the [Spark node parameter reference](../docs/comfyui_spark_node_parameters.md)
(in Chinese) for the full interface.

The first Spark option is ordered as `fidelity`, `speed`, `custom`, `dense`.
`fidelity` (default) uses 20% of model evaluations as dense warmup steps, `speed` uses none,
`custom` uses manually configured warmup values, and `dense` returns the
unmodified model. The former enable switch is gone, but `warmup_mode`,
`warmup_ratio`, and `warmup_steps` remain available; manual changes after
selecting a preset automatically change the profile to `custom` when an active
warmup value no longer matches. Changing an inactive value does not. Switching
to `dense` preserves those values so switching back does not discard an
advanced configuration. Selecting `fidelity` again reapplies its 20% warmup to
unlinked controls. In `fidelity`, a non-serialized reminder button offers one-click
switching to `speed`, as recommended for the high-resolution second pass of a
two-pass workflow.

Since v0.2.1, new nodes and API calls that omit `sparse_scope` default to
`joint-video`. Explicit `target-video` settings are preserved. To enable
joint sparsity in an older Ref2VA workflow, select `joint-video` and save
the workflow. See the [sparse attention diagrams](../docs/sparse_scope.en.md)
for both settings.

For Ref2VA, `joint-video` places both
multi-timestep reference-video visual rows and the generated target video in
one shared sparse domain with joint Reblock, Top-K, and Reweight. Static
reference images, text, reference audio, and target audio remain exact. With no
reference-video visual rows, `joint-video` automatically uses the identical
target-only path. Prefer `topk_ratio` with `joint-video`, because a fixed
`topk_blocks` budget represents a smaller fraction of the enlarged candidate set.

`producer_chunk` optionally controls how many tokens the Spark Q/K/V producer
handles per chunk. It defaults to `16384` and must be a positive multiple of
64. Smaller values may reduce temporary producer memory at the cost of more
chunk calls. Keep the default unless profiling shows a benefit. This is a
Python-side runtime setting and does not require rebuilding the wheel.

`dense_backend` controls dense warmup steps, permanently dense layers, short-sequence
execution, and non-strict fallback calls. Keep the default `inherit` to follow
the model's or ComfyUI's configured attention backend, or select `kitchen`, `sage`, or `sdpa`
to force an available backend for those calls only. This is a
Python-level dispatch choice and does not require rebuilding the architecture-
specific Spark wheel. `sage` requires SageAttention to be installed, while
`kitchen` uses the isolated `spark-h3-kitchen` INT8 attention implementation
and does not replace ComfyUI's official `comfy-kitchen` package.
`inherit` injects no override: an attention backend already selected by the
model, an upstream node, or ComfyUI—including an official comfy-kitchen
Kitchen Attention override—continues unchanged, but Spark-H3 does not select it.
While the unlinked setting remains `inherit`, the node shows a non-serialized
button announcing that Kitchen INT8 is available for dense stages. Clicking it
switches `dense_backend` to `kitchen`; the default remains `inherit`.

### KJNodes low-VRAM patches

Spark composes with ComfyUI-KJNodes' `MiniMax H3 Low VRAM Attention` and
`MiniMax H3 Chunk FeedForward`. Use this supported MODEL-chain order:

```text
model loader -> MiniMax H3 Low VRAM Attention -> MiniMax H3 Chunk FeedForward
             -> MiniMax H3 Spark Attention -> BasicGuider
```

Low VRAM Attention must precede Spark. Spark detects its `sol_take_forward`
compose hook while installing the model patch and selects a separate head-chunk
path. Without that node, Spark installs the original block patch and adds no
per-layer compatibility branch. Chunk FeedForward only chunks the MLP and is
orthogonal to the attention patch. Both integrations reuse the existing Spark
CUDA entry point, so the SM86, SM89, and SM120 wheels do not need rebuilding.
Additional chunks normally reduce peak VRAM at the cost of more kernel launches.

## Optional workflows

For the conversion commands below, run Python from the Spark-H3 repository
root with PyTorch and `safetensors` installed. Replace the example paths
with your local filenames.

### Larryvrh

Run the [Larryvrh converter](../tools/convert_larryvrh_lora_comfyui.py)
once for the v4 weights. When running from the extracted ZIP, use `convert_larryvrh_lora_comfyui.py`
in place of `tools/convert_larryvrh_lora_comfyui.py`.

```bash
python tools/convert_larryvrh_lora_comfyui.py \
  --input /path/to/minimax_h3_turbo_v4_step600_ema.safetensors \
  --output /path/to/ComfyUI/models/loras/minimax_h3_turbo_v4_step600_ema_comfyui_curve_bf16.safetensors
```

The converter preserves 208 backbone LoRAs and projects 51 AdaLN updates
from the 2688-dimensional time embedding to the pruned model's eight-dimensional
basis. The measured error before the AdaLN output matrix for v4 was about
0.10% on average and 0.22% at worst. Load the converted file with
`LoraLoaderModelOnly` and the standard Euler sampler. This avoids per-step
LoRA matrix multiplications and the Larryvrh custom node.

### DMAD

The ZIP includes the DMAD sampler. Use the
[repository converter](../scripts/convert_dmad_lora_to_comfyui.py)
for the rank-128 Diffusers LoRA.

```bash
python scripts/convert_dmad_lora_to_comfyui.py \
  /path/to/dmad_minimax_h3_4step_lora_critic.safetensors \
  /path/to/ComfyUI/models/loras/dmad_minimax_h3_4step_lora_critic_comfyui_bf16.safetensors
```

The converter fuses Q/K/V adapters and reorders the SwiGLU halves for
ComfyUI. Load the output with `LoraLoaderModelOnly` and apply `MiniMaxH3SigmaShift`
before Spark with video shift 12 and audio shift 2. Keep `MiniMaxH3DMADSampler`
for the re-noising rule used during DMAD training.

### LBH

Install `LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler` and place
`minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors` under
`ComfyUI/models/latent_upscale_models/`.

At 0.2 MP the first pass uses four evaluations from an eight-step `simple`
schedule. Split the audio and video latents from `denoised_output` and upscale
only the video. At 0.98 MP the second pass adds noise again and performs three
evaluations with video sigmas `0.9035, 0.6316, 0.3158, 0.0`. Apply Spark only
to this pass, with `mode=speed` and `topk_ratio=0.1`.

### Alibaba-PAI

Install `BSAI-ComfyUI-MiniMax-H3-PDD-Acc` and put the original checkpoints
in `models/pdd_acc`. Pair each FL2VA or Ref2VA weight with its matching
base model. Each file includes a rank-64 trunk LoRA and 32 PDD output heads.
Use `MiniMaxH3PDDAccApply` to load both and connect its `sigmas` output
directly to `SamplerCustomAdvanced`. Use `euler`, CFG 1.0, video shift 12
and audio shift 3. See the [integration note](../docs/alibaba_pai_minimax_h3_acc.md)
for the source revision, checksums and Diffusers instructions.

For Diffusers, call [`apply_pdd_lora`](../scripts/minimax_h3_pdd.py) on
`pipeline.transformer` for FL2VA or `pipeline.transformer_ref` for Ref2VA.
Use the returned `nfe` to set `num_inference_steps=nfe + 1`.

## Implementation Notes

Spark uses ComfyUI’s native MiniMax-H3 block replacement and supports
T2VA, FL2VA and Ref2VA. v0.2.1 also recognizes HyperFlow-H3 and HyperFlow-H3-Flash
models that retain the native H3 blocks.

Sol-Engine's approximate Sol branch downsamples only
K/V and retains per-query Q, while ComfyUI's native Sol downsamples both Q and
K/V by block. Spark defaults to the per-query mode, but the two implementations
still differ in routing, INT8 numerical paths, model weights, and inference
steps, so their outputs and acceleration ratios are not yet directly aligned.
