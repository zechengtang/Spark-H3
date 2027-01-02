<div align="center">

<h1><img src="assets/spark-h3-wordmark.png" alt="Spark-H3" width="270"></h1>
<h3>Adaptive Block Sparse Attention for MiniMax-H3</h3>

<p><strong>Reblock similar tokens · Reweight tail tokens</strong></p>

<p>
  <a href="https://zechengtang.github.io/Spark-H3/"><img src="https://img.shields.io/badge/Blog-Spark--H3-f97316?style=flat-square" alt="Spark-H3 technical blog"></a>
  <a href="https://arxiv.org/abs/2611.24256"><img src="https://img.shields.io/badge/arXiv-2611.24256-b31b1b?style=flat-square" alt="arXiv:2611.24256"></a>
  <a href="https://huggingface.co/Aazeus/Spark-H3"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Spark--H3-ffc107?style=flat-square" alt="Spark-H3 on Hugging Face"></a>
  <a href="comfyui/README.md"><img src="https://img.shields.io/badge/ComfyUI-Spark_Node-f97316?style=flat-square" alt="Spark-H3 ComfyUI node"></a>
  <a href="#special-thanks"><img src="https://img.shields.io/badge/Special_Thanks-Community_Contributors-e11d48?style=flat-square" alt="Special thanks to community contributors"></a>
  <a href="h3_sparse_attention/README.md"><img src="https://img.shields.io/badge/Docs-Usage_%26_Configuration-2563eb?style=flat-square" alt="Usage and configuration guide"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-15803d?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://github.com/zechengtang/Spark-H3/releases"><img src="https://img.shields.io/github/downloads/zechengtang/Spark-H3/total?style=flat-square&amp;label=Downloads" alt="Total GitHub release downloads"></a>
</p>

<p>
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p>
  <a href="#demo">🎬 Demo</a> &nbsp;·&nbsp;
  <a href="#quick-start">🚀 Quick Start</a> &nbsp;·&nbsp;
  <a href="#comfyui-installation">🧩 ComfyUI</a> &nbsp;·&nbsp;
  <a href="https://zechengtang.github.io/Spark-H3/">📖 Technical Blog</a> &nbsp;·&nbsp;
  <a href="#project-status">🧭 Project Status</a>
</p>

</div>

> [!IMPORTANT]
> **🎉 Happy New Year! Spark-H3 v0.2.2 Released!** (January 1, 2027)
>
> Introducing **Independent + Max**, a new layout offering a better speed–fidelity trade-off for longer, higher-resolution videos. We recommend trying `reblock_layout=independent-max` at **0.98 MP and 2 MP**.
>
> **[Download v0.2.2](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.2)** · [View Ablation Results](docs/releases/comfyui-v0.2.2/Spark-H3_quality_time_legend_EN.png "Diffusers · H20 · BF16 · 20 steps")

> [!NOTE]
> **Spark-Attn is now officially integrated into ComfyUI!**
>
> Many thanks to the ComfyUI team for adding native Spark-Attn support in [ComfyUI 0.48.0](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.48.0)! 🎉 Special thanks to [Kijai](https://github.com/Comfy-Org/ComfyUI/pull/17988) for integrating Spark-Attn and optimizing it for speed and memory efficiency.
>
> To use it, set `method` to `spark-attn` in the official **Model Sparse Attention** node.

> [!TIP]
> **🔥 Recommended MAGI-2 Community Projects**
>
> A big shout-out to these two fantastic MAGI-2 community projects! Both integrate a wide range of efficient inference techniques, including **Spark-Attn**.
>
> - **ComfyUI** · [Alisson · MAGI-2 for ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI)
> - **Tela** · [AIwood · Tela MAGI-2 Studio](https://github.com/slmonker/AIwood-tela-magi2-studio)

---

<a id="demo"></a>

## 🎬 Demo

Native MiniMax-H3 · VDN Selected Prompt 06 · 1344×768 · 14.4 seconds.
The three panels compare Dense, Spark-H3 Fidelity (2.19×), and Spark-H3 Speed (3.12×).
The animated preview and linked clip cover the final 5.4 seconds, starting at 9 seconds.

[![Animated Native MiniMax-H3 attic comparison: Dense, Spark-H3 Fidelity, and Spark-H3 Speed](assets/h3-native-attic-comparison-9s-to-end.webp)](assets/h3-native-attic-comparison-9s-to-end.mp4)

<p align="center"><a href="https://huggingface.co/Aazeus/Spark-H3/resolve/main/comfyui/demos/H3_native_vdn_selected_0006_dense_fidelity_speed_native_resolution.mp4">Watch the full 14.4-second comparison</a></p>

- [Veda / Sol / Spark: subjective visual quality and speed comparison (Bilibili)](https://www.bilibili.com/video/BV1zynA6aEZG/)
- [Spark-H3 + VPack on Ref2VA (Bilibili)](https://www.bilibili.com/video/BV1i6J163EGG/)

## ✨ Spark-Attn

Spark-Attn is a block sparse attention method for MiniMax-H3 video generation.
It combines two operations:

- **🧩 Reblocking** groups similar tokens into blocks so sparse attention can
  select more relevant interactions.
- **⚖️ Reweighting** assigns different weights to tokens within each tail block
  when building key/value summaries, with a correction for attention mass.

Spark-H3 provides the Spark attention kernels and MiniMax-H3 inference integration.

<a id="quick-start"></a>

## 🚀 Quick Start

Set up your H3 pipeline using the [upstream MiniMax-H3 instructions](https://github.com/MiniMax-AI/MiniMax-H3),
then install Spark in the same environment with a compatible PyTorch/CUDA stack:

```bash
python -m pip install -e '.[cuda]'
```

With `pipe` already loaded, run 20 denoising steps. At the default 20% warmup
ratio, Spark uses dense attention for the first 4 steps.

```python
from h3_sparse_attention import install_h3_spark_attn

num_denoise_steps = 20

with install_h3_spark_attn(
    pipe.transformer,
    num_denoise_steps=num_denoise_steps,
    warmup_ratio=0.2,
    topk_ratio=0.2,
):
    # MiniMaxH3Scheduler includes the terminal sigma=0.
    result = pipe(**inputs, num_inference_steps=num_denoise_steps + 1)
```

<a id="comfyui-installation"></a>

## 🧩 ComfyUI Installation

The standalone nodes require native MiniMax-H3 support in ComfyUI **0.38.x–0.40.x** or **0.42.x–0.50.x**. Install ComfyUI and the model weights first. Prebuilt wheels require CPython 3.12+, PyTorch with CUDA 13.0+, and an NVIDIA GPU with BF16 support.

Choose the [Spark-H3 v0.2.2](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.2) package for your GPU and operating system.

| NVIDIA GPU | Windows x86_64 | Linux x86_64 |
|---|---|---|
| RTX 30 series (SM86) | [Download ZIP](https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.2/ComfyUI-Spark-H3-0.2.2-windows-x86_64-sm86-cu130.zip) | Build locally |
| RTX 40 series (SM89) | [Download ZIP](https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.2/ComfyUI-Spark-H3-0.2.2-windows-x86_64-sm89-cu130.zip) | Build locally |
| RTX 50 series, RTX PRO 5000/6000 Blackwell (SM120) | [Download ZIP](https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.2/ComfyUI-Spark-H3-0.2.2-windows-x86_64-sm120-cu130.zip) | [Download ZIP](https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.2/ComfyUI-Spark-H3-0.2.2-linux-x86_64-sm120-cu130.zip) |

The isolated `spark-h3-kitchen 0.2.45` backend runs alongside the official `comfy-kitchen`. If your install command pins an older version with `--kitchen-implementation`, remove the flag and its value before upgrading.

**Install or upgrade with a prebuilt package**

1. Stop ComfyUI. If upgrading, move the old node directory outside `custom_nodes` as a backup.
2. Extract the matching ZIP into `ComfyUI/custom_nodes/`.
3. Run the new `ComfyUI/custom_nodes/ComfyUI-Spark-H3/install.py` with the Python interpreter that starts ComfyUI, then restart ComfyUI.

**Build locally**

Extract the contents of the [Registry ZIP](https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.2/ComfyUI-Spark-H3-0.2.2-registry.zip) into `ComfyUI/custom_nodes/ComfyUI-Spark-H3/`. From that directory, run `install.py --source` with ComfyUI's Python. Restart ComfyUI after the build succeeds.

[Installation guide and build requirements](comfyui/standalone/README.md#installation) · [Example workflows](comfyui/README.md#models-and-workflows)

To further speed up Ref2VA workflows, use **[VPack v0.1.0](https://github.com/zechengtang/VPack)**, a separate plugin that compresses encoded reference videos. We recommend the default `2/5` setting.

## Step-count convention

The Spark installer expects 20 denoising steps by default. Pass
`num_inference_steps=21` to the pipeline because
[`MiniMaxH3Scheduler`](https://huggingface.co/docs/diffusers/main/api/schedulers/minimax_h3)
counts the final `σ=0` endpoint. If you use the pipeline default of 50,
set `num_denoise_steps=49` in the installer.

<!-- ### Benchmark comparability

Match the **actual** `torch.compile` state across all Diffusers runs before
comparing quality or speed. In a controlled 25-prompt H3 check, switching
denoising compilation changed Spark PSNR by **3.15 dB**, despite otherwise
matched settings. This is a protocol difference, not evidence of a Spark
kernel regression. Do not mix compiled and uncompiled benchmark results.
The sibling MiniMax-H3-Benchmark's standard Diffusers denoising runner and
radial/attention harnesses require compilation and verify that all transformer
blocks were wrapped. Do not mix their results
with historical uncompiled experiments.

`inputs` contains your pipeline's generation arguments. The context manager
restores the original attention processors on exit.

→ See the [usage and configuration guide](h3_sparse_attention/README.md) for
requirements, defaults, and options. -->

<a id="todo"></a>
<a id="project-status"></a>

## 🧭 Project Status & Roadmap

The Diffusers and ComfyUI integrations are separate implementation tracks.
Their status is listed independently below so that backend work is not confused
with ComfyUI packaging or compatibility work.

### Diffusers

| Status | Item | Resources |
|---|---|---|
| ✅ Available | Spark attention for MiniMax-H3 with fused kernels for SM80, SM86, SM89, SM90 (compiled on NVIDIA H20), and SM120 | [Usage and kernel documentation](h3_sparse_attention/README.md) · [Performance matrix](docs/kernel_performance_matrix.md) |
| ✅ Available | Further optimizations for Ref2VA | [VPack for ComfyUI](https://github.com/zechengtang/VPack/blob/main/README.md) · [`sparse_scope` guide](docs/sparse_scope.en.md) |
| 🗓️ Planned | Fused Spark kernels for SM100 | Pending GPU resources |
| ✅ Released | Spark-H3 technical report (November 18, 2026) | [arXiv:2611.24256](https://arxiv.org/abs/2611.24256) |

### ComfyUI

| Version | Date | Status | Main improvements / expected updates | Release / tracking |
|---|---|---|---|---|
| v0.1.1 | 2026-10-09 | ✅ Released | First stable Linux packages for SM89 and SM120; fixed the v0.1.0 CUDA Graph allocation-lifetime issue; bundled five representative workflows | [Release notes](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.1.1) |
| v0.1.2 | 2026-10-11 | ✅ Released | Added validated Windows SM89 and SM120 packages; corrected packaged workflows and optimized the LBH two-pass example | [Release notes](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.1.2) |
| v0.1.3 | 2026-10-13 | ✅ Released | Added validated SM86 packages; integrated with KJNodes low-VRAM patches; added `fidelity`, `speed`, `custom`, and `dense` presets plus selectable dense backends | [Release notes](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.1.3) |
| v0.1.4 | 2026-10-15 | ✅ Released | Added ComfyUI 0.40.x support, Ref2VA-aware `sparse_scope`, configurable `producer_chunk`, and in-node Ref2VA guidance | [Release notes](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.1.4) |
| v0.1.5 | 2026-10-19 | ✅ Released | Added ComfyUI 0.42.x support through comfy-kitchen 0.2.39; released Linux and Windows SM86/SM89/SM120 packages, each also bundling wheels for ComfyUI 0.38.x–0.40.x | [Release notes](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.1.5) |
| v0.2.0 | 2026-11-06 | ✅ Released | Decouples Spark-H3 from ComfyUI's official `comfy-kitchen` dependency by using an isolated backend; supports ComfyUI 0.38.x–0.40.x and 0.42.x–0.47.x; recommends the default 0.2.37 backend for better tested speed and stability | [Release notes](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.0) |
| v0.2.1 | 2026-12-12 | ✅ Released | Added ComfyUI 0.48.x and HyperFlow H3 Flash support, made `joint-video` the default sparse scope, and fixed installation on ComfyUI Windows Portable. Reuses the v0.2.0 CUDA wheels. | [Release notes](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.1) |
| v0.2.2 | 2027-01-01 | ✅ Released | Upgraded to `spark-h3-kitchen 0.2.45` and optimized the exact kernel. Added the `independent-max` layout and a new Ref2VA scope, `sep-video`. | [Release notes](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.2) |

## 🤝 Acknowledgments
 
Thanks to [MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3) and
[Sol-Attn / Sol-Engine](https://github.com/NVlabs/Sana/tree/sol-engine) for the
model and attention infrastructure. See the [third-party notices](sol_attn/THIRD_PARTY_NOTICES.md)
for kernel attributions and included licenses.

<a id="special-thanks"></a>

## ❤️ Special Thanks

- Thanks to **Smthem** ([GitHub](https://github.com/smthemex) · [Bilibili](https://space.bilibili.com/439655233)) for support and help during the development of Spark-H3's ComfyUI plugin.
- Thanks to **AI绘画KK** ([GitHub](https://github.com/kkget) · [Bilibili](https://space.bilibili.com/313528845)) for valuable guidance and support in exploring and applying MiniMax-H3 workflows, and for helping communicate the community's need for Windows installation packages.
- Thanks to **AIwood爱屋研究室** ([GitHub](https://github.com/slmonker) · [Bilibili](https://space.bilibili.com/503934057)) for identifying a bug when Spark-H3 was used in a two-pass sampling workflow and suggesting a switch to Kitchen as the dense backend, which further improved the plugin's speedup ratio.

## ⭐ Star History

<p align="center">
  <a href="https://www.star-history.com/?repos=zechengtang%2FSpark-H3&amp;type=date&amp;legend=top-left">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=zechengtang/Spark-H3&amp;type=date&amp;theme=dark&amp;legend=top-left">
      <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=zechengtang/Spark-H3&amp;type=date&amp;legend=top-left">
      <img alt="Spark-H3 GitHub star history chart" src="https://api.star-history.com/chart?repos=zechengtang/Spark-H3&amp;type=date&amp;legend=top-left" width="720">
    </picture>
  </a>
</p>

## 📄 License

Spark-Attn’s original code and documentation are licensed under the
[Apache License 2.0](LICENSE). Third-party components retain their original
licenses and notices; see [third-party notices](sol_attn/THIRD_PARTY_NOTICES.md).
MiniMax-H3 model weights remain subject to their upstream license.
