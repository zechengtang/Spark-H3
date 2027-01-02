<div align="center">

<h1><img src="assets/spark-h3-wordmark.png" alt="Spark-H3" width="270"></h1>
<h3>适用于 MiniMax-H3 的自适应分块稀疏注意力</h3>

<p><strong>相似 token 重组块 · 尾部 token 重加权</strong></p>

<p>
  <a href="https://zechengtang.github.io/Spark-H3/"><img src="https://img.shields.io/badge/Blog-Spark--H3-f97316?style=flat-square" alt="Spark-H3 技术博客"></a>
  <a href="https://arxiv.org/abs/2611.24256"><img src="https://img.shields.io/badge/arXiv-2611.24256-b31b1b?style=flat-square" alt="arXiv:2611.24256"></a>
  <a href="https://huggingface.co/Aazeus/Spark-H3"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Spark--H3-ffc107?style=flat-square" alt="Spark-H3 Hugging Face 页面"></a>
  <a href="comfyui/README.zh-CN.md"><img src="https://img.shields.io/badge/ComfyUI-Spark_Node-f97316?style=flat-square" alt="Spark-H3 ComfyUI 节点"></a>
  <a href="#special-thanks"><img src="https://img.shields.io/badge/Special_Thanks-Community_Contributors-e11d48?style=flat-square" alt="特别感谢社区贡献者"></a>
  <a href="h3_sparse_attention/README.md"><img src="https://img.shields.io/badge/Docs-Usage_%26_Configuration-2563eb?style=flat-square" alt="使用与配置指南"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-15803d?style=flat-square" alt="Apache 2.0 许可证"></a>
  <a href="https://github.com/zechengtang/Spark-H3/releases"><img src="https://img.shields.io/github/downloads/zechengtang/Spark-H3/total?style=flat-square&amp;label=Downloads" alt="GitHub Release 累计下载量"></a>
</p>

<p>
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p>
  <a href="#demo">🎬 演示</a> &nbsp;·&nbsp;
  <a href="#quick-start">🚀 快速开始</a> &nbsp;·&nbsp;
  <a href="#comfyui-installation">🧩 ComfyUI</a> &nbsp;·&nbsp;
  <a href="https://zechengtang.github.io/Spark-H3/">📖 技术博客</a> &nbsp;·&nbsp;
  <a href="#project-status">🧭 项目进展</a>
</p>

</div>

> [!IMPORTANT]
> **🎉 新年快乐！Spark-H3 v0.2.2 正式发布！**（2027 年 1 月 1 日）
>
> 新增 **Independent + Max** 布局，在长视频和高分辨率场景下具有更好的速度与保真度权衡。推荐在 **0.98 MP 和 2 MP** 下尝试 `reblock_layout=independent-max`。
>
> **[下载 v0.2.2](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.2)** · [查看消融实验](docs/releases/comfyui-v0.2.2/Spark-H3_quality_time_legend_ZH.png "Diffusers · H20 · BF16 · 20 步")

> [!NOTE]
> **Spark-Attn 已正式集成至 ComfyUI！**
>
> 非常感谢 ComfyUI 团队在 [ComfyUI 0.48.0](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.48.0) 中正式集成 Spark-Attn！🎉 特别感谢 [Kijai](https://github.com/Comfy-Org/ComfyUI/pull/17988) 为集成 Spark-Attn、提升计算效率和降低显存占用所做的贡献。
>
> 在官方 **Model Sparse Attention** 节点中将 `method` 设为 `spark-attn` 即可使用。

> [!TIP]
> **🔥 MAGI-2 社区项目推荐**
>
> 强烈推荐以下两个 MAGI-2 社区项目！它们集成了包括 **Spark-Attn** 在内的众多高效推理技术。
>
> - **ComfyUI** · [Alisson · MAGI-2 for ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI)
> - **Tela** · [AIwood · Tela MAGI-2 Studio](https://github.com/slmonker/AIwood-tela-magi2-studio)

---

<a id="demo"></a>

## 🎬 演示

原生 MiniMax-H3 · VDN Selected Prompt 06 · 1344×768 · 14.4 秒。
三栏对比 Dense、Spark-H3 Fidelity（2.19×）和 Spark-H3 Speed（3.12×）。
下方动态预览和点击后的视频片段从第 9 秒开始，覆盖最后约 5.4 秒。

[![原生 MiniMax-H3 阁楼场景动态对比：Dense、Spark-H3 Fidelity 和 Spark-H3 Speed](assets/h3-native-attic-comparison-9s-to-end.webp)](assets/h3-native-attic-comparison-9s-to-end.mp4)

<p align="center"><a href="https://huggingface.co/Aazeus/Spark-H3/resolve/main/comfyui/demos/H3_native_vdn_selected_0006_dense_fidelity_speed_native_resolution.mp4">观看完整 14.4 秒对比视频</a></p>

- [Veda / Sol / Spark：主观画质与速度对比（B 站）](https://www.bilibili.com/video/BV1zynA6aEZG/)
- [Spark-H3 与 VPack 联合用于 Ref2VA 的演示（B 站）](https://www.bilibili.com/video/BV1i6J163EGG/)

## ✨ Spark-Attn

Spark-Attn 是面向 MiniMax-H3 视频生成的分块稀疏注意力方法，包含两个操作：

- **🧩 重组块（Reblocking）**：将相似的 token 归入同一块，让稀疏注意力选中更相关的交互。
- **⚖️ 重加权（Reweighting）**：构建 key/value 摘要时，对尾部块中的 token 赋予不同权重，并修正注意力权重总量。

Spark-H3 提供 Spark 注意力算子及其与 MiniMax-H3 推理流程的集成。

<a id="quick-start"></a>

## 🚀 快速开始

先按照 [MiniMax-H3 上游说明](https://github.com/MiniMax-AI/MiniMax-H3) 配置 H3 推理流程，再在同一环境中使用兼容的 PyTorch/CUDA 版本安装 Spark：

```bash
python -m pip install -e '.[cuda]'
```

以下示例使用已加载的 `pipe` 运行 20 步去噪。按 Spark 默认的 20% 预热比例，前 4 步使用稠密注意力。

```python
from h3_sparse_attention import install_h3_spark_attn

num_denoise_steps = 20

with install_h3_spark_attn(
    pipe.transformer,
    num_denoise_steps=num_denoise_steps,
    warmup_ratio=0.2,
    topk_ratio=0.2,
):
    # MiniMaxH3Scheduler 会计入末尾的 sigma=0。
    result = pipe(**inputs, num_inference_steps=num_denoise_steps + 1)
```

<a id="comfyui-installation"></a>

## 🧩 ComfyUI 安装

独立节点适用于原生支持 MiniMax-H3 的 ComfyUI **0.38.x–0.40.x** 和 **0.42.x–0.50.x**。请先安装 ComfyUI 并准备模型权重。预编译包要求 CPython 3.12+、PyTorch（CUDA 13.0+）和支持 BF16 的 NVIDIA 显卡。

按显卡和系统选择 [Spark-H3 v0.2.2](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.2) 安装包。

| NVIDIA 显卡 | Windows x86_64 | Linux x86_64 |
|---|---|---|
| RTX 30 系列（SM86） | [下载 ZIP](https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.2/ComfyUI-Spark-H3-0.2.2-windows-x86_64-sm86-cu130.zip) | 本地编译 |
| RTX 40 系列（SM89） | [下载 ZIP](https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.2/ComfyUI-Spark-H3-0.2.2-windows-x86_64-sm89-cu130.zip) | 本地编译 |
| RTX 50 系列、RTX PRO 5000/6000 Blackwell（SM120） | [下载 ZIP](https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.2/ComfyUI-Spark-H3-0.2.2-windows-x86_64-sm120-cu130.zip) | [下载 ZIP](https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.2/ComfyUI-Spark-H3-0.2.2-linux-x86_64-sm120-cu130.zip) |

独立后端 `spark-h3-kitchen 0.2.45` 与官方 `comfy-kitchen` 并存。升级时，若安装命令通过 `--kitchen-implementation` 指定了旧版本，请移除该参数及其值。

**使用预编译包安装或升级**

1. 关闭 ComfyUI。升级时，先将旧节点目录移到 `custom_nodes` 之外备份。
2. 将对应的 ZIP 解压到 `ComfyUI/custom_nodes/`。
3. 使用启动 ComfyUI 的 Python 运行新版 `ComfyUI/custom_nodes/ComfyUI-Spark-H3/install.py`，然后重启 ComfyUI。

**本地编译**

将 [Registry ZIP](https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.2/ComfyUI-Spark-H3-0.2.2-registry.zip) 的内容解压到 `ComfyUI/custom_nodes/ComfyUI-Spark-H3/`，在该目录中使用 ComfyUI 的 Python 运行 `install.py --source`，编译成功后重启 ComfyUI。

[中文安装指南](comfyui/INSTALL.zh-CN.md) · [源码构建要求](comfyui/INSTALL.zh-CN.md#cuda-130-源码构建) · [示例工作流](comfyui/README.zh-CN.md#模型与工作流)

如需进一步加速 Ref2VA 工作流，可使用独立插件 **[VPack v0.1.0](https://github.com/zechengtang/VPack)** 压缩已编码的参考视频。推荐使用默认的 `2/5` 设置。

## 步数约定

Spark 安装器默认按 20 步去噪配置。由于 [`MiniMaxH3Scheduler`](https://huggingface.co/docs/diffusers/main/api/schedulers/minimax_h3) 会计入末尾的 `σ=0`，请在调用 pipeline 时传入 `num_inference_steps=21`。如果沿用 pipeline 的默认值 `num_inference_steps=50`，请在安装器中设置 `num_denoise_steps=49`。

<a id="todo"></a>
<a id="project-status"></a>

## 🧭 项目进展与计划

Diffusers 与 ComfyUI 是两条独立的实现路线。下面分开记录两者的进展，
避免将后端算子、ComfyUI 打包和兼容性工作混为一谈。

### Diffusers

| 状态 | 项目 | 资料 |
|---|---|---|
| ✅ 已实现 | MiniMax-H3 的 Spark 注意力集成，融合算子支持 SM80、SM86、SM89、SM90（在 NVIDIA H20 上编译）和 SM120 | [使用与算子文档](h3_sparse_attention/README.md) · [性能对照表](docs/kernel_performance_matrix.md) |
| ✅ 已实现 | 针对 Ref2VA 任务的进一步优化 | [VPack（ComfyUI 参考视频压缩）](https://github.com/zechengtang/VPack/blob/main/README.zh-CN.md) · [`sparse_scope` 说明](docs/sparse_scope.md) |
| 🗓️ 计划中 | 支持 SM100 的融合 Spark 算子 | 等待 GPU 资源 |
| ✅ 已发布 | Spark-H3 技术报告（2026 年 11 月 18 日） | [arXiv:2611.24256](https://arxiv.org/abs/2611.24256) |

### ComfyUI

| 版本 | 更新日期 | 状态 | 主要改进 / 预计更新 | 发布 / 跟踪 |
|---|---|---|---|---|
| v0.1.1 | 2026-10-09 | ✅ 已发布 | 首个稳定的 SM89 / SM120 Linux 安装包；修复 v0.1.0 的 CUDA Graph 分配生命周期问题；内置 5 组代表性工作流 | [发布说明](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.1.1) |
| v0.1.2 | 2026-10-11 | ✅ 已发布 | 新增经过验证的 SM89 / SM120 Windows 安装包；修正内置工作流并优化 LBH 双采样示例 | [发布说明](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.1.2) |
| v0.1.3 | 2026-10-13 | ✅ 已发布 | 新增经过验证的 SM86 安装包；适配 KJNodes 低显存节点；新增 `fidelity`、`speed`、`custom`、`dense` 预设及 dense 后端选择 | [发布说明](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.1.3) |
| v0.1.4 | 2026-10-15 | ✅ 已发布 | 新增 ComfyUI 0.40.x 支持、面向 Ref2VA 的 `sparse_scope`、可配置 `producer_chunk` 及 Ref2VA 节点内提示 | [发布说明](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.1.4) |
| v0.1.5 | 2026-10-19 | ✅ 已发布 | 通过 comfy-kitchen 0.2.39 新增 ComfyUI 0.42.x 支持；发布 Linux 和 Windows 的 SM86/SM89/SM120 安装包，每包也内置适配 ComfyUI 0.38.x–0.40.x 的 wheel | [发布说明](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.1.5) |
| v0.2.0 | 2026-11-06 | ✅ 已发布 | 通过独立后端解耦 Spark-H3 与 ComfyUI 官方 `comfy-kitchen` 依赖；支持 ComfyUI 0.38.x–0.40.x 和 0.42.x–0.47.x；推荐使用速度和稳定性经过更充分测试的默认 0.2.37 后端 | [发布说明](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.0) |
| v0.2.1 | 2026-12-12 | ✅ 已发布 | 新增 ComfyUI 0.48.x 和 HyperFlow H3 Flash 支持，将默认稀疏范围调整为 `joint-video`，修复 ComfyUI Windows 便携版安装问题。沿用 v0.2.0 的预编译 CUDA wheel。 | [发布说明](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.1) |
| v0.2.2 | 2027-01-01 | ✅ 已发布 | 升级至 `spark-h3-kitchen 0.2.45`，优化精确计算内核，新增 `independent-max` 布局和 Ref2VA 的 `sep-video` 稀疏范围。 | [发布说明](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.2) |

## 🤝 致谢

感谢 [MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3) 和 [Sol-Attn / Sol-Engine](https://github.com/NVlabs/Sana/tree/sol-engine) 提供模型与注意力基础设施。算子归属和所含许可证信息请参阅[第三方声明](sol_attn/THIRD_PARTY_NOTICES.md)。

<a id="special-thanks"></a>

## ❤️ 特别感谢

- 感谢 **Smthem**（[GitHub](https://github.com/smthemex) · [哔哩哔哩](https://space.bilibili.com/439655233)）在 Spark-H3 的 ComfyUI 插件开发过程中给予的支持与帮助；
- 感谢 **AI绘画KK**（[GitHub](https://github.com/kkget) · [哔哩哔哩](https://space.bilibili.com/313528845)）在 MiniMax-H3 工作流的探索与实践方面给予的宝贵指导和支持，并帮助传达了社区对 Windows 安装包的需求；
- 感谢 **AIwood爱屋研究室**（[GitHub](https://github.com/slmonker) · [哔哩哔哩](https://space.bilibili.com/503934057)）指出了 Spark-H3 应用于双采工作流时出现的一个 Bug，并提出了将 dense backend 切换为 Kitchen 的宝贵改进建议，使插件的加速比得到进一步提升。

## ⭐ Star History

<p align="center">
  <a href="https://www.star-history.com/?repos=zechengtang%2FSpark-H3&amp;type=date&amp;legend=top-left">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=zechengtang/Spark-H3&amp;type=date&amp;theme=dark&amp;legend=top-left">
      <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=zechengtang/Spark-H3&amp;type=date&amp;legend=top-left">
      <img alt="Spark-H3 GitHub Star 历史曲线" src="https://api.star-history.com/chart?repos=zechengtang/Spark-H3&amp;type=date&amp;legend=top-left" width="720">
    </picture>
  </a>
</p>

## 📄 许可证

Spark-Attn 的原创代码和文档采用 [Apache License 2.0](LICENSE)。第三方组件保留其原有许可证和声明，详见[第三方声明](sol_attn/THIRD_PARTY_NOTICES.md)。MiniMax-H3 模型权重仍受其上游许可证约束。
