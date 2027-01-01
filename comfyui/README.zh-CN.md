# Spark-H3 ComfyUI 节点

<p align="center">
  <a href="README.md">English</a> |
  <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

Spark-H3 为 ComfyUI 原生 MiniMax-H3 提供 **MiniMax H3 Spark Attention** 节点。
选择与 GPU 匹配的版本，接在模型加载器和 `BasicGuider` 之间。同一模型只使用一个注意力补丁。

节点支持 Linux 和 Windows x86_64，要求 NVIDIA GPU 支持 CUDA BF16。
GeForce RTX 30 系选 SM86，40 系选 SM89，50 系及 RTX PRO 5000/6000 Blackwell 选 SM120。

## 安装

Spark-H3 v0.2.2 支持 ComfyUI 0.38.x–0.40.x 和 0.42.x–0.48.x。
CUDA 13.0 预编译包覆盖 **Windows SM86、Windows SM120 和 Linux SM120**。
Registry 包不含 wheel，Linux SM86 及两个平台的 SM89 需自行构建后端。

新安装和升级均请依照[中文安装指南](INSTALL.zh-CN.md)，用启动 ComfyUI 的 Python 运行新版 `install.py`。
安装器仅使用独立的 `spark-h3-kitchen` 0.2.45（构建后缀 `.4`），保留宿主 ComfyUI 所需的官方 `comfy-kitchen`。
从 [v0.2.1](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.1) 升级时，请删除旧命令中指定独立后端 0.2.37 或 0.2.39 的参数。

## 模型与工作流

从 [Comfy-Org 的 MiniMax-H3 仓库](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main)下载原生模型，按 ComfyUI 的目录放置：扩散模型放 `models/diffusion_models`，文本编码器放 `models/text_encoders`，视频和音频 VAE 放 `models/vae`。也可以通过 `extra_model_paths.yaml` 使用已有模型目录。示例默认使用官方 `minimax_h3_video_vae_fp16.safetensors`。VAE 选择不改变 Spark attention 算法。

建议先将 ZIP 的 `workflows/` 目录下的原始 MiniMax-H3 示例拖入画布，检查模型文件名。
下表链接的仓库示例使用 SM120 节点。使用 SM86 或 SM89 时，请选择 Registry 包中对应架构的工作流，
或将 Spark 节点换成匹配本机 GPU 的版本。

| 工作流示例 | 视频时长 | 配置 |
| --- | --- | --- |
| [原始 MiniMax-H3](../workflows/spark_h3_vdn8_14p4s_t2va.json) | 14.4 秒 | 20 步，无 LoRA，无额外节点 |
| [LightX2V 8-step LoRA](../workflows/spark_h3_lightx2v_768p_8step_lora_14p4s_t2va.json) | 14.4 秒 | [下载 LoRA](https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/main)，使用 `res_multistep` |
| [Larryvrh 8-step LoRA](../workflows/spark_h3_larryvrh_8step_lora_14p4s_t2va.json) | 14.4 秒 | [下载 LoRA](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) 并[转换](#larryvrh)，使用 `euler` |
| [DMAD 4-step LoRA](../workflows/spark_h3_dmad_4step_lora_5p2s_t2va.json) | 5.2 秒 | [转换 LoRA](#dmad)，使用随包提供的重新加噪采样器 |
| [LBH 官方双阶段 + LightX2V 4-step](../workflows/spark_h3_lbh_official_lightx2v_4step_5p2s_i2va.json) | 5.2 秒 | 需安装 [LBH 节点与 latent 放大模型](#lbh) |
| [Alibaba-PAI PDD Acc FL2VA 8-step](../workflows/spark_h3_alibaba_pai_acc_fl2va_8step_lora_5p2s_t2va.json) | 5.2 秒 | 仅在仓库提供。使用 [PDD Apply 节点及其 sigmas](#alibaba-pai) |

ZIP 包含前五个工作流，所需的额外权重和第三方节点须另行下载。普通 LoRA 放在 `models/loras`。
前三个工作流使用相同的 VDN 三镜头提示词、种子和 1344×768 分辨率，共 345 帧，帧率为 24 FPS。

## Spark 节点设置

六个示例均使用 `topk_mode=topk_ratio` 和 `reblock_layout=q_reuse_k`。
默认 `topk_ratio=0.2` 精确计算 20% 的候选视频块，LBH 高清阶段使用 10%。
`steps` 填采样器实际调用模型的次数。默认 `strict=true`，遇到不支持的输入会报错。
完整参数见 [Spark 节点参数说明](../docs/comfyui_spark_node_parameters.md)。

提醒按钮、`target-video` 警告和悬停说明跟随 ComfyUI 界面语言。简体中文界面显示简体中文，
其他语言（包括繁体中文）默认使用英文。切换语言不会改变旧工作流的参数值和连线。

Spark 节点最前面的 `mode` 按 `fidelity / speed / custom / dense` 排列。
`fidelity`（默认）填入 20% dense 预热，`speed` 填入
`warmup_mode=warmup_ratio, warmup_ratio=0`，`custom` 使用手动 warmup 配置，
`dense` 原样输出未打补丁的模型。原 `enabled` 开关被移除，但 `warmup_mode`、
`warmup_ratio`、`warmup_steps` 都保留。手动修改当前生效的 warmup 参数使其
不符合预设时，mode 自动变为 `custom`；修改未生效的参数不会触发切换。
切换到 `dense` 也不会清空 warmup 值，便于之后切回 Spark。
从其他 mode 切换到 `fidelity` 时，会把未连接成外部输入的 warmup mode 和比例
重新写为 `warmup_ratio` 和 `0.2`。`fidelity` 下还会显示一个不参与序列化的提醒
按钮：“双采高分辨率二阶段：建议使用 mode=speed → 一键切换”。点击即可应用
speed 预设。

Ref2VA 可通过 `sparse_scope` 选择参与稀疏注意力的视频范围。
新节点和省略该参数的 API 调用默认使用 `joint-video`。

| 范围 | 参考视频和目标视频的处理方式 |
| --- | --- |
| `joint-video`（默认） | 两者联合分组，统一执行 Reblock、Top-K 和 Reweight。 |
| `sep-video` | 两者分别分组，按 query 所属视频使用各自的 Reweight 统计，共享 Top-K 候选池。 |
| `target-video` | **Ref2VA 开销较高，不建议常规使用。** 仅目标视频内部使用稀疏注意力。所有涉及参考视频的交互都精确计算，不占 Top-K 预算。 |

静态参考图、文本和音频始终精确计算。没有多时间位置的参考视频时，三种范围都走相同的目标视频路径。
当参考视频增加候选块数时，建议用 `topk_ratio` 保持相近的保留比例。
每种范围均可搭配下方任一 `reblock_layout`。

加载旧工作流时保留已保存的范围。旧值 `target` 对应 `target-video`，`ref+target` 对应
`joint-video`。如果旧版已将工作流保存为 `joint-video`，要让参考视频保持精算，请手动切换到 `target-video`。

默认的 `reblock_layout=q_reuse_k` 只为 K 建树，Q 复用 K 的排列。
`independent` 和 `independent-max` 都为 Q 和 K 分别建树。选择 `independent-max` 时，
Kitchen 在 INT8 质心打分和原生 Top-K 选块之间执行 `diag_max`。对含有共同原始位置的块对，
取同一位置的 Q/K 最高分，减去 K 中心化在该 Q 块上产生的偏移量，再减 12（以 log2 为单位），
与质心分数取较大值，原地写回 FP16 工作区。入选的块可能改变，Top-K 预算保持不变。
若预算取整后已覆盖全部视频块，节点会跳过修正。
v0.2.2 的原生 `diag_max` 使用 `spark-h3-kitchen` 0.2.45 的
`+spark.h3.<arch>.<cuda>.4` 构建，例如 `0.2.45+spark.h3.sm120.cu130.4`。
外部 `exact_mask` 接口保留用于数值验证。

使用默认布局时，可点击“试用 independent-max”，保留原有 Top-K 和稀疏范围。与 `q_reuse_k` 相比，
相同 Top-K 下的保真度提升在 2MP 测试中较常见，0.98MP 仅部分样本受益。

Spark 节点已隐藏 `tail_granularity` 和 `producer_chunk`。加载旧工作流时会移除
这两项的控件值和连线，保留 `reblock_layout` 和 `sparse_scope` 的有效选择。
直接调用 Python 仍可传入这两个参数，默认值分别为 `query` 和 `16384`。
环境变量 `H3_SPARK_PRODUCER_CHUNK` 可覆盖后者。

`dense_backend` 控制 dense 预热、固定 dense 层、短序列和非严格模式回退。
默认 `inherit` 不强制覆盖，沿用模型或 ComfyUI 当前的注意力后端；也可以选择
`kitchen`、`sage` 或 `sdpa`，只对这些 dense 调用强制使用对应后端。该切换发生在 Python
分发层，不需要重新编译各架构的 Spark wheel；`sage` 需要安装 SageAttention，
`kitchen` 使用独立 `spark-h3-kitchen` 包提供的 INT8 attention，不会覆盖
ComfyUI 官方 `comfy-kitchen`。
`inherit` 不注入新的 attention override：模型、上游节点或 ComfyUI 已经选择的
后端会原样保留，包括官方 `comfy-kitchen` 提供的 Kitchen Attention；但 Spark-H3
不会主动选择它。
当保持 `inherit` 且该参数未连接外部输入时，节点会显示一个不参与序列化的提示按钮：
“Dense warmup 加速：可使用 dense_backend=kitchen → 一键切换”。点击即可应用 kitchen，
默认值仍保持 `inherit`。

### 显存不足（OOM）

Spark-H3 运行时如果显存不足，建议试用 [Kijai 在官方 comfy-kitchen 中实现的显存友好型分块 Spark-Attn](https://github.com/Comfy-Org/ComfyUI/pull/17988)。
在 ComfyUI 0.48.0 及以上版本中，用原生 **Model Sparse Attention** 节点替换 Spark-H3 节点，
选择 `method = spark-attn`。现有的 `dense_backend` 快捷按钮只影响 Dense 计算。

可以在 Spark 节点说明中查看这条建议。前端识别到 Spark 节点或其稀疏注意力调用栈中的显存 OOM 时，
也会显示临时提醒，工作流保持不变。

### KJNodes 低显存节点

Spark 可与 ComfyUI-KJNodes 的 `MiniMax H3 Low VRAM Attention` 和
`MiniMax H3 Chunk FeedForward` 组合，推荐且受支持的 MODEL 连接顺序是：

```text
模型加载器 → MiniMax H3 Low VRAM Attention → MiniMax H3 Chunk FeedForward
          → MiniMax H3 Spark Attention → BasicGuider
```

必须把 Low VRAM Attention 放在 Spark 前面：Spark 会在安装补丁时检测它的
`sol_take_forward` 协作标记，并选择独立的 head-chunk 兼容路径。不连接该节点时
仍安装原有 Spark block patch，没有每层运行时兼容判断。Chunk FeedForward 只分块
执行 MLP，与 attention patch 相互独立。两种适配均复用现有 Spark CUDA 接口，
不需要重新编译 SM86、SM89 或 SM120 wheel。更多分块通常降低峰值显存，但会增加
kernel 调用次数和耗时。

## 可选工作流

请在 Spark-H3 仓库根目录运行下列转换命令，使用安装了 PyTorch 和 `safetensors` 的 Python，
并将示例路径替换为本机文件路径。

### Larryvrh

用 [Larryvrh 转换脚本](../tools/convert_larryvrh_lora_comfyui.py) 对 v4 权重执行一次转换。
如果在 ZIP 解压后的插件目录中运行，将脚本路径改为 `convert_larryvrh_lora_comfyui.py`。

```bash
python tools/convert_larryvrh_lora_comfyui.py \
  --input /path/to/minimax_h3_turbo_v4_step600_ema.safetensors \
  --output /path/to/ComfyUI/models/loras/minimax_h3_turbo_v4_step600_ema_comfyui_curve_bf16.safetensors
```

转换会保留 208 个主干 LoRA，将 51 个 AdaLN 更新从 2688 维时间嵌入投影到
裁剪模型的 8 维时间曲线基底。v4 权重在 AdaLN 输出矩阵前测得的投影误差平均约为 0.10%，
最大约为 0.22%。使用原生 `LoraLoaderModelOnly` 加载转换后的文件并配合 Euler 采样器，
无需 Larryvrh 自定义节点，也省去了逐步执行的 LoRA 矩阵乘法。

### DMAD

使用[仓库中的转换脚本](../scripts/convert_dmad_lora_to_comfyui.py)处理 Diffusers 格式的
rank-128 LoRA。ZIP 随附 DMAD 采样器，转换脚本需从仓库获取。

```bash
python scripts/convert_dmad_lora_to_comfyui.py \
  /path/to/dmad_minimax_h3_4step_lora_critic.safetensors \
  /path/to/ComfyUI/models/loras/dmad_minimax_h3_4step_lora_critic_comfyui_bf16.safetensors
```

脚本会合并 Q/K/V 适配器，并按 ComfyUI 的顺序调整 SwiGLU 的两个分支。
用 `LoraLoaderModelOnly` 加载转换后的文件，在 Spark 前添加 `MiniMaxH3SigmaShift`，
视频偏移设为 12，音频偏移设为 2。保留 `MiniMaxH3DMADSampler`，
以使用 DMAD 训练时的重新加噪规则。

### LBH

安装 `LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler`，并将
`minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors` 放入
`ComfyUI/models/latent_upscale_models/`。

第一阶段在 0.2 MP 下使用 8 步 `simple` 调度的前 4 次模型评估。从 `denoised_output`
分离音视频 latent，只放大视频 latent。第二阶段在 0.98 MP 下重新加噪，
用视频 sigmas `0.9035, 0.6316, 0.3158, 0.0` 完成 3 次模型评估。
Spark 只作用于第二阶段，使用 `mode=speed` 和 `topk_ratio=0.1`。

### Alibaba-PAI

安装 `BSAI-ComfyUI-MiniMax-H3-PDD-Acc`，将原始权重放入 `models/pdd_acc`，
确保 FL2VA 或 Ref2VA 权重与相应的基础模型匹配。每个文件包含 rank-64 主干 LoRA
和 32 个 PDD 输出头，需用 `MiniMaxH3PDDAccApply` 一并加载。
将它的 `sigmas` 输出直接连接到 `SamplerCustomAdvanced`，使用 `euler`、CFG 1.0、
视频偏移 12、音频偏移 3。权重来源、校验值和 Diffusers 用法见
[接入说明](../docs/alibaba_pai_minimax_h3_acc.md)。

对于 Diffusers，在 FL2VA 的 `pipeline.transformer` 或 Ref2VA 的 `pipeline.transformer_ref` 上
调用 [`apply_pdd_lora`](../scripts/minimax_h3_pdd.py)，用返回的 `nfe` 设置 `num_inference_steps=nfe + 1`。

## 实现说明

Spark 使用 ComfyUI 原生 MiniMax-H3 的块替换机制，支持 T2VA、FL2VA 和 Ref2VA。
v0.2.1 也支持保留原生 H3 模块的 HyperFlow-H3 和 HyperFlow-H3-Flash 模型。

Sol-Engine 的 Sol 近似分支只下采样 K/V、保留逐条 Q；ComfyUI 原生 Sol 同时按块下采样 Q 和 K/V。Spark 节点默认使用逐 Q 模式，但两套实现的路由、INT8 数值路径、模型权重和推理步数仍有差异，因此输出和加速比例尚未完全对齐。
