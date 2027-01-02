# ComfyUI Spark 节点参数

将与 GPU 匹配的 Spark 节点接在 MiniMax-H3 模型加载节点与采样器之间。三个节点使用相同的参数。安装及工作流示例见 [ComfyUI 中文指南](../comfyui/README.zh-CN.md)。

提醒按钮、`target-video` 警告和悬停说明跟随 ComfyUI 界面语言。简体中文界面显示简体中文，其他语言（包括繁体中文）默认使用英文。切换语言不会改变参数名、选项值、连线或旧工作流中的设置。下文以简体中文界面为例。

| GPU | 节点 |
| --- | --- |
| GeForce RTX 30 系 | `MiniMax H3 Spark Attention (SM86)` |
| GeForce RTX 40 系 | `MiniMax H3 Spark Attention (SM89)` |
| GeForce RTX 50 系及 RTX PRO 5000/6000 Blackwell | `MiniMax H3 Spark Attention (SM120)` |

Spark-H3 v0.2.2 支持 ComfyUI 0.38.x–0.50.x。Windows 提供 SM86、SM89 和 SM120 预编译包，Linux 提供 SM120 预编译包。各包仅显示本架构的 Spark 节点。Registry 包包含三种节点，不内置 wheel。Linux 下的 SM86 和 SM89 需自行构建后端。

节点最前面的 `mode` 按 `fidelity`、`speed`、`custom`、`dense` 排列。它取代 `enabled`，但不会取代 `warmup_mode`、`warmup_ratio` 和 `warmup_steps`：选择 fidelity/speed 时自动填入推荐 warmup 值；手动修改当前生效的 warmup 参数使其不再符合预设时，mode 自动变为 custom。切换到 dense 只旁路 Spark，不会清空 warmup 配置。`topk_mode` 仍显示在 Top-K 参数上方，并只读取当前模式使用的 Top-K 数值框。

## 常用设置

新建 Spark 节点默认使用 `mode=fidelity`、`warmup_mode=warmup_ratio`、`warmup_ratio=0.2`、`topk_mode=topk_ratio`、`topk_ratio=0.2`、`reblock_layout=q_reuse_k` 和 `sparse_scope=joint-video`。切换到固定块数模式时，`topk_blocks` 默认是 `228`。选择 `speed` 会把 warmup ratio 填成 0。`dense` 直接传出原模型。`steps` 填实际采样调用次数。

从其他 mode 切换到 `fidelity` 会重新写入未连接成外部输入的 `warmup_mode=warmup_ratio` 和 `warmup_ratio=0.2`，因此可以覆盖之前的手动 warmup 设置。手动改变当前生效的 warmup mode/数值后会立即进入 `custom`，再选择 fidelity 即可重新应用预设；修改当前未生效的 `warmup_steps` 不会误触发 custom。预设控制字段连接外部输入时也会进入 custom，因为实际运行值由上游决定。fidelity 下会出现不参与工作流序列化的提醒按钮：“双采高分辨率二阶段：建议使用 mode=speed → 一键切换”。点击即可应用 speed 预设。

在本地 10 秒 768p 样本中，视频有 72,576 个 token，按 64 token 一块分成 1,134 个候选视频块。因此 `topk_blocks=114/228/342` 分别约为 **10%/20%/30% 精确保留比例**。在这几个预算中，10% 更偏速度，30% 更偏保真度，建议从 20% 开始。这里的“10%”是精确选中的候选块比例，不是 10% 被跳过；未选中块仍可经过 Spark 的近似校正。改变时长、分辨率或视频 token 布局时，相同块数对应的百分比也会变化。

## 所有输入

| 参数 | 作用与建议 |
| --- | --- |
| `model` | 要打补丁的 ComfyUI 原生 MiniMax H3 `MODEL`。连接模型加载节点输出，Spark 节点输出再接采样器。 |
| `mode` | 按 `fidelity / speed / custom / dense` 排列。`fidelity`（默认）填入 `warmup_mode=warmup_ratio, warmup_ratio=0.2`；`speed` 填入相同 mode 和 ratio 0；`custom` 使用手动 warmup 配置；`dense` 等价于原来的 `enabled=false`，不安装 Spark 补丁并原样输出模型。dense 不清空 warmup 值。 |
| `steps` | 一次采样的模型调用次数，用于按步数计算预热。通常与采样器的 `steps` 相同；应按实际模型调用次数设置。 |
| `warmup_mode` | 选择用比例或固定调用次数表示 dense 预热长度。mode 预设会选择 `warmup_ratio`，但用户可以改回 `warmup_steps`。 |
| `warmup_ratio` | `warmup_mode=warmup_ratio` 时生效，范围 0–1。默认/fidelity 为 0.2，speed 填入 0。 |
| `warmup_steps` | `warmup_mode=warmup_steps` 时生效，直接指定 dense 模型调用次数；保留用于精确控制。 |
| `topk_ratio` | 精确计算的候选视频块比例：`0.1≈10%` 速度最快，`0.3≈30%` 保真度最好，建议 `0.15` 或 `0.2` 取得均衡。仅在 `topk_mode=topk_ratio` 时生效。 |
| `dense_layers` | 前多少个 Transformer 层始终使用 dense attention。默认 `0`，表示没有固定 dense 层。 |
| `min_tokens` | 序列 token 数低于此阈值时保持 dense。默认 `12288`，避免短序列走稀疏路径的固定开销；它不是 Top-K 的块数。 |
| `strict` | 默认开启，遇到 Spark 不支持的输入直接报错。关闭时会回退到原 attention 并在日志中记录原因。建议调试时开启，以免误把回退结果当作 Spark。 |
| `sparse_scope` | `joint-video`（默认）对参考视频和目标视频联合分组。`sep-video` 分别分组。`target-video` 仅稀疏目标视频内部的注意力。 |
| `topk_mode` | Top-K 预算方式：默认 `topk_ratio`，用随视频长度变化的比例；`topk_blocks` 用固定块数。 |
| `topk_blocks` | 每个 query 块精确计算的候选视频块数。仅在 `topk_mode=topk_blocks` 时生效；本地 10 秒 768p 样本可参考 `114≈10%`、`228≈20%`、`342≈30%`，建议先用 `228`。实际保留数会受候选块总数限制；额外的 dense sink 不计入这个预算。 |
| `dense_backend` | dense 预热、`dense_layers`、短序列和非严格模式回退使用的注意力后端。`inherit`（默认）不强制覆盖，沿用模型或 ComfyUI 当前设置，并不表示自动选择最快后端；`kitchen` 使用独立的 `spark-h3-kitchen` 提供的 INT8 attention；`sage` 强制使用单独安装的 SageAttention；`sdpa` 强制使用 PyTorch SDPA。选择不可用的强制后端会在安装节点补丁时明确报错，不会静默换成其他后端。此选项只改变 dense 调用，不改变 Spark 稀疏 kernel。 |
| `reblock_layout` | `q_reuse_k`（默认，与 Python API 的 `q_from_k` 同义）让 Q 复用 K 的排列，省去 Q 侧 M2、投影、建树和重复索引存储。`independent` 为 Q 和 K 分别建树。`independent-max` 在双树布局上用原位置匹配的 Q/K 峰值修正块分数。 |

`topk_ratio=0.2` 表示精确选择 20% 的候选块，`topk_blocks=228` 表示固定选择 228 个块。`mode` 提供 warmup 快捷填充、custom 状态或 dense 旁路；实际预热由显式 warmup 参数决定。`topk_mode` 决定 Top-K 的表示方式。

`dense_backend` 在 Python 层选择已安装的后端，切换时无需重新编译 Spark wheel。`sage` 需要安装 `sageattention`。`kitchen` 需要独立的 `spark-h3-kitchen` 支持 INT8 attention，保留 ComfyUI 官方的 `comfy-kitchen`。

当 `dense_backend=inherit` 且该字段没有连接外部输入时，节点会显示不参与工作流序列化的按钮“Dense warmup 加速：可使用 dense_backend=kitchen → 一键切换”。点击后会将 dense backend 切换为 kitchen，按钮随即隐藏；默认值仍保持 inherit。

## Ref2VA 的稀疏范围

`sparse_scope` 决定哪些视频 token 参与稀疏注意力，`reblock_layout` 决定如何在该范围内对 Q/K 分组和打分。三种范围均可搭配 `q_reuse_k`、`independent` 或 `independent-max`，共九种组合。

| `sparse_scope` | Reblock 和 Reweight | Top-K 候选池 |
| --- | --- | --- |
| `joint-video`（默认） | 参考视频和目标视频联合分组，共用统计量。 | 两者共同组成一个候选池。 |
| `sep-video` | 参考视频和目标视频分别分组，按 query 所属视频使用各自的统计量。 | 两者共享一个候选池，各自不足一块的尾部始终精算。 |
| `target-video` | **Ref2VA 开销较高，不建议常规使用。** 仅对目标视频分组。涉及参考视频的所有注意力交互都精算。 | 只有目标视频的完整块，参考视频不占预算。 |

静态参考图、文本和音频始终精算。没有多时间位置的参考视频时，三种范围都走相同的目标视频路径，保留单连续区间直接输出优化。参考视频与目标分辨率不同时，`joint-video` 使用展平的组合网格，计算后恢复 ComfyUI 原始顺序。

在 `joint-video` 和 `sep-video` 中，额外的参考视频候选块会降低固定 `topk_blocks` 对应的保留比例。若希望维持相近的保留比例，建议使用 `topk_ratio`。

## 何时使用 `independent-max`

默认的 `q_reuse_k` 只建一棵树。若希望对 Q、K 分别建树，可选 `independent`。若还希望原位置上很强的 Q/K 匹配在块均值较低时也有机会入选，可试用 `independent-max`。

使用默认布局时，点击“试用 independent-max”只会切换 `reblock_layout`，保留当前 Top-K、预热和 `sparse_scope`。按钮本身不写入工作流。选择其他布局、使用 `dense` 模式，或由外部连线控制 `mode` 或 `reblock_layout` 时，按钮会隐藏。

在 ComfyUI 的 20 步、124 帧测试中，固定 seed，用 3 条提示词分别比较 15%、20%、25% 三档 Top-K。以全程 Dense 为参考，使用默认近似排序时，`independent-max` 相比 `q_reuse_k` 在 2MP（1920×1088）的 9 对中有 7 对同时提高 PSNR、降低 LPIPS，在 0.98MP（1344×768）有 4 对同时改善。建议用相同输入和 Top-K 对比自己的工作流。

设 `I` 和 `J` 分别是 Q 块、K 块中 token 的**原始位置**集合。`independent-max` 复用 Kitchen 的 INT8 质心打分。由于该打分对 K 做了中心化，原位峰值也要减去同一行的中心化偏移。默认缩放下，各项均以 log2 为单位。

```text
α = log2(e) / √128
mean(I,J) ≈ dot(Q̄_I, K̄_J − μ_K) × α
peak(I,J) = max_{t ∈ I ∩ J} dot(Q_t, K_t) × α − dot(Q̄_I, μ_K) × α − 12
score(I,J) = max(mean(I,J), peak(I,J))
```

`Q̄_I` 和 `μ_K` 直接取自 Kitchen 的 FP32 预处理结果。`μ_K` 是该批次、该注意力头下全部 K 块均值的平均值，末尾不足一块也计作一块。峰值用原始 BF16 Q/K 做点积并以 FP32 累加。两块没有共同位置时保留原分数。

每个 Q 块最多更新 64 个候选位置。CUDA 直接修改 `blk_idx` 工作区中的 FP16 分数，随后沿用原生 Top-K 预算和同分排序。精算尾块和条件块不参与修正，预算取整后全选时跳过修正。旧版 BF16 外部掩码路径保留用于数值对照。量化和舍入会使两条路径在选块边界上产生差异。

v0.2.2 仅使用独立的 `spark-h3-kitchen` 0.2.45（构建后缀 `.4`），例如 `0.2.45+spark.h3.sm120.cu130.4`。该构建包含 `independent-max` 所需的原生 `diag_max`。宿主的官方 `comfy-kitchen` 仍按 ComfyUI 的依赖要求安装。升级方法见[安装、升级与恢复指南](../comfyui/INSTALL.zh-CN.md)。

## 旧工作流迁移

旧工作流显式保存的 `target-video`、`joint-video` 和 `sep-video` 均会保留。旧别名 `target` 对应 `target-video`，`ref+target` 对应 `joint-video`。未保存范围的工作流和省略该参数的 API 调用默认使用 `joint-video`。如果旧版已将工作流另存为 `joint-video`，新版会沿用该值。要让参考视频保持精算，请手动切换到 `target-video`。

节点界面已隐藏 `tail_granularity` 和 `producer_chunk`。加载旧工作流时会移除这两项的控件值和连线，保留 `reblock_layout` 和 `sparse_scope` 的有效选择。直接调用 Python 仍可传入这两个参数，默认值分别为 `query` 和 `16384`。环境变量 `H3_SPARK_PRODUCER_CHUNK` 可覆盖后者。

## 与 KJNodes 低显存节点组合

支持 `MiniMax H3 Low VRAM Attention` 和 `MiniMax H3 Chunk FeedForward`，推荐连接为：

```text
模型加载器 → Low VRAM Attention → Chunk FeedForward → Spark Attention → 采样器
```

Low VRAM Attention 必须位于 Spark 前面。Spark 在安装时检测其
`sol_take_forward` 标记；检测到后才选择专用 head-chunk 路径，否则继续安装原来的
Spark block patch。这样未使用低显存节点的工作流不会增加逐层判断。把 Low VRAM
Attention 放在 Spark 后面虽然通常不会报错，但 Spark 稀疏阶段不会获得完整的
head 分块和提前释放效果，因此不属于受支持顺序。Chunk FeedForward 修改的是 MLP，
可以与 Spark 并用。两者都不要求重新编译 Spark wheel。
