# Spark 分块计算

Spark 节点的 `chunk_path` 默认为 `none`。选择 `drop_k` 可分块投影 QKV。
底层还保留 `keep_k` 用于实验，直接传给节点会报错。两种实现都先完成当前
输入的 reblock，再执行分块 producer 和 BSA/reweight。

| 方案 | 规划阶段 | 规划完成后 |
| --- | --- | --- |
| `drop_k` | 仅保留变换后的 K 特征表 | 释放该表，再分块重算 QKV |
| `keep_k` | 保留 norm/RoPE 后的 K 和小变换矩阵，按需生成变换块 | 量化 K，释放 BF16 K，再分块投影 Q/V |

两种实现都不会跨层或跨采样步保留原始 K。旧的 `use_chunked`、
`chunked_scheme` 和 `H3_SPARK_SPLIT_SCHEME` 已移除，旧工作流需手动设置 `chunk_path`。

自定义 Sol 节点有独立的 `chunk_path` 选项。默认 `chunked` 沿用官方 H3 分块
producer。选择 `none` 会使用模型原始 QKV 投影，再由官方 attention override
调用非分块 `sol_attn`，完整浮点 QKV 同时驻留可能增加峰值显存。两种设置都
沿用官方稀疏窗口、sink 和 dense 层策略，预热百分比映射保持 0.1.5 行为。
也可选择 ComfyUI 官方 `Model Sparse Attention` 节点的 `sol-attn`。

## 构建与使用

默认 `chunk_path=none` 无需额外构建。要启用 `drop_k`，需要带
`_C.spark_attn_chunked_core` 的独立后端 `spark-h3-kitchen`，还需要单独编译
split producer 动态库。请保留 ComfyUI 官方的 `comfy-kitchen`，不要覆盖它。

> **已发布的 0.2.1 ZIP 用户请注意**
>
> 发行包中的独立 wheel 已包含分块入口，但当时的节点和 producer 构建脚本仍使用
> 官方 Kitchen 的 CUDA 模块和头文件路径。要使用分块，请使用当前仓库中配套的
> 节点和构建脚本，或从同一份源码重新生成节点包。只替换 wheel 或编译
> `libproducer.so` 无法修正旧脚本。旧版 0.1.5 的预编译 wheel 还缺少该原生入口。

以下以 Linux、SM120、CUDA 13.0 为例，在同一个 Bash 会话中运行。
准备 Git、CUDA 13.0 Toolkit、C++ 编译工具和可访问 GitHub 的网络。
脚本使用 Linux 编译参数，Windows 需另行适配和验证。

### 1. 确认已安装的独立实现

将 `SPARK_ROOT` 设为当前仓库根目录，或从该源码生成的 `ComfyUI-Spark-H3`
节点目录。`SPARK_PY` 应指向运行 ComfyUI 的 Python。根据 GPU 选择 `sm86`、
`sm89` 或 `sm120`。

```bash
export SPARK_ROOT=/absolute/path/to/Spark-H3
export SPARK_PY=/absolute/path/to/comfyui/venv/bin/python
export SPARK_ARCH=sm120
export SPARK_BUILD_ROOT="$(mktemp -d)"
export SPARK_KITCHEN_IMPLEMENTATION=0.2.37

"$SPARK_PY" - <<'PY'
import os
from importlib.metadata import version
import torch
from spark_h3_kitchen.backends import cuda

expected = f"{os.environ['SPARK_KITCHEN_IMPLEMENTATION']}+spark.h3.{os.environ['SPARK_ARCH']}.cu130.1"
actual = version('spark-h3-kitchen')
print(actual, cuda._C.__file__)
assert actual == expected, (actual, expected)
for name in ('spark_attn', 'spark_attn_chunked_core', 'sol_attn_plan',
             'sol_producer_begin', 'sol_producer_chunk'):
    assert callable(getattr(cuda._C, name, None)), name
print('Spark native APIs: OK')
PY
```

默认独立实现为 `0.2.37`。如果选用 `0.2.39`，将 `SPARK_KITCHEN_IMPLEMENTATION`
改为 `0.2.39` 并核对实际安装版本。实现版本与宿主的 `comfy-kitchen` 版本无关。
如缺少匹配后端，执行以下命令后重新检查。需要强制源码编译时，加上
`--source` 并备好 CMake 和 Ninja。

```bash
installer="$SPARK_ROOT/install.py"
if [[ ! -f "$installer" ]]
then
  installer="$SPARK_ROOT/comfyui/install.py"
fi
"$SPARK_PY" "$installer" --kitchen-implementation "$SPARK_KITCHEN_IMPLEMENTATION"
```

### 2. 准备匹配的头文件并编译 producer

调用 `kernel_builder.prepare_source` 获取同一实现的固定源码和子模块。
它会应用补丁并生成 `spark_h3_kitchen` 目录。0.2.37 沿用文件名为
`comfy-kitchen-spark-v0.2.36.patch` 的补丁，0.2.39 使用
`comfy-kitchen-spark-v0.2.39.patch`。已有匹配 wheel 时无需重新编译 wheel。

```bash
"$SPARK_PY" - <<'PY'
import os, sys
from pathlib import Path

root = Path(os.environ['SPARK_ROOT'])
builder = root if (root / 'kernel_builder.py').is_file() else root / 'comfyui'
sys.path.insert(0, str(builder))
from kernel_builder import prepare_source, KITCHEN_SOURCE

prepare_source(
    root, Path(os.environ['SPARK_BUILD_ROOT']) / 'kitchen-source',
    source_url=KITCHEN_SOURCE,
    kitchen_implementation=os.environ['SPARK_KITCHEN_IMPLEMENTATION'],
    architecture=os.environ['SPARK_ARCH'], cuda_tag='cu130',
)
PY

"$SPARK_PY" "$SPARK_ROOT/scripts/build_spark_split.py" \
  --kitchen "$SPARK_BUILD_ROOT/kitchen-source" \
  --output "$SPARK_BUILD_ROOT/libproducer.so" --arch "${SPARK_ARCH#sm}"
export H3_SPARK_SPLIT_LIBRARY="$SPARK_BUILD_ROOT/libproducer.so"
```

在同一环境中启动 ComfyUI，确保进程可以读取 `H3_SPARK_SPLIT_LIBRARY`。
长期使用时，将动态库复制到持久目录，并将该环境变量指向新的绝对路径。

### 3. 启用分块

在 Spark 节点中设置 `chunk_path=drop_k`。缺少动态库时会提示构建方法。

- 使用 `full`、`q_reuse_k` 和 `legacy` midpoint 默认配置。输入要求 BF16、
  `head_dim=128`、`batch=1`，`producer_chunk` 必须为 64 的正整数倍。
- 不支持 `topk_only`、`reblock_only`、`reweight_only`、跨层排列复用、
  Spark 内部的层次化 head 分组规划或独立 Q/K 规划。两种 `chunk_path`
  设置均不支持 fused midpoint。
- 使用 KJNodes 时，将 `MiniMaxChunkFeedForward` 和 `MiniMaxLowVRAMAttention`
  接在 Spark 之前。前者保持原样，后者的 `head_chunks` 可与 token 分块组合。
  每组独立维护 bootstrap/steady 统计及 reblock plan，最终恢复完整 head 布局。
  非分块 Spark 使用 KJ 的投影后 compose hook，分块 Spark 使用投影前的 split producer。
  增加 head 分组数通常能降低临时工作区峰值，但重复调度可能显著增加耗时。
- 使用 SelfLift 两阶段配置时，只在高分辨率分支接入 Spark，设置零 warmup
  和零 dense layers，保留低分辨率分支的 dense 后端。SelfLift 适配会拒绝额外
  的顶层 attention override。启用 spatial tiling 后，Spark 的 `steps` 必须
  覆盖全部 tile 的模型前向，否则同一轮采样内可能重置状态。例如 3 个采样步
  乘以 4 个 tile 需要至少 12，SelfLift 的采样步数和 sigmas 保持不变。

## 验证与回放

测试和回放脚本仅随完整仓库提供。将 `SPARK_ROOT` 指向对应源码目录。
缺少 CUDA 或 `H3_SPARK_SPLIT_LIBRARY` 时会跳过相关测试，请核对跳过原因。

```bash
cd "$SPARK_ROOT"
export COMFYUI_ROOT=/absolute/path/to/ComfyUI
export PYTHONPATH="$SPARK_ROOT:$COMFYUI_ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$SPARK_PY" -m pytest -q -ra \
  tests/test_spark_split.py tests/test_spark_split_allocator.py \
  tests/test_comfyui_plugin.py
```

两种方案的测试覆盖 bootstrap/steady、非整块输入、原生 producer 对照、
普通与 INT8 ConvRot 投影、KJ 不均匀 head groups、分配器和 ComfyUI 节点集成。
在同一环境中可回放已有的 QKV 记录。

```bash
"$SPARK_PY" scripts/benchmark_spark_split.py \
  --capture /path/to/native_eval3_layer0.pt \
  --output /path/to/replay.json --chunk 4096
```

回放从 GPU 驻留的原始 QKV 开始，排除线性投影、CPU 传输和 VAE。
端到端显存和耗时需单独测量。历史 [5s768p 实验报告](spark_split_5s768p_20261031.md)
记录了使用环境变量切换方案时的一次预热和两轮正式测试。

## 旧实现与复现

旧版 H3 的 `_native_spark_attention_chunked` 和 `comfy_kitchen_spark_attention_chunked`
调度、CPU K staging、token-stream 和 feature-stream 规划、上游补丁中的
`spark_attn_chunked`、`_spark_attn_chunked_native` Python 接口均已移除。
两个现有方案仍复用 `_C.spark_attn_chunked_core` 的量化重排、路由、exact attention
和 reweight 内核。复现旧实验请使用对应归档源码。
