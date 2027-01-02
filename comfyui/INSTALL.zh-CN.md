# Spark-H3 ComfyUI 中文安装指南

本文适用于 **Spark-H3 v0.2.2**。新安装和升级均使用独立的 `spark-h3-kitchen` **0.2.45**（构建后缀 `.4`），支持 `sep-video` 和原生 `independent-max` 路由。
已发布的 [v0.2.1](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.1) 使用旧版 wheel。
使用该版本时请保留随包提供的安装器，参考[对应版本的安装指南](https://github.com/zechengtang/Spark-H3/blob/comfyui-v0.2.1/comfyui/INSTALL.zh-CN.md)。

## 支持范围

- ComfyUI 0.38.x–0.50.x，且已包含原生 MiniMax-H3 支持。
- Linux 或 Windows x86_64。
- Python 3.12+、支持 CUDA 的 PyTorch（`torch.version.cuda >= 13.0`），以及支持 CUDA BF16 的 NVIDIA GPU。安装器不检查 PyTorch 版本号。
- 预编译包覆盖 Windows SM86、SM89、SM120 和 Linux SM120。Linux SM86 和 SM89 需要自行构建后端。

安装包**不包含** ComfyUI、MiniMax-H3 模型权重、LoRA 或第三方工作流节点。

独立后端使用 `spark_h3_kitchen` 命名空间，与 ComfyUI 官方的 `comfy-kitchen` 并存。
官方包的版本由对应 ComfyUI 的 `requirements.txt` 决定。即使宿主使用较早的官方包，也请直接安装独立后端 0.2.45，无需手动升级官方包。
安装器只接受后缀为 `.4` 的新构建，并核验 Python 参数 `query_anchors`、`reference_blocks`、
`exact_mask`、`diag_max` 及原生扩展标记 `SPARK_SEP_VIDEO_ABI`、`SPARK_EXACT_MASK_ABI`、
`SPARK_DIAG_MAX_ABI`（均须至少为 1）。
从旧版升级时请重新执行本版 `install.py`。外部 `exact_mask` 接口保留用于数值验证。
每个平台 ZIP 内置一份匹配的 0.2.45 wheel，文件名见 `spark_h3_build.json` 和 `wheelhouse/`。

Comfy Registry 包 `ComfyUI-Spark-H3-0.2.2-registry.zip` 不附带 wheel。ComfyUI Manager 会执行
包内的 `install.py`。需要下载时，安装器依据系统、GPU 架构和 CUDA 版本，
从 `spark_h3_build.json` 指定的 GitHub Release 平台 ZIP 中提取
匹配的独立后端 wheel。此方式安装时需要访问 GitHub Releases。离线环境可手动
运行 `install.py --offline --wheel /path/to/匹配的.whl`。旧版覆盖用户另见下方的离线迁移说明。

## 快速安装

### 1. 选择正确的 ZIP

请同时按照操作系统和 GPU 架构选择安装包：

| GPU | 架构 | 平台 | v0.2.2 预编译安装包 |
| --- | --- | --- | --- |
| GeForce RTX 30 系 | SM86 | Windows | `ComfyUI-Spark-H3-0.2.2-windows-x86_64-sm86-cu130.zip` |
| GeForce RTX 40 系 | SM89 | Windows | `ComfyUI-Spark-H3-0.2.2-windows-x86_64-sm89-cu130.zip` |
| GeForce RTX 50 系、RTX PRO 5000/6000 Blackwell | SM120 | Windows | `ComfyUI-Spark-H3-0.2.2-windows-x86_64-sm120-cu130.zip` |
| GeForce RTX 50 系、RTX PRO 5000/6000 Blackwell | SM120 | Linux | `ComfyUI-Spark-H3-0.2.2-linux-x86_64-sm120-cu130.zip` |

正式发布安装时，文件名中的以下部分必须与本机环境一致：

- `linux` 或 `windows`：操作系统。
- `sm86`、`sm89` 或 `sm120`：本版预编译包的 GPU 架构。
- `cu130`：wheel 以 CUDA 13.0 构建。

不同操作系统或 GPU 架构的 ZIP 和后端 wheel 不能混用。安装器只检查 PyTorch CUDA ≥ 13.0，不限制 PyTorch 版本号；较新 CUDA 版本可直接尝试包内 cu130 wheel，无需额外参数。能安装不代表该 PyTorch/CUDA 组合已完成完整工作流验证。

### 2. 关闭 ComfyUI 并解压

先完全关闭正在运行的 ComfyUI，再把 ZIP 解压到 `ComfyUI/custom_nodes/`。解压后应直接看到：

```text
ComfyUI/
├── main.py
└── custom_nodes/
    └── ComfyUI-Spark-H3/
        └── install.py
```

Windows 便携版的正确目录是：

```text
ComfyUI_windows_portable\
├── python_embeded\python.exe
└── ComfyUI\
    └── custom_nodes\
        └── ComfyUI-Spark-H3\
            └── install.py
```

不要形成两层同名目录，例如：

```text
custom_nodes/ComfyUI-Spark-H3/ComfyUI-Spark-H3/install.py
```

如果出现这种情况，请把内层 `ComfyUI-Spark-H3` 的内容上移一层。

### 3. 使用 ComfyUI 自己的 Python 安装

必须使用**启动当前 ComfyUI 的同一个 Python**执行 `install.py`。不要直接双击 `install.py`，也不要随意使用系统的 `python` 或 `pip`。

安装器依次选择 PATH 中的 `uv`、当前 Python 环境中的 `uv` 模块、当前环境已有的 `pip`。uv 命令会明确指定 ComfyUI 的 Python，因此 uv 管理的虚拟环境无需安装 pip。安装器不会自动安装 uv 或 pip。通过 ComfyUI Manager 安装时也会运行同一个安装器。

#### Windows 便携版

在 `ComfyUI_windows_portable` 目录打开 PowerShell：

```powershell
.\python_embeded\python.exe .\ComfyUI\custom_nodes\ComfyUI-Spark-H3\install.py
```

如果旧版包在这里报 `ModuleNotFoundError: No module named 'package_manager'`，
可在同一目录使用以下兼容命令：

```powershell
.\python_embeded\python.exe -c "import sys, runpy; d=r'.\ComfyUI\custom_nodes\ComfyUI-Spark-H3'; sys.path.insert(0, d); sys.argv=[d+r'\install.py']; runpy.run_path(sys.argv[0], run_name='__main__')"
```

这是便携版 Python 的 `._pth` 隔离导致的脚本目录缺失；兼容命令只为本次运行
补充模块搜索路径，无需修改 `python*._pth`。当前安装器会自动处理该路径。

#### Windows `.venv` 虚拟环境

在包含 `.venv` 和 `custom_nodes` 的 ComfyUI 根目录打开 PowerShell：

```powershell
.\.venv\Scripts\python.exe .\custom_nodes\ComfyUI-Spark-H3\install.py
```

#### Linux `.venv` 虚拟环境

在 ComfyUI 根目录打开终端：

```bash
./.venv/bin/python ./custom_nodes/ComfyUI-Spark-H3/install.py
```

使用启动器或自定义环境时，请从启动器设置或 ComfyUI 启动日志中找到实际使用的 Python 路径，再用它执行 `install.py`。

### 4. 重启并打开工作流

安装命令完成且没有报错后：

1. 完全关闭并重新启动 ComfyUI，仅刷新浏览器页面不够。
2. 将安装包内 `workflows` 目录中的 JSON 拖入 ComfyUI 画布。
3. 按工作流说明另行准备模型、LoRA 和可选第三方节点。

### 老版本升级与离线迁移

升级前完全关闭 ComfyUI，把原节点目录备份到 `custom_nodes` 之外。建议解压到空目录。
v0.2.2 仅接受 `spark-h3-kitchen` 0.2.45 的 `.4` 构建。旧命令中的
`--kitchen-implementation 0.2.37` 和 `--kitchen-implementation 0.2.39` 会报错，请删除这些参数。
若使用 `--wheel`，请同时更新路径。安装器会复用已通过检查的新版独立后端。
如果已覆盖解压，新安装器会保留并忽略能识别的旧 Spark wheel，只从当前清单中选择内置包。
新版 ZIP 会校验清单中的 SHA-256。缺件、摘要不符或出现不认识的 wheel 时，请重新解压到空目录。

- 已有官方 `comfy-kitchen` 的用户直接运行安装命令即可。安装器保留官方包，只在需要时更新独立后端。
- 使用 v0.1.5 或更早版本、且 `comfy-kitchen` 版本带有 `+spark.h3.` 的用户，安装器会先验证独立后端，再从所配置的包索引恢复同一基础版本的官方包。恢复后还会检查官方包导入并复验独立后端。如果同时升级 ComfyUI，先按目标 ComfyUI 的依赖清单配置环境。
- 离线时请预装 `packaging>=24`，使用带匹配后端的 ZIP 或另加 `--wheel`。只有旧版覆盖用户需要额外准备可信的官方 wheel，放在节点的 `wheelhouse` 之外。下例适用于原包版本为 `0.2.36+spark.h3.…` 且已解压 Linux SM120 平台包的用户。

```bash
/path/to/ComfyUI/.venv/bin/python ComfyUI-Spark-H3/install.py --offline \
  --official-kitchen-wheel /path/to/comfy_kitchen-0.2.36-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```

`--offline` 禁止在线查找、安装依赖和源码回退。缺少必要的本地 wheel 时会提前退出。
`--skip-dependencies` 仅跳过 requirements.txt，仍可能联网。
请使用同一 Python 环境中的常规 wheel 安装，避免用户目录、可编辑安装或重定向包安装目录。

安装失败或探测不通过时，安装器会自动还原此次变更的两个 Kitchen 包。若提示回滚不完整，
保留报错中的备份目录并检查环境。回滚范围不含手工解压的节点文件、其他依赖、断电或进程被强制终止的情况。
如需退回旧版节点，请单独恢复此前的节点目录备份。

使用 W6A8 权重时，建议使用 ComfyUI 0.39.2 或更新的 0.40.x。两者配套的官方 `comfy-kitchen` 0.2.37 已适配 W6A8，可与独立的 `spark-h3-kitchen` 0.2.45 并存。

## 第一次使用

### 选择对应节点

- RTX 30 系：**MiniMax H3 Spark Attention (SM86)**。Linux 需自行构建后端。
- RTX 40 系：**MiniMax H3 Spark Attention (SM89)**。Windows 可直接使用预编译包，Linux 需自行构建后端。
- RTX 50 系及 RTX PRO Blackwell：**MiniMax H3 Spark Attention (SM120)**。

将对应节点接在 MiniMax-H3 模型加载器与 `BasicGuider` 或采样器之间：

```text
模型加载器 → MiniMax H3 Spark Attention → BasicGuider / 采样器
```

### 升级后检查工作流

先备份旧工作流，再用对应架构的示例确认模型能够正常加载。
节点默认使用 `reblock_layout=q_reuse_k`。选择 `independent-max` 时，Q 和 K 分别建树，
Kitchen 在原生 Top-K 选块前用同一原始位置的 Q/K 峰值修正块分数。若预算取整后已覆盖全部视频块，
节点会跳过修正。节点界面已隐藏 `tail_granularity` 和 `producer_chunk`。
`sparse_scope` 省略时默认为 `joint-video`。旧工作流已保存的三种范围均会保留，
旧值 `target` 对应 `target-video`，`ref+target` 对应 `joint-video`。
如果旧版已将工作流保存为 `joint-video`，要让参考视频保持精算，请手动选择 `target-video`。该选项在 Ref2VA 下开销较高，不建议常规使用。
请在保存工作流前核对设置。无需额外安装独立的 producer 动态库。

## 配合 KJNodes 降低显存占用

Spark Attention 可以配合 ComfyUI-KJNodes 提供的以下节点：

- `MiniMax H3 Low VRAM Attention`
- `MiniMax H3 Chunk FeedForward`

推荐的 MODEL 连接顺序为：

```text
模型加载器 → Low VRAM Attention → Chunk FeedForward → Spark Attention → 采样器
```

`Low VRAM Attention` 必须放在 Spark 前面。分块设置越小，通常越节省显存，但也可能增加执行开销。KJNodes 需要单独安装，不包含在 Spark-H3 安装包中。

## 常见问题

### 重启后没有看到 Spark 节点

依次检查：

1. 是否完全重启了 ComfyUI，而不只是刷新网页。
2. `install.py` 是否直接位于 `ComfyUI/custom_nodes/ComfyUI-Spark-H3/`。
3. 安装时是否使用了启动当前 ComfyUI 的 Python。
4. ComfyUI 启动终端中是否出现红色导入错误。

可以用同一个 Python 检查后端是否安装成功：

```bash
/path/to/ComfyUI/.venv/bin/python -m pip show spark-h3-kitchen
```

Windows 便携版可以运行：

```powershell
.\python_embeded\python.exe -m pip show spark-h3-kitchen
```

### 提示找不到匹配的 wheel

检查以下项目：

- ZIP 是否与 Linux 或 Windows 匹配。
- `sm86`、`sm89` 或 `sm120` 是否与 GPU 匹配。
- 文件名是否包含 `cu130`。
- ComfyUI 版本是否在 0.38.x–0.50.x 范围内。
- 安装命令是否使用了 ComfyUI 自己的 Python。

安装器会先检查 ZIP 内的 wheel，再查找匹配的 Release wheel。若不希望在找不到 wheel 时自动尝试源码构建，可添加：

```bash
/path/to/ComfyUI/.venv/bin/python \
  ComfyUI-Spark-H3/install.py --no-source-fallback
```

Windows 用户请把前面的 Python 路径替换为当前 ComfyUI 实际使用的解释器。

### 运行时报错或结果异常

若仅 `fidelity` 模式出现显存不足（OOM），而相同工作流的 `dense` 和 `speed` 模式均可运行，可尝试在**启动 ComfyUI 时**加入 `--disable-cuda-malloc`，作为临时规避办法；这是 ComfyUI 启动参数，不是 Spark 节点参数。

1. 将 `mode` 切换为 `dense`，确认原始工作流能够运行。
2. 先用随包提供的示例工作流和默认设置复现问题。
3. 如果使用 KJNodes，确认 `Low VRAM Attention` 位于 Spark 前面。
4. 查看 ComfyUI 启动终端中的完整报错，而不只看网页弹窗。

### 加速效果不明显

- 只比较同一工作流、同一输入和同一 GPU 的采样耗时。
- 模型加载、VAE 解码和视频编码不属于 Spark 采样加速范围。
- 检查运行日志，确认没有因为不支持的输入回退到 dense attention。
- 可以尝试 `mode=speed`，但应同时检查输出质量。
- 建议使用 ComfyUI 0.39.2 或更新的 0.40.x。

### 是否包含模型、LoRA 和第三方节点

不包含。MiniMax-H3 模型权重、LoRA 以及部分示例工作流需要的第三方节点必须另行下载。模型放置方式和示例工作流说明见 [ComfyUI 节点文档](README.md)。

## 高级用法

以下内容仅用于自动检测失败、特殊 wheel 标签、开发验证或本地适配。普通安装不需要这些参数。

### 通过脚本显式指定独立后端

安装器默认使用 0.2.45。若脚本需显式指定版本，以下命令与省略版本参数等效。

```bash
/path/to/ComfyUI/.venv/bin/python \
  ComfyUI-Spark-H3/install.py --kitchen-implementation 0.2.45
```

该选项只控制独立的 `spark-h3-kitchen`，宿主可继续使用对应 ComfyUI 所需的官方 `comfy-kitchen` 版本。

### 手动指定 wheel

```bash
/path/to/ComfyUI/.venv/bin/python ComfyUI-Spark-H3/install.py \
  --wheel /path/to/spark_h3_kitchen-0.2.45+spark.h3.sm120.cu130.4-cp312-abi3-linux_x86_64.whl
```

提供的 wheel 必须与操作系统、Python wheel tag、GPU 架构和选定的 Spark 独立实现一致。PyTorch CUDA 高于 13.0 时，安装器可直接选用 cu130 wheel。

### 在较新的 PyTorch 或 CUDA 环境中试用 cu130 wheel

安装包内已有对应架构和独立实现版本的 cu130 wheel 时，可以运行：

```bash
/path/to/ComfyUI/.venv/bin/python ComfyUI-Spark-H3/install.py
```

也可同时传入 `--wheel /path/to/spark_h3_kitchen-...cu130...whl`。安装器会核对 wheel 的操作系统、Python 标签、GPU 架构和独立实现版本，并在安装后同时检查原生 `spark_attn` 与 Kitchen INT8 attention；不会修改 PyTorch 或官方 `comfy-kitchen`。若包内没有匹配 wheel，安装器会尝试查找对应 Release wheel。安装成功只表示基本加载检查通过，完整工作流和性能仍需在该环境实测。

### CUDA 13.0 源码构建

Linux 下的 SM86 和 SM89 用户可以在 Registry 版节点目录中使用本机 CUDA 工具链构建 0.2.45。
Registry ZIP 的安装器位于压缩包根目录，手动解压时请将内容放入 `ComfyUI/custom_nodes/ComfyUI-Spark-H3/`。
在 `ComfyUI/custom_nodes/` 下执行以下命令。

```bash
/path/to/ComfyUI/.venv/bin/python \
  ComfyUI-Spark-H3/install.py --source
```

源码构建需要：

- Git、CMake 和 Ninja。
- 可用的 C++ 编译器。
- 与目标环境匹配的 `nvcc`。

CUDA 13.0 源码构建目标为：SM86 使用 `86`，SM89 使用 `89`，SM120 使用 `120f`。

## 发布包与后端身份说明

- 每个正式 ZIP 支持 ComfyUI 0.38.x–0.50.x。
- ZIP 文件名和包内 `spark_h3_build.json` 会记录目标平台。
- Linux 包只接受 `linux_x86_64` 或兼容的 manylinux wheel；Windows 包只接受 `win_amd64` wheel。
- 预编译后端版本为 `0.2.45+spark.h3.sm86.cu130.4`、`0.2.45+spark.h3.sm89.cu130.4` 或 `0.2.45+spark.h3.sm120.cu130.4`。
- 安装器会在安装后端前检查操作系统、GPU 架构、CUDA 版本和 wheel 平台，不同架构的后端不能混用。
