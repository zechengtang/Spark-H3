# Spark-H3 ComfyUI 中文安装指南

本文介绍当前源码构建的安装包。它使用后缀为 `.2` 的独立后端，支持 `sep-video`。
已发布的 [v0.2.1](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.1) 使用旧版 wheel。
使用该版本时请保留随包提供的安装器，参考[对应版本的安装指南](https://github.com/zechengtang/Spark-H3/blob/comfyui-v0.2.1/comfyui/INSTALL.zh-CN.md)。

## 支持范围

- ComfyUI 0.38.x–0.40.x 或 0.42.x–0.48.x，且已包含原生 MiniMax-H3 支持。
- Linux 或 Windows x86_64。
- Python 3.12+、支持 CUDA 的 PyTorch（`torch.version.cuda >= 13.0`），以及支持 CUDA BF16 的 NVIDIA GPU。安装器不检查 PyTorch 版本号。
- SM86：GeForce RTX 30 系。
- SM89：GeForce RTX 40 系。
- SM120：GeForce RTX 50 系及 RTX PRO 5000/6000 Blackwell。

安装包**不包含** ComfyUI、MiniMax-H3 模型权重、LoRA 或第三方工作流节点。

当前源码支持 `spark-h3-kitchen` 0.2.37 和 0.2.45。独立后端使用
`spark_h3_kitchen` 命名空间，与 ComfyUI 官方的 `comfy-kitchen` 并存。
安装器只接受后缀为 `.2` 的新构建，并核验 `query_anchors`、`reference_blocks`
及原生 `SPARK_SEP_VIDEO_ABI` 支持。旧版 `.1` wheel 需要更换。实际包含的 wheel 以 ZIP 内的
`spark_h3_build.json` 和 `wheelhouse/` 为准。

通过 Comfy Registry 安装时，Registry 包不附带 wheel。ComfyUI Manager 会执行
包内的 `install.py`，由安装器依据独立实现版本、系统、GPU 架构和 CUDA 版本，
从 `spark_h3_build.json` 指定的 GitHub Release 平台 ZIP 中提取
匹配的 Kitchen wheel。此方式安装时需要访问 GitHub Releases；离线环境可手动
运行 `install.py --offline --wheel /path/to/匹配的.whl`。旧版覆盖用户另见下方的离线迁移说明。

## 快速安装

### 1. 选择正确的 ZIP

请同时按照操作系统和 GPU 架构选择安装包：

| GPU | 架构 | 平台 | 安装包文件名示例 |
| --- | --- | --- | --- |
| GeForce RTX 30 系 | SM86 | Linux | `ComfyUI-Spark-H3-<version>-linux-x86_64-sm86-cu130.zip` |
| GeForce RTX 40 系 | SM89 | Linux | `ComfyUI-Spark-H3-<version>-linux-x86_64-sm89-cu130.zip` |
| GeForce RTX 50 系、RTX PRO 5000/6000 Blackwell | SM120 | Linux | `ComfyUI-Spark-H3-<version>-linux-x86_64-sm120-cu130.zip` |
| GeForce RTX 30 系 | SM86 | Windows | `ComfyUI-Spark-H3-<version>-windows-x86_64-sm86-cu130.zip` |
| GeForce RTX 40 系 | SM89 | Windows | `ComfyUI-Spark-H3-<version>-windows-x86_64-sm89-cu130.zip` |
| GeForce RTX 50 系、RTX PRO 5000/6000 Blackwell | SM120 | Windows | `ComfyUI-Spark-H3-<version>-windows-x86_64-sm120-cu130.zip` |

正式发布安装时，文件名中的以下部分必须与本机环境一致：

- `linux` 或 `windows`：操作系统。
- `sm86`、`sm89` 或 `sm120`：GPU 架构。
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

当宿主的官方 `comfy-kitchen` 版本为 0.2.45 或更高时，安装器优先选择独立的 0.2.45。
其余情况默认选 0.2.37。自动重装时会保留已安装且兼容的 0.2.45。
自动选择时，若本地或发布包中只有匹配的 0.2.37 wheel，
安装器可回退到 0.2.37。显式指定版本时不会自动切换到其他版本。

### 老版本升级与离线迁移

升级前完全关闭 ComfyUI，把原节点目录备份到 `custom_nodes` 之外。建议解压到空目录。
如果已覆盖解压，新安装器会保留并忽略能识别的旧 Spark wheel，只从当前清单中选择内置包。
新版 ZIP 会校验清单中的 SHA-256。缺件、摘要不符或出现不认识的 wheel 时，请重新解压到空目录。

- 已有官方 `comfy-kitchen` 的用户直接运行安装命令即可。安装器保留官方包，只在需要时更新独立后端。
- 使用 v0.1.5 或更早版本、且 `comfy-kitchen` 版本带有 `+spark.h3.` 的用户，安装器会先验证独立后端，再从所配置的包索引恢复同一基础版本的官方包。恢复后还会检查官方包导入并复验独立后端。如果同时升级 ComfyUI，先按目标 ComfyUI 的依赖清单配置环境。
- 离线时请预装 `packaging>=24`，使用带匹配后端的 ZIP 或另加 `--wheel`。只有旧版覆盖用户需要额外准备可信的官方 wheel，放在节点的 `wheelhouse` 之外。下例适用于原包版本为 `0.2.36+spark.h3.…` 的 Linux 用户。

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

使用 W6A8 权重时，建议使用 ComfyUI 0.39.2 或更新的 0.40.x。两者配套的 comfy-kitchen 0.2.37 已适配 W6A8。

## 第一次使用

### 选择对应节点

- RTX 30 系：**MiniMax H3 Spark Attention (SM86)**。
- RTX 40 系：**MiniMax H3 Spark Attention (SM89)**。
- RTX 50 系及 RTX PRO Blackwell：**MiniMax H3 Spark Attention (SM120)**。

将对应节点接在 MiniMax-H3 模型加载器与 `BasicGuider` 或采样器之间：

```text
模型加载器 → MiniMax H3 Spark Attention → BasicGuider / 采样器
```

### 升级后检查工作流

先备份旧工作流，再用对应架构的示例确认模型能够正常加载。
当前源码新增 `sep-video`，会把旧工作流中的 `target-video` 迁移为 `joint-video`。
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
- ComfyUI 是否为 0.38.x–0.40.x 或 0.42.x–0.48.x 的受支持版本。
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

### 手动指定独立实现

如需固定使用独立的 0.2.45 实现，可执行以下命令。

```bash
/path/to/ComfyUI/.venv/bin/python \
  ComfyUI-Spark-H3/install.py --kitchen-implementation 0.2.45
```

该选项表示从对应上游源码基线构建或选择独立的 `spark-h3-kitchen`，不表示目标环境
必须安装相同版本的官方 `comfy-kitchen`，也不会修改官方包。

### 手动指定 wheel

```bash
/path/to/ComfyUI/.venv/bin/python ComfyUI-Spark-H3/install.py \
  --kitchen-implementation 0.2.37 \
  --wheel /path/to/spark_h3_kitchen-0.2.37+spark.h3.sm89.cu130.2-<wheel-tag>.whl
```

提供的 wheel 必须与操作系统、Python wheel tag、GPU 架构和选定的 Spark 独立实现一致。PyTorch CUDA 高于 13.0 时，安装器可直接选用 cu130 wheel。

### 在较新的 PyTorch 或 CUDA 环境中试用 cu130 wheel

安装包内已有对应架构和独立实现版本的 cu130 wheel 时，可以运行：

```bash
/path/to/ComfyUI/.venv/bin/python ComfyUI-Spark-H3/install.py
```

也可同时传入 `--wheel /path/to/spark_h3_kitchen-...cu130...whl`。安装器会核对 wheel 的操作系统、Python 标签、GPU 架构和独立实现版本，并在安装后同时检查原生 `spark_attn` 与 Kitchen INT8 attention；不会修改 PyTorch 或官方 `comfy-kitchen`。若包内没有匹配 wheel，安装器会尝试查找对应 Release wheel。安装成功只表示基本加载检查通过，完整工作流和性能仍需在该环境实测。

### CUDA 13.0 源码构建

预编译 wheel 不适用于当前 Python wheel tag 时，可以显式从源码构建：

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

- 每个正式 ZIP 同时支持 ComfyUI 0.38.x–0.40.x 和 0.42.x–0.48.x。
- ZIP 文件名和包内 `spark_h3_build.json` 会记录目标平台。
- Linux 包只接受 `linux_x86_64` 或兼容的 manylinux wheel；Windows 包只接受 `win_amd64` wheel。
- 正式后端身份分别为 `+spark.h3.sm86.cu130.2`、`+spark.h3.sm89.cu130.2` 和 `+spark.h3.sm120.cu130.2`。
- 安装器会在安装后端前检查操作系统、GPU 架构、CUDA 版本和 wheel 平台，不同架构的后端不能混用。
