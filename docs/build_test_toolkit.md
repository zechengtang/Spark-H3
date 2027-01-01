# Spark-H3 Linux 与 Windows 编译和验证工具包

[生成器](../tools/build_spark_release_toolkit.py)从仓库制作独立工具包。每份工具包
对应一个操作系统和一个 GPU 架构。目标机器解压后即可编译、验证并打包，
无需克隆整个仓库。只想安装节点的用户请看[安装指南](../comfyui/INSTALL.zh-CN.md)。

## 1. 在仓库中生成工具包

在 Spark-H3 仓库根目录执行。示例使用项目的 Registry 发布者 ID，其他发布者
应换成自己的 ID。

```bash
python tools/build_spark_release_toolkit.py \
  --platform linux \
  --architecture sm120 \
  --publisher-id zechengtang
```

- `--platform` 可选 `linux` 或 `windows`（默认）。例如 Windows RTX 3090
  使用 `--platform windows --architecture sm86`。可选架构为 `sm86`、`sm89`、`sm120`。
- 默认生成 `dist/spark-release-toolkit-linux-sm120-cu130/` 和同名 ZIP。
  `--output` 指定目标目录。`--force` 会删除并重建已有目录。
- 可传入一个 `--wheel /path/to/wheel.whl`。生成器检查文件名中的实现版本、
  平台、架构和 CUDA 标签。目标机器仍需验证实际的二进制文件。

将整个工具包 ZIP 解压到目标机器，进入其中的同名目录。核对 `release.json`
中的节点版本、完整平台标签（如 `linux-x86_64`）、架构和 CUDA 标签。
更改节点源码、工作流、补丁或工具模板后须重新生成工具包。

## 2. 准备目标机器

| 步骤 | 环境 |
| --- | --- |
| 编译和验证 | 对应架构的 NVIDIA GPU、ComfyUI 的 Python、PyTorch 2.12.x（CUDA 13.0）、Triton 3.7.x（Windows 使用 `triton-windows`） |
| 从源码编译 | CUDA Toolkit 13.0、Git、上游源码及子模块的网络访问，Linux 使用 `g++`，Windows 使用 Visual Studio 2022 x64 开发者环境的 `cl` |
| wheel 审计 | `cuobjdump`。验证已有 wheel 可跳过编译，无需 `nvcc` |
| 完整视频验证 | 支持的 ComfyUI、`requests`、`websocket-client`、`ffprobe`、支持 `drawtext` 和 `libx264` 的 `ffmpeg`，以及[工具包 README](../tools/spark_release_toolkit/README.md) 中的模型 |

预检会检查规划源码哈希、关键模块的 Triton 导入、GPU 架构和 Triton JIT。
编译时还核对 PyTorch 识别的 CUDA Toolkit 与 `PATH` 中的 `nvcc`，
并固定使用 13.0 工具链。`nvidia-smi` 显示的驱动支持上限可以高于 13.0。

工具包 `full` 模式读取 `comfyui_version.py`，接受 0.38.x–0.40.x 和 0.42.x–0.48.x。
`audit` 模式只核验 wheel。0.2.2 工具包只接受独立的 `spark-h3-kitchen` 0.2.45，
构建后缀为 `.4`。宿主继续使用 ComfyUI 自带的 `comfy-kitchen`。
审计会检查双锚点、`exact_mask` 和原生
`diag_max` 接口。它先在 50% 预算下切换两组互补的精算掩码，再用 25% 预算从四个块中选一个。
后一项测试将 K 的排列循环移动一个块，要求峰值修正改变均值路由的输出，并与指定
`exact_mask` 的参考输出完全一致。`.3` 及更早的构建缺少原生 `diag_max`，升级时请重新构建匹配的 wheel。

## 3. 编译与验证

以下命令使用同一个 ComfyUI Python。已有匹配 wheel 时，可把它放入
`wheelhouse/` 并略过编译。请确保目录中仅有一个匹配的 Spark wheel。
`full` 已包含 `audit`，无需重复运行。
只检查 wheel 时将模式改为 `audit`。Windows 在两种模式下都需传入 `-ComfyUIRoot`。

### Linux

```bash
./build.sh --python /path/to/comfyui/bin/python
./validate.sh --python /path/to/comfyui/bin/python \
  --comfyui-root /path/to/ComfyUI --mode full
/path/to/comfyui/bin/python bundle.py
```

### Windows

在 Visual Studio x64 开发者 PowerShell 中运行。

```powershell
.\build.ps1 -Python C:\path\to\python.exe
.\validate.ps1 -Python C:\path\to\python.exe -ComfyUIRoot C:\path\to\ComfyUI -Mode full
& C:\path\to\python.exe .\bundle.py
```

### 参数与测速口径

| Linux | Windows | 用途 |
| --- | --- | --- |
| `--kitchen-implementation` | `-KitchenImplementation` | 编译和验证均使用 0.2.45，可省略。编译命令兼容旧参数值 `all`，仍只构建 0.2.45 |
| `--steps` | `-Steps` | 同时修改采样器和 Spark 节点步数，默认 8 |
| `--lora-name` | `-LoraName` | 选择 `models/loras/` 中的 `.safetensors` 文件名 |
| `--results` | `-Results` | 指定结果目录，默认 `results-full/` 或 `results-audit/` |
| `--port` | `-Port` | ComfyUI 测试端口，默认 8628 |

`audit` 检查 `wheelhouse/` 中 Spark wheel 的平台、cubin 架构、原生符号和
`spark_attn` 执行结果。

`full` 默认使用 LightX2V v1.0 768p 8-step LoRA 和 VDN selected prompt 06。
三组测试共用一个 ComfyUI 进程，默认启动参数为 `--reserve-vram 1.5`，
可通过 `SPARK_EXTRA_COMFY_ARGS` 替换。每组正式测速前有一次同尺寸短预热。

| 8 步测试 | Dense | Fidelity | Speed |
| --- | --- | --- | --- |
| 不计时的短预热步数 | 1 | 3 | 1 |
| 正式采样中的 `warmup_steps` | 0 | 2 | 0 |

Fidelity 正式采样的 dense 步数按总步数的 20% 向上取整，例如 4 步时为 1。
比较加速比时保持步数和 LoRA 一致。控制台的 `SPEEDUP_VS_DENSE` 和
`speedup_report.json` 使用正式采样器耗时。`summary.json` 中的
`comparison_video` 记录 `outputs/dense_fidelity_speed_side_by_side.mp4`
的路径、SHA-256 和媒体属性，画面从左至右为 Dense、Fidelity、Speed。

## 4. 核对报告与发行包

`bundle.py` 优先读取 `results-full/wheel-validation.json`，该文件不存在时
读取 `results-audit/wheel-validation.json`。使用自定义结果目录或需明确
选择某次审计时，传入 `--audit-report`。例如在 Windows 上可执行以下命令。

```powershell
.\validate.ps1 -Python C:\path\to\python.exe -ComfyUIRoot C:\path\to\ComfyUI -Mode full -Steps 8 -LoraName minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors -Results .\results-full-8step
& C:\path\to\python.exe .\bundle.py --audit-report .\results-full-8step\wheel-validation.json
```

打包器要求审计通过，且 wheel 的平台、架构、文件名及 SHA-256 与报告一致。
它只检查 wheel 审计结果，完整视频测试的结果需另行确认。默认生成
`release/ComfyUI-Spark-H3-<linux或windows>-<架构>-cu130.zip` 及同名 JSON 校验报告。
这是供用户安装的 ZIP，不含工具包的验证入口。

用于 [Registry 后端下载](comfy_registry_release.md) 的 GitHub Release 资产还需带版本号和
完整平台标签。按 `release.json` 中的实际信息使用 `--output` 指定文件名。
例如 0.2.2 的 Linux SM120 工具包可在验证后运行以下命令。

```bash
/path/to/comfyui/bin/python bundle.py \
  --output release/ComfyUI-Spark-H3-0.2.2-linux-x86_64-sm120-cu130.zip
```

在仓库根目录运行 `python -m pytest -q tests/test_spark_release_toolkit.py`
可检查生成器、平台选择和归档组装。实际 CUDA 编译和 GPU 推理须在目标机器验证。
