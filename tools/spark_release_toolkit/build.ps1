param(
    [Parameter(Mandatory = $true)] [string] $Python,
    [ValidateSet("all", "0.2.45")]
    [string] $KitchenImplementation = "0.2.45"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$kit = $PSScriptRoot
$identity = Get-Content (Join-Path $kit "release.json") -Raw -Encoding UTF8 | ConvertFrom-Json
$wheelhouse = Join-Path $kit "wheelhouse"
$Python = (Resolve-Path $Python).Path
foreach ($tool in @("git", "nvcc", "cl")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "$tool is missing from PATH; use a VS x64 developer shell with CUDA Toolkit"
    }
}
& $Python (Join-Path $kit "preflight.py") --report (Join-Path $kit "build-preflight.json") --require-build-toolkit
if ($LASTEXITCODE -ne 0) { throw "Triton/GPU/CUDA 13.0 Toolkit preflight failed" }
$buildToolkit = Get-Content (Join-Path $kit "build-preflight.json") -Raw -Encoding UTF8 | ConvertFrom-Json
$env:CUDA_HOME = $buildToolkit.build_toolkit.toolkit_root
$env:CUDA_PATH = $buildToolkit.build_toolkit.toolkit_root
$env:CUDAToolkit_ROOT = $buildToolkit.build_toolkit.toolkit_root
$env:CUDA_TOOLKIT_ROOT_DIR = $buildToolkit.build_toolkit.toolkit_root
$env:CUDACXX = $buildToolkit.build_toolkit.compiler
$env:CMAKE_CUDA_COMPILER = $buildToolkit.build_toolkit.compiler
$env:CUDA_NVCC_EXECUTABLE = $buildToolkit.build_toolkit.compiler
New-Item -ItemType Directory -Force -Path $wheelhouse | Out-Null
if ($KitchenImplementation -eq "all") { $KitchenImplementation = "0.2.45" }
& $Python (Join-Path $kit "ComfyUI-Spark-H3\kernel_builder.py") `
    --python $Python --output-dir $wheelhouse --kitchen-implementation $KitchenImplementation `
    --architecture $identity.architecture --cuda-tag $identity.cuda_tag
if ($LASTEXITCODE -ne 0) { throw "wheel build failed for spark-h3-kitchen $KitchenImplementation" }
$pattern = "spark_h3_kitchen-$KitchenImplementation+spark.h3.$($identity.architecture).$($identity.cuda_tag).4-*-win_amd64.whl"
$wheels = @(Get-ChildItem $wheelhouse -Filter $pattern)
if ($wheels.Count -ne 1) { throw "expected one Windows wheel for $KitchenImplementation; found $($wheels.Count)" }
$hash = (Get-FileHash $wheels[0].FullName -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Host "BUILT $($wheels[0].FullName) SHA256=$hash"
