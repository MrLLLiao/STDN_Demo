param([string]$Python)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Python) {
    if ($env:CONDA_DEFAULT_ENV -ne 'llm313' -or -not $env:CONDA_PREFIX) {
        throw '请先 conda activate llm313，或以 -Python 指定 llm313 的 python.exe。'
    }
    $Python = Join-Path $env:CONDA_PREFIX 'python.exe'
}
$projectPython = (Resolve-Path -LiteralPath $Python).Path
& $projectPython -c 'import sys;from pathlib import Path;assert sys.prefix==sys.base_prefix and Path(sys.prefix).name.lower()=="llm313" and sys.version_info[:2]==(3,13) and sys.maxsize>2**32'
if ($LASTEXITCODE -ne 0) {throw '需要 llm313 的 Windows x64 Python 3.13，不使用 .venv。'}
$prefix = (Split-Path -Parent $projectPython)
& $projectPython -c 'import sys, torch, numpy, pandas, scipy, sklearn, tqdm, networkx; assert sys.version_info[:2] == (3, 13) and sys.maxsize > 2**32; assert torch.cuda.is_available()'
if ($LASTEXITCODE -ne 0) { throw '项目环境缺少已启用 CUDA 的 PyTorch 或科学计算依赖。' }

& $projectPython -c 'from importlib.metadata import version; assert version("torch-geometric")=="2.8.1"' 2>$null
if ($LASTEXITCODE -ne 0) {
    & $projectPython -m pip install --disable-pip-version-check 'torch-geometric==2.8.1'
    if ($LASTEXITCODE -ne 0) { throw '安装 PyTorch Geometric 失败。' }
}

# 使用 conda-forge 的 Windows/Python 3.13 构建，仅在缺少 fastdtw 时解包到 llm313。
& $projectPython -c 'from importlib.metadata import version; assert version("fastdtw")=="0.3.4"' 2>$null
if ($LASTEXITCODE -ne 0) {
    $fastDtwPackage = 'fastdtw-0.3.4-py313h481bd34_5.conda'
    $fastDtwSha256 = 'A7C8890B3E2987457A7B8EA096CF47BDE59A8353A53B9C641F05AFD4917854CC'
    $cache = New-Item -ItemType Directory -Path (Join-Path $root 'artifacts/setup/fastdtw-conda') -Force
    $archive = Join-Path $cache.FullName 'fastdtw.conda'
    if (-not (Test-Path -LiteralPath $archive) -or (Get-FileHash -LiteralPath $archive).Hash -ne $fastDtwSha256) {
        Invoke-WebRequest -Uri "https://conda.anaconda.org/conda-forge/win-64/$fastDtwPackage" -OutFile $archive -TimeoutSec 60
    }
    if ((Get-FileHash -LiteralPath $archive).Hash -ne $fastDtwSha256) { throw 'fastdtw 安装包校验失败。' }

    & tar.exe -xf $archive -C $cache.FullName
    if ($LASTEXITCODE -ne 0) { throw '解包 fastdtw 安装包失败。' }
    $packageData = Join-Path $cache.FullName 'pkg-fastdtw-0.3.4-py313h481bd34_5.tar.zst'
    & tar.exe -xf $packageData -C $prefix Lib/site-packages info/licenses/LICENSE0.txt
    if ($LASTEXITCODE -ne 0) { throw '解包 fastdtw 运行文件失败，请检查 tar 的 Zstandard 支持。' }

}

& $projectPython -c 'from fastdtw import fastdtw; from torch_geometric.nn import GCNConv; assert fastdtw([0, 1], [0, 1])[0] == 0'
if ($LASTEXITCODE -ne 0) { throw 'STDN 附加依赖检查失败。' }
& $projectPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Python 依赖一致性检查失败。' }
