<#
.SYNOPSIS
  Set up TavernGym reinforcement learning on a Windows PC with an NVIDIA GPU.

.DESCRIPTION
  From the repository root, in PowerShell:

      powershell -ExecutionPolicy Bypass -File tools\setup_windows_gpu.ps1

  1. Checks Python (3.10 or newer), the Rust toolchain and the NVIDIA driver (nvidia-smi).
  2. Creates a virtual environment (.venv by default).
  3. Installs a CUDA build of PyTorch from download.pytorch.org: the newest CUDA variant that
     the driver supports, trying older ones if pip cannot find a wheel for this Python.
  4. Builds and installs TavernGym (pip install -e ".[rl,test]"; the Rust engine is compiled).
  5. Runs `python -m taverngym.rl device`, which fails unless PyTorch sees the GPU.

  It installs nothing outside the virtual environment. Rust and the Visual Studio C++ build
  tools must be installed first; the script says how when they are missing.

.PARAMETER Venv
  Directory of the virtual environment. Default: .venv

.PARAMETER Cuda
  A PyTorch CUDA variant such as cu130 or cu128, instead of choosing from the driver.

.PARAMETER Python
  The Python launcher command. Default: py -3 when the launcher exists, else python.

.PARAMETER SkipBuild
  Only install PyTorch (the engine is already built in this environment).
#>
param(
    [string]$Venv = ".venv",
    [string]$Cuda = "",
    [string]$Python = "",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

# PyTorch's CUDA variants, newest first. A variant needs a driver that supports its CUDA
# version (nvidia-smi prints the newest CUDA version the driver supports).
$Variants = @(
    @{ Tag = "cu132"; Version = [version]"13.2" },
    @{ Tag = "cu130"; Version = [version]"13.0" },
    @{ Tag = "cu129"; Version = [version]"12.9" },
    @{ Tag = "cu128"; Version = [version]"12.8" },
    @{ Tag = "cu126"; Version = [version]"12.6" }
)

function Fail($msg) {
    Write-Host "ERROR: $msg" -ForegroundColor Red
    exit 1
}

function Step($msg) {
    Write-Host ""
    Write-Host "==> $msg" -ForegroundColor Cyan
}

if (-not (Test-Path "pyproject.toml") -or -not (Test-Path "crates\taverngym-py")) {
    Fail "run this from the repository root (the folder with pyproject.toml)."
}

# --- 1. Prerequisites ------------------------------------------------------------------
Step "Checking prerequisites"

if (-not $Python) {
    if (Get-Command py -ErrorAction SilentlyContinue) { $Python = "py -3" } else { $Python = "python" }
}
$pyParts = $Python.Split(" ")
$pyExe = $pyParts[0]
$pyArgs = @($pyParts | Select-Object -Skip 1)
try {
    $pyVersion = & $pyExe @pyArgs -c "import sys; print('%d.%d' % sys.version_info[:2])"
} catch {
    Fail "Python not found. Install Python 3.10+ (winget install Python.Python.3.12) and reopen PowerShell."
}
if ([version]$pyVersion -lt [version]"3.10") { Fail "Python $pyVersion is too old; 3.10 or newer is needed." }
Write-Host "Python $pyVersion ($Python)"

if (-not $SkipBuild) {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        Fail ("Rust not found. Install it, then reopen PowerShell:`n" +
              "  winget install Rustlang.Rustup`n" +
              "  winget install Microsoft.VisualStudio.2022.BuildTools --override `"--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended`"")
    }
    Write-Host (& cargo --version)
}

$driverCuda = $null
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $smi = (& nvidia-smi) -join "`n"
    if ($smi -match "CUDA Version:\s*([0-9]+\.[0-9]+)") { $driverCuda = [version]$Matches[1] }
    $gpu = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader) -join "; "
    Write-Host "GPU: $gpu"
    Write-Host "Driver supports CUDA up to $driverCuda"
} else {
    Fail "nvidia-smi not found: install the NVIDIA driver for your GPU (https://www.nvidia.com/drivers)."
}

# --- 2. Virtual environment -------------------------------------------------------------
Step "Virtual environment $Venv"
if (-not (Test-Path "$Venv\Scripts\python.exe")) {
    & $pyExe @pyArgs -m venv $Venv
}
$vpy = (Resolve-Path "$Venv\Scripts\python.exe").Path
& $vpy -m pip install --upgrade pip | Out-Null
Write-Host "Using $vpy"

# --- 3. PyTorch with CUDA ---------------------------------------------------------------
Step "PyTorch (CUDA build)"
if ($Cuda) {
    $candidates = @($Cuda)
} else {
    $candidates = @($Variants | Where-Object { $_.Version -le $driverCuda } | ForEach-Object { $_.Tag })
    if ($candidates.Count -eq 0) {
        Fail "the driver supports CUDA $driverCuda only; update the NVIDIA driver."
    }
}
$installed = $false
foreach ($tag in $candidates) {
    Write-Host "Trying https://download.pytorch.org/whl/$tag ..."
    & $vpy -m pip install --upgrade torch --index-url "https://download.pytorch.org/whl/$tag"
    if ($LASTEXITCODE -eq 0) {
        $cudaOk = & $vpy -c "import torch; print(torch.version.cuda is not None and torch.cuda.is_available())"
        if ($cudaOk -eq "True") { $installed = $true; Write-Host "Installed torch for $tag"; break }
        Write-Host "torch for $tag installed but does not see the GPU; trying an older variant."
    }
}
if (-not $installed) {
    Fail ("could not install a CUDA build of PyTorch that sees the GPU. Pick the command for " +
          "Windows / Pip / CUDA at https://pytorch.org/get-started/locally/ and rerun with -Cuda <variant>.")
}

# --- 4. TavernGym -----------------------------------------------------------------------
if (-not $SkipBuild) {
    Step "Building TavernGym (Rust engine, release mode; a few minutes the first time)"
    # torch is already satisfied, so pip keeps the CUDA build instead of PyPI's.
    & $vpy -m pip install -e ".[rl,test]"
    if ($LASTEXITCODE -ne 0) { Fail "the TavernGym build failed (see the output above)." }
}

# --- 5. Check ---------------------------------------------------------------------------
Step "Checking the GPU from TavernGym"
& $vpy -m taverngym.rl device
if ($LASTEXITCODE -ne 0) { Fail "PyTorch does not see the GPU." }

Write-Host ""
Write-Host "Ready. Next:" -ForegroundColor Green
Write-Host "  $Venv\Scripts\Activate.ps1"
Write-Host "  python -m taverngym.rl bench            # choose --games and --env-threads"
Write-Host "  (see docs/RL.md, 'Long runs on a GPU')"
