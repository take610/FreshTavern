<#
.SYNOPSIS
  Set up TavernGym reinforcement learning on a Windows PC with an NVIDIA GPU, with uv.

.DESCRIPTION
  From the repository root, in PowerShell:

      powershell -ExecutionPolicy Bypass -File tools\setup_windows_gpu.ps1

  1. Checks uv, the Rust toolchain and the NVIDIA driver (nvidia-smi).
  2. Installs the Python of .python-version with uv (uv python install) and creates the
     virtual environment .venv with it.
  3. Installs a CUDA build of PyTorch: uv chooses the CUDA variant from the driver
     (--torch-backend auto); if that PyTorch cannot see the GPU, other variants are tried.
  4. Builds and installs TavernGym (uv pip install -e ".[rl,test]"; the Rust engine is compiled).
  5. Runs `python -m taverngym.rl device`, which fails unless PyTorch sees the GPU.

  Nothing is installed outside uv's own Python directory and .venv. uv, Rust and the Visual
  Studio C++ build tools must be installed first; the script says how when they are missing.

.PARAMETER Python
  The Python version for uv. Default: the version in .python-version.

.PARAMETER Cuda
  A PyTorch CUDA variant such as cu130 or cu128, instead of letting uv choose from the driver.

.PARAMETER Venv
  Directory of the virtual environment. Default: .venv

.PARAMETER SkipBuild
  Only install PyTorch (the engine is already built in this environment).
#>
param(
    [string]$Python = "",
    [string]$Cuda = "",
    [string]$Venv = ".venv",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

# Fallback PyTorch CUDA variants, newest first, tried when uv's choice does not see the GPU.
$Variants = @("cu132", "cu130", "cu129", "cu128", "cu126")

function Fail($msg) {
    Write-Host "ERROR: $msg" -ForegroundColor Red
    exit 1
}

function Step($msg) {
    Write-Host ""
    Write-Host "==> $msg" -ForegroundColor Cyan
}

function Run {
    # A native command; stop with its command line when it fails.
    $exe, $rest = $args
    & $exe @rest
    if ($LASTEXITCODE -ne 0) { Fail "'$($args -join ' ')' failed (exit $LASTEXITCODE)." }
}

if (-not (Test-Path "pyproject.toml") -or -not (Test-Path "crates\taverngym-py")) {
    Fail "run this from the repository root (the folder with pyproject.toml)."
}

# --- 1. Prerequisites ------------------------------------------------------------------
Step "Checking prerequisites"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Fail ("uv not found. Install it, then reopen PowerShell:`n" +
          "  winget install astral-sh.uv`n" +
          "  (or: powershell -ExecutionPolicy ByPass -c `"irm https://astral.sh/uv/install.ps1 | iex`")")
}
Write-Host (& uv --version)

if (-not $SkipBuild) {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        Fail ("Rust not found. Install it, then reopen PowerShell:`n" +
              "  winget install Rustlang.Rustup`n" +
              "  winget install Microsoft.VisualStudio.2022.BuildTools --override `"--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended`"")
    }
    Write-Host (& cargo --version)
}

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $gpu = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader) -join "; "
    Write-Host "GPU: $gpu"
} else {
    Fail "nvidia-smi not found: install the NVIDIA driver for your GPU (https://www.nvidia.com/drivers)."
}

# --- 2. Python and the virtual environment ----------------------------------------------
if (-not $Python) {
    if (Test-Path ".python-version") { $Python = (Get-Content ".python-version" -TotalCount 1).Trim() }
    else { $Python = "3.12" }
}
Step "Python $Python and $Venv (uv)"
Run uv python install $Python
$vpy = Join-Path $Venv "Scripts\python.exe"
if (Test-Path $vpy) {
    $have = & $vpy -c "import sys; print('%d.%d' % sys.version_info[:2])"
    if ($have -ne $Python) {
        Write-Host "$Venv has Python $have; recreating it with $Python"
        Run uv venv --python $Python --clear $Venv
    } else {
        Write-Host "$Venv already has Python $have"
    }
} else {
    Run uv venv --python $Python $Venv
}
$vpy = (Resolve-Path $vpy).Path
Write-Host "Using $vpy"

function Torch-Sees-Gpu {
    $ErrorActionPreference = "Continue"
    $ok = & $vpy -c "import torch; print(torch.version.cuda is not None and torch.cuda.is_available())" 2>$null
    return ($LASTEXITCODE -eq 0 -and "$ok".Trim() -eq "True")
}

# --- 3. PyTorch with CUDA ---------------------------------------------------------------
Step "PyTorch (CUDA build)"
if ($Cuda) { $backends = @($Cuda) } else { $backends = @("auto") + $Variants }
$installed = $false
foreach ($b in $backends) {
    Write-Host "uv pip install torch --torch-backend $b"
    & uv pip install --python $vpy --reinstall-package torch torch --torch-backend $b
    if ($LASTEXITCODE -eq 0 -and (Torch-Sees-Gpu)) {
        $installed = $true
        Write-Host "PyTorch sees the GPU (backend $b)"
        break
    }
    Write-Host "backend ${b}: no PyTorch that sees the GPU; trying the next one."
}
if (-not $installed) {
    Fail ("could not install a CUDA build of PyTorch that sees the GPU. Check that nvidia-smi " +
          "works, update the driver, or pick a variant at https://pytorch.org/get-started/locally/ " +
          "and rerun with -Cuda <variant>.")
}

# --- 4. TavernGym -----------------------------------------------------------------------
if (-not $SkipBuild) {
    Step "Building TavernGym (Rust engine, release mode; a few minutes the first time)"
    # torch is already satisfied, so uv keeps the CUDA build instead of PyPI's CPU wheel.
    Run uv pip install --python $vpy -e ".[rl,test]"
    if (-not (Torch-Sees-Gpu)) { Fail "installing TavernGym replaced the CUDA build of PyTorch." }
}

# --- 5. Check ---------------------------------------------------------------------------
Step "Checking the GPU from TavernGym"
& $vpy -m taverngym.rl device
if ($LASTEXITCODE -ne 0) { Fail "PyTorch does not see the GPU." }

Write-Host ""
Write-Host "Ready. Next:" -ForegroundColor Green
Write-Host "  $Venv\Scripts\Activate.ps1"
Write-Host "  python -m taverngym.rl bench            # choose --games and --env-threads"
Write-Host "See docs/RL.md, 'Long runs on a GPU'. Use 'uv run --no-sync' rather than 'uv run' or"
Write-Host "'uv sync' here: a sync would replace the CUDA PyTorch with PyPI's CPU build."
