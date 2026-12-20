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
  The Python to use: a path to python.exe, or a command such as "py -3.12". Default: the
  newest of 3.13 to 3.10 from the py launcher, else python or python3 on PATH.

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

# Find a Python 3.10+. Each candidate is run and must print its version: the Microsoft Store
# alias (WindowsApps\python.exe) and a py launcher without any Python installed print nothing
# useful, so they are skipped rather than taken.
function Probe-Python($exe, $prefix) {
    $ErrorActionPreference = "Continue"  # a launcher's error on stderr is a result, not a stop
    try {
        $out = & $exe @prefix -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>&1
    } catch {
        return $null
    }
    $text = ($out | Out-String).Trim()
    if ($LASTEXITCODE -eq 0 -and $text -match '^\d+\.\d+$') { return $text }
    Write-Host "  $("$exe $($prefix -join ' ')".Trim()): $(if ($text) { $text } else { "no output (exit $LASTEXITCODE)" })"
    return $null
}

$candidates = @()
if ($Python) {
    if (Test-Path $Python) {
        $candidates += , @((Resolve-Path $Python).Path, @())
    } else {
        $parts = $Python.Split(" ")
        $candidates += , @($parts[0], @($parts | Select-Object -Skip 1))
    }
} else {
    foreach ($v in @("3.13", "3.12", "3.11", "3.10", "3.14")) { $candidates += , @("py", @("-$v")) }
    $candidates += , @("py", @("-3"))
    $candidates += , @("python", @())
    $candidates += , @("python3", @())
}
$pyExe, $pyArgs, $pyVersion = $null, @(), $null
Write-Host "Looking for Python 3.10 or newer:"
foreach ($c in $candidates) {
    $exe, $prefix = $c[0], @($c[1])
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
    $v = Probe-Python $exe $prefix
    if ($v -and [version]$v -ge [version]"3.10") { $pyExe, $pyArgs, $pyVersion = $exe, $prefix, $v; break }
    if ($v) { Write-Host "  $("$exe $($prefix -join ' ')".Trim()): Python $v is too old" }
}
if (-not $pyExe) {
    Fail ("no Python 3.10 or newer found. Install one (winget install Python.Python.3.12, or " +
          "https://www.python.org/downloads/ with 'Add python.exe to PATH'), reopen PowerShell " +
          "and run this again; or pass its path: -Python C:\path\to\python.exe")
}
$Python = "$pyExe $($pyArgs -join ' ')".Trim()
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
