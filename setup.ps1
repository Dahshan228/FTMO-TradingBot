<#
.SYNOPSIS
    One-shot Windows setup for the FTMO multi-bot trading system.

.DESCRIPTION
    Creates a Python virtual environment in .venv, installs all dependencies
    (including the Windows-only MetaTrader5 SDK), scaffolds .env from
    .env.example if missing, and runs the preflight check.

    Re-runnable. Skips work that's already done.

.PARAMETER Force
    Delete and recreate the venv from scratch.

.PARAMETER SkipPreflight
    Skip the preflight check at the end of setup.

.EXAMPLE
    .\setup.ps1
    Standard setup. Reuses an existing .venv if present.

.EXAMPLE
    .\setup.ps1 -Force
    Wipes .venv and reinstalls everything from scratch.

.NOTES
    Requires Python 3.11+ (uses the `python` command or the `py` launcher).
    Live trading also requires the MetaTrader 5 terminal installed and logged
    into the FTMO account, with "Algo Trading" enabled.

    If PowerShell blocks the script with an execution-policy error, run:
        Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
    or invoke it as:
        powershell.exe -ExecutionPolicy Bypass -File .\setup.ps1
#>
[CmdletBinding()]
param(
    [switch]$Force,
    [switch]$SkipPreflight
)

$ErrorActionPreference = 'Stop'

function Write-Step($msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }
function Write-Ok($msg)   { Write-Host "    OK   $msg" -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "    WARN $msg" -ForegroundColor Yellow }
function Write-Err($msg)  { Write-Host "    FAIL $msg" -ForegroundColor Red }

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "FTMO Multi-Bot Setup" -ForegroundColor Cyan
Write-Host "Working directory: $Root"

# -----------------------------------------------------------------------------
# 1. Python detection (>=3.11)
# -----------------------------------------------------------------------------
Write-Step "Locating Python 3.11+"

$pyExe = $null
$pyArgs = @()
$pyVer = $null

$probe = 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")'

try {
    $verOut = & python -c $probe 2>$null
    if ($LASTEXITCODE -eq 0 -and $verOut) {
        $parts = $verOut -split '\.'
        if ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 11) {
            $pyExe = 'python'; $pyVer = $verOut
        }
    }
} catch {}

if (-not $pyExe) {
    foreach ($v in @('3.12', '3.11', '3.13')) {
        try {
            $verOut = & py "-$v" -c $probe 2>$null
            if ($LASTEXITCODE -eq 0 -and $verOut) {
                $pyExe = 'py'; $pyArgs = @("-$v"); $pyVer = $verOut
                break
            }
        } catch { continue }
    }
}

if (-not $pyExe) {
    Write-Err "Python 3.11+ not found on PATH."
    Write-Host "    Install from https://www.python.org/downloads/ then re-run."
    exit 1
}
Write-Ok "Python $pyVer ($pyExe $($pyArgs -join ' '))"

# -----------------------------------------------------------------------------
# 2. Virtual environment
# -----------------------------------------------------------------------------
$Venv = Join-Path $Root '.venv'

if ($Force -and (Test-Path $Venv)) {
    Write-Step "Removing existing .venv (-Force)"
    Remove-Item -Recurse -Force $Venv
    Write-Ok "removed"
}

if (-not (Test-Path $Venv)) {
    Write-Step "Creating virtual environment in .venv"
    & $pyExe @pyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        Write-Err "venv creation failed"
        exit 1
    }
    Write-Ok ".venv created"
} else {
    Write-Ok ".venv already exists (use -Force to recreate)"
}

$VenvPy = Join-Path $Venv 'Scripts\python.exe'
if (-not (Test-Path $VenvPy)) {
    Write-Err "venv python.exe not found at $VenvPy"
    exit 1
}

# -----------------------------------------------------------------------------
# 3. pip upgrade
# -----------------------------------------------------------------------------
Write-Step "Upgrading pip / setuptools / wheel"
& $VenvPy -m pip install --quiet --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { Write-Err "pip upgrade failed"; exit 1 }
Write-Ok "pip up-to-date"

# -----------------------------------------------------------------------------
# 4. Dependencies
# -----------------------------------------------------------------------------
Write-Step "Installing dependencies from requirements.txt (2-5 min on first run)"
& $VenvPy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Err "requirements install failed"
    exit 1
}
Write-Ok "dependencies installed"

# -----------------------------------------------------------------------------
# 5. .env scaffolding
# -----------------------------------------------------------------------------
Write-Step "Configuring .env"
if (Test-Path .env) {
    Write-Ok ".env already exists (leaving untouched)"
} elseif (Test-Path .env.example) {
    Copy-Item .env.example .env
    Write-Warn ".env created from .env.example."
    Write-Host "         EDIT IT before launching live trading. Required:"
    Write-Host "           FTMO_MT5_ACCOUNT  - your FTMO MT5 login (integer)"
    Write-Host "           FTMO_MT5_PASSWORD - MT5 password"
    Write-Host "           FTMO_MT5_SERVER   - e.g. FTMO-Demo, FTMO-Server2"
    Write-Host "         Optional:"
    Write-Host "           DISCORD_WEBHOOK_URL - notifications channel"
} else {
    Write-Err ".env.example missing; cannot scaffold .env"
    exit 1
}

# -----------------------------------------------------------------------------
# 6. Preflight
# -----------------------------------------------------------------------------
if ($SkipPreflight) {
    Write-Step "Skipping preflight (-SkipPreflight)"
} else {
    Write-Step "Running preflight check"
    Write-Host "    (FTMO/MT5 checks will fail until .env is filled in and MT5 is running)"
    Write-Host ""
    & $VenvPy -m scripts.preflight
    $preflightCode = $LASTEXITCODE
    if ($preflightCode -ne 0) {
        Write-Warn "preflight reported issues (exit $preflightCode) - see output above"
    }
}

# -----------------------------------------------------------------------------
# 7. Next steps
# -----------------------------------------------------------------------------
Write-Host ""
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "Setup complete." -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Activate the venv in any new shell:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host ""
Write-Host "Launch sequence (one terminal per bot):"
Write-Host "  python -m scripts.run_forever            # equity bot"
Write-Host "  python -m scripts.run_forever_btc        # BTC bot"
Write-Host "  python -m scripts.run_forever_forex      # forex bot"
Write-Host "  python -m scripts.run_forever_shadow     # shadow validation"
Write-Host "  streamlit run src/broker/dashboard.py    # dashboard"
Write-Host ""
Write-Host "Live trading prerequisites:"
Write-Host "  - MetaTrader 5 terminal installed and logged into the FTMO account"
Write-Host "  - Algo Trading enabled (Tools -> Options -> Expert Advisors)"
Write-Host "  - .env filled with FTMO credentials"
Write-Host ""
