<#
.SYNOPSIS
    Downloads and verifies the prebuilt llama.cpp binaries for KasalixAiEngine.

.DESCRIPTION
    V1 deliberately avoids compiling llama.cpp: the official release archive
    ships a Vulkan build, so an AMD GPU is usable with no Visual Studio, no
    CUDA toolkit, and no CMake. This script fetches that archive, checks its
    SHA-256 against the digest published in the GitHub release metadata, unpacks
    it, and then reports which compute device llama.cpp actually sees.

    The device report is the important output. If it does not list a GPU, the
    engine falls back to CPU, and every benchmark number must say so.

.PARAMETER Backend
    Which archive to install: vulkan, cpu, or rocm.

.PARAMETER Tag
    A specific llama.cpp build tag. Defaults to the newest release asset.

.PARAMETER Force
    Re-extract even if the binaries are already present.
#>
[CmdletBinding()]
param(
    [ValidateSet('vulkan', 'cpu', 'rocm')]
    [string]$Backend = 'vulkan',
    [string]$Tag = 'b11393',
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VendorDir = Join-Path $RepoRoot 'vendor/llama.cpp'

function Write-Step { param([string]$Message) Write-Host "==> $Message" -ForegroundColor Cyan }
function Write-Ok   { param([string]$Message) Write-Host "    OK  $Message" -ForegroundColor Green }
function Write-Warn { param([string]$Message) Write-Host "    !!  $Message" -ForegroundColor Yellow }

Write-Step "KasalixAiEngine setup (backend: $Backend, tag: $Tag)"

if (-not (Test-Path $VendorDir)) {
    New-Item -ItemType Directory -Path $VendorDir -Force | Out-Null
}

# ---------------------------------------------------------------- asset name
switch ($Backend) {
    'vulkan' { $Asset = "llama-$Tag-bin-win-vulkan-x64.zip" }
    'cpu'    { $Asset = "llama-$Tag-bin-win-cpu-x64.zip" }
    'rocm'   { $Asset = "llama-$Tag-bin-win-rocm-x64.zip" }
}

$Url = "https://github.com/ggml-org/llama.cpp/releases/download/$Tag/$Asset"
$ZipPath = Join-Path $VendorDir $Asset

# ------------------------------------------------------------ already present
$ServerExe = Join-Path $VendorDir 'llama-server.exe'
if ((Test-Path $ServerExe) -and -not $Force) {
    Write-Ok "llama-server.exe already present at $ServerExe (use -Force to reinstall)"
} else {
    Write-Step "Downloading $Asset"
    Write-Host "    $Url"
    try {
        Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing
    } catch {
        Write-Host "    Download failed: $($_.Exception.Message)" -ForegroundColor Red
        exit 1
    }
    $size = (Get-Item $ZipPath).Length
    Write-Ok "downloaded $([math]::Round($size / 1MB, 1)) MB"

    # Verify against the digest published alongside the release, so a truncated
    # or tampered download cannot silently produce a broken engine.
    Write-Step 'Verifying SHA-256 against GitHub release metadata'
    $Expected = $null
    try {
        $Release = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$Tag" -UseBasicParsing
        $Entry = $Release.assets | Where-Object { $_.name -eq $Asset } | Select-Object -First 1
        if ($Entry -and $Entry.digest -and $Entry.digest -like 'sha256:*') {
            $Expected = $Entry.digest.Split(':')[1].ToLower()
        }
    } catch {
        Write-Warn "could not fetch release metadata ($($_.Exception.Message)); skipping digest check"
    }

    $Actual = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLower()
    if ($Expected) {
        if ($Actual -ne $Expected) {
            Write-Host "    SHA-256 MISMATCH" -ForegroundColor Red
            Write-Host "    expected $Expected" -ForegroundColor Red
            Write-Host "    actual   $Actual" -ForegroundColor Red
            exit 1
        }
        Write-Ok "sha256 matches release digest ($($Actual.Substring(0,16))...)"
    } else {
        Write-Warn "sha256 $Actual (unverified: no published digest available)"
    }

    Write-Step 'Extracting'
    try {
        Expand-Archive -Path $ZipPath -DestinationPath $VendorDir -Force
    } catch {
        Write-Host "    Extraction failed: $($_.Exception.Message)" -ForegroundColor Red
        exit 1
    }
    Write-Ok "extracted to $VendorDir"
}

# ------------------------------------------------------------------ required
$Required = @('llama-server.exe')
foreach ($File in $Required) {
    if (-not (Test-Path (Join-Path $VendorDir $File))) {
        Write-Host "    MISSING $File after extraction" -ForegroundColor Red
        exit 1
    }
}
Write-Ok 'llama-server.exe found'

# ------------------------------------------------------------ device report
Write-Step 'Detecting compute devices (this determines benchmark validity)'
$DeviceOutput = & (Join-Path $VendorDir 'llama-server.exe') --list-devices 2>&1 | Out-String
Write-Host $DeviceOutput

if ($DeviceOutput -match 'RX 7800 XT') {
    Write-Ok 'AMD Radeon RX 7800 XT detected - GPU acceleration is available'
} elseif ($DeviceOutput -match 'Vulkan|AMD Radeon|NVIDIA|Intel\(R\)') {
    Write-Warn 'a GPU was detected but it is not an RX 7800 XT - record the actual device in reports'
} else {
    Write-Warn 'no GPU detected - the engine will run on CPU and reports must say so'
}

# -------------------------------------------------------------------- python
Write-Step 'Checking the Python environment'
$Uv = Get-Command uv -ErrorAction SilentlyContinue
if ($Uv) {
    Write-Ok 'uv found'
    if (-not (Test-Path (Join-Path $RepoRoot '.venv'))) {
        Write-Step 'Creating virtual environment and installing dependencies'
        Push-Location $RepoRoot
        try {
            uv venv | Out-Null
            uv pip install -e . | Out-Null
            Write-Ok 'dependencies installed'
        } finally {
            Pop-Location
        }
    } else {
        Write-Ok 'virtual environment already exists (.venv)'
    }
} else {
    Write-Warn 'uv not found - install dependencies manually: python -m pip install -e .'
}

Write-Step 'Setup complete'
Write-Host '    Next: uv run kasalix-engine info'
Write-Host '          uv run kasalix-engine ask "Hello, who are you?"'
Write-Host '          uv run kasalix-engine serve'
exit 0