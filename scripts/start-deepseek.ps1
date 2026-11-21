param(
    [string]$Model = (Join-Path $PSScriptRoot '../Model/DeepSeek-V4-Flash-Q2_K-0731.gguf'),
    [string]$Device = 'Vulkan0',
    [ValidateRange(256, 131072)][int]$Context = 512,
    [ValidateRange(0, 16384)][int]$ExpertCacheMiB = 2048,
    [ValidateRange(1, 4096)][int]$BatchSize = 32,
    [ValidateRange(1, 4096)][int]$MicroBatchSize = 8,
    [ValidateRange(1, 65535)][int]$Port = 8080,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
if ($MicroBatchSize -gt $BatchSize) { throw 'MicroBatchSize must be at most BatchSize.' }
$server = Join-Path (Split-Path $PSScriptRoot -Parent) 'build/llama/bin/llama-server.exe'
$modelPath = [System.IO.Path]::GetFullPath($Model)
if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) { throw "Model not found: $modelPath" }
$file = [System.IO.File]::OpenRead($modelPath)
try {
    $header = New-Object byte[] 4
    if ($file.Read($header, 0, 4) -ne 4 -or [System.Text.Encoding]::ASCII.GetString($header) -ne 'GGUF') { throw "Not a GGUF file: $modelPath" }
    Write-Host ("Found {0} ({1:N2} GiB)" -f [System.IO.Path]::GetFileName($modelPath), ($file.Length / 1GB))
} finally { $file.Dispose() }
if (-not (Test-Path -LiteralPath $server -PathType Leaf)) { throw "Backend not built: $server" }
if ($CheckOnly) { Write-Host 'GGUF header and backend found; model integrity is not verified.'; exit 0 }
Write-Host "Starting DeepSeek at http://127.0.0.1:$Port. SSD streaming can be slow. Stop with Ctrl+C."
$arguments = @('--model', $modelPath, '--device', $Device, '--cpu-moe', '--moe-cache-mib', "$ExpertCacheMiB", '--load-mode', 'mmap', '--ctx-size', "$Context", '--batch-size', "$BatchSize", '--ubatch-size', "$MicroBatchSize", '--parallel', '1', '--host', '127.0.0.1', '--port', "$Port", '--no-warmup')
& $server @arguments
exit $LASTEXITCODE
