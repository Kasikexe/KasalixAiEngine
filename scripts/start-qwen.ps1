param(
    [string]$Model = (Join-Path $PSScriptRoot '../Model/Qwen3.8-Flash-Next-Uncensored-IQ2_XXS-00001-of-00002.gguf'),
    [string]$Device = 'Vulkan0',
    [ValidateRange(256, 131072)][int]$Context = 4096,
    [ValidateRange(0, 16384)][int]$ExpertCacheMiB = 4096,
    [ValidateRange(0.0, 1.0)][double]$CpuShare = 1.0,
    [ValidateRange(1, 256)][int]$Threads = 12,
    [ValidateRange(1, 4096)][int]$BatchSize = 128,
    [ValidateRange(1, 4096)][int]$MicroBatchSize = 32,
    [ValidateRange(1, 65535)][int]$Port = 8080,
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
if ($MicroBatchSize -gt $BatchSize) { throw 'MicroBatchSize must be at most BatchSize.' }
$root = Split-Path $PSScriptRoot -Parent
$server = Join-Path $root 'build/llama/bin/llama-server.exe'
$first = [System.IO.Path]::GetFullPath($Model)
if ($first -notmatch '-00001-of-00002\.gguf$') {
    throw 'Expected the first shard of a two-part GGUF (-00001-of-00002.gguf).'
}
$second = $first -replace '-00001-of-00002\.gguf$', '-00002-of-00002.gguf'
foreach ($path in @($first, $second)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Missing model shard: $path. Download all matching shards before starting."
    }
    $stream = [System.IO.File]::OpenRead($path)
    try {
        $header = New-Object byte[] 4
        if ($stream.Read($header, 0, 4) -ne 4 -or [System.Text.Encoding]::ASCII.GetString($header) -ne 'GGUF') {
            throw "Not a GGUF file: $path"
        }
        Write-Host ("Found {0} ({1:N2} GiB)" -f [System.IO.Path]::GetFileName($path), ($stream.Length / 1GB))
    } finally { $stream.Dispose() }
}
if (-not (Test-Path -LiteralPath $server -PathType Leaf)) {
    throw "Backend not built: $server. Run scripts/build.ps1 first."
}
if ($CheckOnly) { Write-Host 'Shard headers and backend found; model integrity and execution are not verified.'; exit 0 }

Write-Host "Starting an experimental local server at http://127.0.0.1:$Port"
Write-Host 'SSD activity and slow first responses are expected. Stop with Ctrl+C.'
$cpuShareText = $CpuShare.ToString([System.Globalization.CultureInfo]::InvariantCulture)
$arguments = @('--model', $first, '--device', $Device, '--cpu-moe', '--moe-cache-mib', "$ExpertCacheMiB", '--moe-cache-cpu-share', $cpuShareText, '--threads', "$Threads", '--load-mode', 'mmap', '--ctx-size', "$Context", '--batch-size', "$BatchSize", '--ubatch-size', "$MicroBatchSize", '--parallel', '1', '--host', '127.0.0.1', '--port', "$Port")
& $server @arguments
exit $LASTEXITCODE
