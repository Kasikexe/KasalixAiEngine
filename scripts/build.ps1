$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$llama = Join-Path $root 'vendor/llama.cpp'
$spirv = Join-Path $root 'vendor/SPIRV-Headers'
if (-not (Test-Path (Join-Path $llama 'CMakeLists.txt')) -or -not (Test-Path (Join-Path $spirv 'CMakeLists.txt'))) {
    throw 'Missing vendor sources. See README.md for dependency versions and setup.'
}
function Invoke-Checked { param([scriptblock]$Command) & $Command; if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code $LASTEXITCODE" } }
$deps = Join-Path $root 'build/deps'
Invoke-Checked { cmake -S $spirv -B "$root/build/spirv" -G Ninja "-DCMAKE_INSTALL_PREFIX=$deps" }
Invoke-Checked { cmake --install "$root/build/spirv" }
Invoke-Checked { cmake -S $llama -B "$root/build/llama" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$deps" -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON }
Invoke-Checked { cmake --build "$root/build/llama" --target llama-server llama-cli -j 4 }
