# Kasalix AI Engine: Qwen experiment

Windows C++ inference experiment using llama.cpp and its Vulkan backend. It targets Qwen3.8-Flash-Next GGUF on the RX 7800 XT with 32 GB system RAM. The backend is upstream C++; it is not a newly written inference engine.

The current configuration uses memory-mapped model weights, CPU-hosted MoE experts, and llama.cpp's adaptive GPU expert cache. Windows controls residency of mapped pages; this is **not** a hard RAM limit or a custom three-tier SSD cache. Performance, GPU compatibility and model quality are not yet established. It can be very slow or run out of memory. An NVMe SSD is strongly recommended. Close other memory-intensive applications.

## Prerequisites and build

Use an MSYS2 UCRT64 toolchain on PATH: CMake, Ninja, GCC, Vulkan headers/loader and `glslc`. This checkout uses llama.cpp commit `8bfd64b5ac8638aa14467a7a9b337a6f7f8e054c` and SPIRV-Headers commit `5c6004e758e0c80185ef2cee93ae5c10fa342a5b` in `vendor/`; both are excluded from source control. To restore them, clone the upstream projects into `vendor/llama.cpp` and `vendor/SPIRV-Headers`, and check out these commits. Then run:

```powershell
./scripts/build.ps1
./build/llama/bin/llama-server.exe --list-devices
```

The backend depends on MSYS2 runtime DLLs, so the UCRT64 `bin` directory must be on PATH when running it.

## Model and startup

Double-click **Start Kasalix Chat.bat** to open the local chat and choose a model. The picker scans the `Model/` folder for GGUFs, groups split models under their first shard, and shows incomplete downloads as unavailable. Use **Rescan models** after adding a file. Any model must be supported by the bundled backend and fit the available memory.

Open **Model settings** from the model name in the chat header. Set the context size, maximum output tokens, and temperature there. The model or context can be changed between replies, which unloads the previous engine process and loads the selection without clearing the conversation. Output and temperature are browser preferences that apply to the next reply. Keep the console open and press Ctrl+C to stop the chat and the loaded model.

**Start Qwen 4-bit.bat** opens the same chat and preselects Qwen 4-bit at startup. It still accepts the Qwen tuning flags below.

The 4-bit browser launcher uses a 5120 MiB GPU expert cache by default, based on local generation tests. It can fall back to the previous 4096 MiB setting if needed: from PowerShell, run `& '.\Start Qwen 4-bit.bat' --cache-mib 4096`. The 2-bit launcher keeps its own settings.

For faster prompt reading, the 4-bit browser launcher uses 512-token batches and microbatches, disables automatic GPU offload of operations on host weights, and disables Vulkan cooperative matrices and fusion for the server process. On this RX 7800 XT, two runs processed the uncached 861-token benchmark in 52–58 seconds. The previous 128/32 profile took 387 seconds in the same session. To restore the previous profile, use `& '.\Start Qwen 4-bit.bat' --legacy-batching`.

For longer coding prompts on the RX 7800 XT, run `& '.\Start Qwen 4-bit.bat' --fast-prefill` in PowerShell. This profile uses 2048-token batches and microbatches, 16 CPU threads for prompt processing, 12 for generation, and keeps the last two layers' expert weights on the GPU. The 2200-token source-file benchmark reached first text in 68 seconds, with about 12.3 GiB of dedicated GPU memory sampled for the server.

For edits that reproduce much of the input file, use `& '.\Start Qwen 4-bit.bat' --fast-prefill --edit-draft`. The server proposes sequences of previously seen tokens and Qwen verifies them. On a 641-token single-filename edit, generation rose from 7.25–7.42 to 10.59–10.91 tokens/s. The same option slowed a new-code benchmark. To repeat the comparisons, use `--coding-decode new` or `--coding-decode edit` with `scripts/benchmark.py`, adding `--ngram-draft` for the drafting run.

Place **both matching shards** of the selected GGUF in `Model/`. The default filenames are `Qwen3.8-Flash-Next-Uncensored-IQ2_XXS-00001-of-00002.gguf` and `Qwen3.8-Flash-Next-Uncensored-IQ2_XXS-00002-of-00002.gguf`. Do not rename a partial browser download into a shard.

```powershell
./scripts/start-qwen.ps1 -CheckOnly
./scripts/start-qwen.ps1 -Device Vulkan0
```

Choose the RX 7800 XT device from `--list-devices`; it might not be Vulkan0. After the server loads, open a second PowerShell window and run `./scripts/chat.ps1`. Replies appear as they are generated. The Qwen server defaults to a 4096-token context, and the chat client requests up to 768 output tokens; input, history, and output share the context budget. Change the client limit with `-MaxTokens` if desired. Thinking is disabled by default; add `-Thinking` to enable it, which can take longer. The first request may take a long time before the first text appears. Stop the server with Ctrl+C. The build may have no embedded web UI if UI asset downloads were unavailable, but the local API and terminal client do not require it. The tested default expert cache is 4096 MiB. If GPU allocation fails while other applications use VRAM, try `-ExpertCacheMiB 2048` or `1024`. Other options include `-Context 1024` and `-Model` for another matching two-shard GGUF. The header check is not a checksum and cannot establish that the file is complete. Verify download sizes/checksums against the model publisher.

Begin with one short request. Monitor Windows RAM, VRAM, disk and backend logs. Do not assume successful startup proves correct inference; compare a deterministic short output with a known-good run. The cache reports hits and misses in the backend logs. If startup fails, preserve the error and reduce GPU cache or context before changing other settings.

Qwen's 2-bit launcher defaults to 12 CPU threads and a CPU share of 1.0 for expert-cache misses, based on local tests. This leaves cached experts and other model operations on the GPU. Adjust with `-Threads` and `-CpuShare`; `-Threads 8 -CpuShare 0.5` restores the previous setting. These settings apply to Qwen only.

## MiniCPM-V 4.7 35B A3B

The measured profile for the 4-bit GGUF on the RX 7800 XT uses a 1024-token batch and microbatch, 16 prompt threads, 12 generation threads, a 2048 MiB expert cache, and GPU-resident experts for the last 16 of 40 layers. Run this from the repository directory in PowerShell, with the existing runtime DLLs on PATH:

```powershell
$env:GGML_VK_DISABLE_COOPMAT = '1'
$env:GGML_VK_DISABLE_FUSION = '1'
& .\build\llama\bin\llama-server.exe `
    --model .\Model\MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf `
    --device Vulkan0 --n-cpu-moe 24 --moe-cache-mib 2048 --moe-cache-cpu-share 1 `
    --threads 12 --threads-batch 16 --load-mode mmap --no-op-offload `
    --ctx-size 4096 --batch-size 1024 --ubatch-size 1024 `
    --parallel 1 --host 127.0.0.1 --port 18088 --no-warmup
```

Chat can use `http://127.0.0.1:18088/v1/chat/completions` once `/health` reports ready. The Vulkan environment variables can be set only for the engine process when launching from the app. On the 2200-token source prompt, first text fell from 117.6–117.9 seconds with the previous small-batch settings to 4.6–5.8 seconds with this profile. The two runs used different preceding workloads and both processed every prompt token.

For image input, add `--mmproj .\Model\mmproj-model-f16.gguf`. To verify the projector and tuned settings with a synthetic image, run `python scripts/minicpm-vision-check.py --tuned-q4` with the regular server stopped.

## DeepSeek V4 Flash 0731

The single-file `Model/DeepSeek-V4-Flash-Q2_K-0731.gguf` can be started separately (do not run both models at once):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-deepseek.ps1
```

Once loaded, run the same `chat.ps1` client in another window, using `-MaxTokens 256` to fit its smaller context. DeepSeek starts with a 512-token context, 2048 MiB GPU expert cache, and small prompt batches. These are independently adjustable with the same `-Context`, `-ExpertCacheMiB`, `-BatchSize` and `-MicroBatchSize` options. If GPU allocation fails, try `-ExpertCacheMiB 512`. A short streaming chat test and a 64-token generation succeeded; longer conversations and memory behavior are not yet established.

To repeat the short benchmark: `python scripts/benchmark.py --model Model/DeepSeek-V4-Flash-Q2_K-0731.gguf --context 512 --expert-cache-mib 2048 --batch-size 32 --ubatch-size 8 --tokens 32 --short-only`.

## Benchmark

Once both shards finish downloading, run `python scripts/benchmark.py --check` and then `python scripts/benchmark.py`. The benchmark starts and stops its own local server on port 18081; keep the regular server stopped to avoid competing for memory. It runs a short prompt twice, then a longer prompt, with prompt/KV reuse disabled and deterministic sampling. The second short run is a warm repetition, but the first run is not guaranteed cold because Windows may already have cached model pages.

Open `benchmark-dashboard.html` locally in a browser to explore saved runs. Completed benchmark commands automatically regenerate the offline dashboard; otherwise run `python scripts/build_dashboard.py` to refresh it. The page distinguishes model, run status, context, cache, token counts, prompt and generation rates, load time and sampled RAM. Comparison is most meaningful for matching prompts and settings.

Each timestamped `benchmarks/` folder contains `results.json` and `backend.log`. Results include server startup-to-ready time with backend warmup disabled, elapsed time to first generated text, request duration, actual prompt and generated token counts and rates reported by the backend, generated text, and sampled Windows process memory and I/O counters. Compare response text for quality as well as speed. Process I/O counters are not physical SSD traffic and may omit memory-mapped reads; GPU VRAM isn't measured. Expert cache statistics may appear in the backend log. Prompt processing and generation are timed separately; output displayed by the terminal is not included in the generation timing.

Options include `--expert-cache-mib 2048`, `--cpu-share 0.5`, `--threads 8`, `--tokens 64`, `--short-only`, `--context 4096`, `--batch-size 128`, `--ubatch-size 32`, `--port 18082`, and `--timeout 3600`. Benchmark CPU sharing defaults to 0 unless explicitly specified. Smaller prompt batches can reduce peak memory at the cost of speed. Keep settings and background workload consistent when comparing runs. This benchmark can strain memory and take a long time on a model larger than RAM; stop it with Ctrl+C if needed.

## Next work

Test longer conversations and memory behavior; investigate explicit bounded SSD-to-RAM expert streaming and layer-aware prefetch. Do not skip experts selected by the router. Tune each model separately.
