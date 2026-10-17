# `models/`

Weights are **not** committed to this repository (see `.gitignore`: `models/*.gguf`).

## Engine model file

```bash
curl -L --fail -o models/SmolLM2-135M-Instruct-Q8_0.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf
sha256sum models/SmolLM2-135M-Instruct-Q8_0.gguf
# 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83  (144,811,360 bytes)
```

Licenses, provenance and the capability manifest: [`docs/supported-models.md`](../docs/supported-models.md),
[`NOTICE.md`](../NOTICE.md).

## `Modelfile` / `Modelfile.abs` (benchmark comparison target only)

These two tiny files are the input for `ollama create`, which registers the **same** GGUF file with
the local Ollama daemon so `tools/benchmark.py` and `tools/parity_check.py` can compare against it.
Ollama is a comparison target (rules 2–3 of `ROADMAP_RULES.md`), never the engine's runtime.

Verified on this machine with Ollama 0.40.5:

```bash
# works: absolute Windows path (this is the tag the tools use)
ollama create local/smollm2:q8 -f models/Modelfile.abs

# does NOT work: `FROM ./models/...` (relative paths are resolved by the Ollama
# server, not by your shell) — it fails with the misleading message
# "Error: 400 Bad Request: invalid model name"
ollama create local/smollm2:q8 -f models/Modelfile
```

`Modelfile.abs` therefore carries a machine-specific absolute path. It is **gitignored** (no
developer paths in the repository), so create it locally with one line:

```bash
printf 'FROM %s\n' 'C:\absolute\path\to\models\SmolLM2-135M-Instruct-Q8_0.gguf' > models/Modelfile.abs
```

Regenerate it after moving the repository, and confirm the file with the `sha256` above. Neither
Modelfile contains weights or secrets, and `.gitignore` excludes `models/*.gguf` itself.
