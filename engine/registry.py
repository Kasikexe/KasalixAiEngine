"""Model registry: resolve a model name to a GGUF file on disk.

The important behaviour here is weight identity. Ollama stores weights as
content-addressed blobs and records them in a manifest; by reading that manifest
and pointing at the same blob, our engine runs *the exact same bytes* Ollama
runs. That removes the biggest confound from any speed comparison, since a
difference in output can then only come from the engine, not from two
differently-quantized copies of the same model.

Resolution order for a name:
  1. An explicit path (used when the caller already has a GGUF).
  2. `models/<name>.gguf` in this repo, if present.
  3. Ollama's blob store, via its manifest.
  4. HuggingFace-style shorthand is not fetched automatically; V1 is offline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import PATHS

MODEL_LAYER_MEDIA_TYPE = "application/vnd.ollama.image.model"
CONFIG_MEDIA_TYPE = "application/vnd.docker.container.image.v1+json"
GGUF_MAGIC = b"GGUF"


class ModelNotFoundError(LookupError):
    """Raised when a model name cannot be resolved to a GGUF file."""


@dataclass
class ResolvedModel:
    """A model name resolved to concrete weights, with provenance recorded."""

    name: str
    gguf_path: Path
    source: str
    """`repo`, `ollama`, or `explicit` — where the weights came from."""

    digest: str | None = None
    """Ollama content digest (`sha256:...`) when resolved from its blob store."""

    size_bytes: int | None = None
    params: dict[str, object] = field(default_factory=dict)
    """Ollama model params (context length, rope scaling, ...) when available."""

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "gguf_path": str(self.gguf_path),
            "source": self.source,
            "digest": self.digest,
            "size_bytes": self.size_bytes,
            "params": self.params,
        }


def split_name(name: str) -> tuple[str, str]:
    """Split an Ollama reference into (namespace_path, tag).

    `qwen3:1.7b` -> (`qwen3`, `1.7b`)
    `huihui_ai/qwen3.5-abliterated:9b` -> (`huihui_ai/qwen3.5-abliterated`, `9b`)
    `mymodel` -> (`mymodel`, `latest`)
    """
    if ":" in name:
        path, tag = name.rsplit(":", 1)
        return path or "library", tag
    return name, "latest"


def manifest_path(name: str, ollama_home: Path | None = None) -> Path:
    """Location of Ollama's manifest for a model reference.

    Ollama nests `library/<name>/<tag>` for official models and
    `<namespace>/<name>/<tag>` for user-published ones.
    """
    home = ollama_home or PATHS.ollama
    path, tag = split_name(name)
    base = home / "models" / "manifests" / "registry.ollama.ai"
    if "/" not in path:
        return base / "library" / path / tag
    return base / path / tag


def blob_path(digest: str, ollama_home: Path | None = None) -> Path:
    """Map a `sha256:<hex>` digest to Ollama's blob file path."""
    home = ollama_home or PATHS.ollama
    hexdigest = digest.split(":", 1)[1] if ":" in digest else digest
    return home / "models" / "blobs" / f"sha256-{hexdigest}"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def list_ollama_models(ollama_home: Path | None = None) -> list[str]:
    """Every model Ollama has locally, as `namespace/name:tag` strings."""
    home = ollama_home or PATHS.ollama
    manifests = home / "models" / "manifests" / "registry.ollama.ai"
    if not manifests.is_dir():
        return []

    found: list[str] = []
    for manifest in manifests.rglob("*"):
        if not manifest.is_file():
            continue
        parts = manifest.relative_to(manifests).as_posix().split("/")
        if len(parts) == 2:  # library/<name>/<tag>
            found.append(f"{parts[0]}:{parts[1]}")
        elif len(parts) == 3:  # <namespace>/<name>/<tag>
            namespace, name, tag = parts
            # `library` is the implicit namespace and is not part of the name.
            found.append(f"{name}:{tag}" if namespace == "library" else f"{namespace}/{name}:{tag}")
    return sorted(found)


def _resolve_from_ollama(name: str, ollama_home: Path | None = None) -> ResolvedModel | None:
    """Resolve through Ollama's manifest, guaranteeing identical weights."""
    manifest = manifest_path(name, ollama_home)
    if not manifest.is_file():
        return None

    data = _read_json(manifest)
    model_layers = [layer for layer in data.get("layers", []) if layer.get("mediaType") == MODEL_LAYER_MEDIA_TYPE]
    if not model_layers:
        return None

    digest = model_layers[0]["digest"]
    gguf = blob_path(digest, ollama_home)
    if not gguf.is_file():
        return None

    params: dict[str, object] = {}
    config_layer = data.get("config", {})
    if config_layer.get("mediaType") == CONFIG_MEDIA_TYPE:
        cfg_blob = blob_path(config_layer.get("digest", ""), ollama_home)
        if cfg_blob.is_file():
            try:
                params = _read_json(cfg_blob)
            except (json.JSONDecodeError, OSError):
                params = {}

    size = model_layers[0].get("size")
    if size is None:
        size = gguf.stat().st_size

    return ResolvedModel(
        name=name,
        gguf_path=gguf,
        source="ollama",
        digest=digest,
        size_bytes=int(size),
        params=params,
    )


def _resolve_from_repo(name: str) -> ResolvedModel | None:
    """Resolve against a GGUF sitting in this repo's `models/` directory."""
    candidates = [PATHS.models / name, PATHS.models / f"{name}.gguf", PATHS.models / f"{split_name(name)[0]}.gguf"]
    for candidate in candidates:
        if candidate.is_file() and candidate.suffix == ".gguf":
            return ResolvedModel(
                name=name,
                gguf_path=candidate,
                source="repo",
                size_bytes=candidate.stat().st_size,
            )
    return None


def _verify_gguf(path: Path) -> None:
    """Reject files that are not GGUF before llama.cpp wastes time on them."""
    with path.open("rb") as handle:
        if handle.read(4) != GGUF_MAGIC:
            raise ModelNotFoundError(f"{path} is not a GGUF file (bad magic bytes)")


def resolve(name: str) -> ResolvedModel:
    """Resolve a model reference to GGUF weights.

    Raises `ModelNotFoundError` with an actionable message when nothing matches,
    rather than silently falling back to a different set of weights.
    """
    # An explicit filesystem path short-circuits everything else.
    direct = Path(name).expanduser()
    if direct.suffix == ".gguf" and direct.is_file():
        return ResolvedModel(name=direct.stem, gguf_path=direct.resolve(), source="explicit",
                             size_bytes=direct.stat().st_size)

    for resolver in (_resolve_from_repo, _resolve_from_ollama):
        resolved = resolver(name)
        if resolved is not None:
            _verify_gguf(resolved.gguf_path)
            return resolved

    available = ", ".join(list_ollama_models()) or "none"
    raise ModelNotFoundError(
        f"could not resolve model {name!r}. Looked in {PATHS.models} and Ollama's blob store "
        f"at {PATHS.ollama}. Models available in Ollama: {available}"
    )


@dataclass
class ModelEntry:
    """API-facing description of one registered model."""

    id: str
    path: str
    source: str
    size_bytes: int | None
    digest: str | None


def list_models() -> list[ModelEntry]:
    """Every model resolvable right now, deduplicated by name."""
    seen: set[str] = set()
    entries: list[ModelEntry] = []
    for name in list_ollama_models():
        try:
            resolved = resolve(name)
        except (ModelNotFoundError, OSError):
            continue
        if name in seen:
            continue
        seen.add(name)
        entries.append(
            ModelEntry(
                id=name,
                path=str(resolved.gguf_path),
                source=resolved.source,
                size_bytes=resolved.size_bytes,
                digest=resolved.digest,
            )
        )
    for gguf in sorted(PATHS.models.glob("*.gguf")):
        if gguf.stem in seen:
            continue
        seen.add(gguf.stem)
        entries.append(ModelEntry(id=gguf.stem, path=str(gguf), source="repo",
                                  size_bytes=gguf.stat().st_size, digest=None))
    return entries