"""Configuration and path resolution for the Kasalix AI Engine.

All paths are resolved relative to the repository root so the engine can be run
from any working directory. Every value can be overridden with an environment
variable, which is what lets the benchmark harness A/B different backends.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def repo_root() -> Path:
    """Repository root, i.e. the directory containing the `engine` package."""
    return Path(__file__).resolve().parent.parent


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw).expanduser().resolve() if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def ollama_home() -> Path:
    """Ollama's model store, where the GGUF blobs we reuse already live."""
    return _env_path("KASALIX_OLLAMA_HOME", Path.home() / ".ollama")


def llama_cpp_dir() -> Path:
    """Directory holding the extracted prebuilt llama.cpp binaries."""
    return _env_path("KASALIX_LLAMACPP_DIR", repo_root() / "vendor" / "llama.cpp")


def llama_server_exe() -> Path:
    """Explicit override for llama-server.exe; otherwise auto-discovered."""
    raw = os.environ.get("KASALIX_LLAMA_SERVER")
    if raw:
        return Path(raw).expanduser().resolve()
    return discover_llama_server()


def discover_llama_server() -> Path:
    """Find llama-server.exe inside the vendored llama.cpp directory.

    The official archives nest binaries under a build directory (for example
    `build/bin/llama-server.exe`), and Windows appends `.exe` to the stem, so
    both are handled here rather than at each call site.
    """
    base = llama_cpp_dir()
    for candidate in (
        base / "llama-server.exe",
        base / "llama-server",
        base / "build" / "bin" / "llama-server.exe",
    ):
        if candidate.is_file():
            return candidate
    # Last resort: any match under the vendored tree.
    matches = sorted(base.rglob("llama-server*.exe")) if base.is_dir() else []
    if matches:
        return matches[0]
    return base / "llama-server.exe"


@dataclass(frozen=True)
class EngineSettings:
    """Runtime settings for a single engine instance."""

    host: str = os.environ.get("KASALIX_HOST", "127.0.0.1")
    port: int = _env_int("KASALIX_PORT", 8080)

    # Inference parameters. Single turn by design: no conversation history.
    context_size: int = _env_int("KASALIX_CTX", 4096)
    gpu_layers: int = _env_int("KASALIX_NGL", 999)
    threads: int = _env_int("KASALIX_THREADS", 0)  # 0 = let llama.cpp decide
    parallel: int = _env_int("KASALIX_PARALLEL", 1)

    # Process lifecycle.
    boot_timeout_s: float = float(os.environ.get("KASALIX_BOOT_TIMEOUT", "180"))
    request_timeout_s: float = float(os.environ.get("KASALIX_REQUEST_TIMEOUT", "600"))

    # Upstream endpoint used only by the A/B control group.
    ollama_base_url: str = os.environ.get("OLLAMA_API_BASE", "http://127.0.0.1:11434")

    # Default model, overridable so the benchmark can swap models per run.
    default_model: str = os.environ.get("KASALIX_MODEL", "qwen3:1.7b")

    @property
    def backend(self) -> str:
        """`vulkan`, `cpu`, or `auto`."""
        return os.environ.get("KASALIX_BACKEND", "auto").strip().lower()


@dataclass(frozen=True)
class Paths:
    """Resolved filesystem locations used across the engine."""

    root: Path = repo_root()
    vendor: Path = llama_cpp_dir()
    models: Path = _env_path("KASALIX_MODELS_DIR", repo_root() / "models")
    results: Path = _env_path("KASALIX_RESULTS_DIR", repo_root() / "results")
    ollama: Path = ollama_home()

    def as_dict(self) -> dict[str, str]:
        return {
            "root": str(self.root),
            "vendor": str(self.vendor),
            "models": str(self.models),
            "results": str(self.results),
            "ollama": str(self.ollama),
        }


PATHS = Paths()
SETTINGS = EngineSettings()