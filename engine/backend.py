"""Backend discovery: what compute device will actually serve requests.

This module exists so the engine never *assumes* a GPU is in play. The
authoritative answer comes from `llama-server --list-devices`, whose output is
captured verbatim and parsed. `/health` and `/metrics` both report the result,
which means a benchmark run always records the device the numbers came from.

Parsing is intentionally tolerant: the device listing format is llama.cpp's, but
a CPU-only build prints nothing, and future backends may add fields. Whatever we
cannot parse is preserved in `raw_output` so nothing is silently lost.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from .config import llama_server_exe

# e.g. "  Vulkan0: AMD Radeon RX 7800 XT (16368 MiB, 15409 MiB free)"
_DEVICE_LINE = re.compile(
    r"^\s*(?P<name>[^:]+?):\s*(?P<desc>.+?)\s*"
    r"\((?P<total>\d+)\s*MiB(?:,\s*(?P<free>\d+)\s*MiB free)?\)\s*$"
)


@dataclass
class Device:
    """A single compute device reported by llama.cpp."""

    name: str
    description: str
    total_mib: int
    free_mib: int | None = None

    @property
    def kind(self) -> str:
        """Backend family, e.g. `Vulkan`, `CUDA`, `CPU`.

        llama.cpp numbers its devices (`Vulkan0`, `Vulkan1`), so the trailing
        index is stripped to keep the family name stable.
        """
        head = self.name.split(":", 1)[0]
        return re.sub(r"\d+$", "", head).strip()

    @property
    def display(self) -> str:
        return f"{self.name}: {self.description}"

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "total_mib": self.total_mib,
            "free_mib": self.free_mib,
        }


@dataclass
class BackendInfo:
    """The backend the engine will actually use, plus the evidence for it."""

    kind: str = "cpu"
    """`vulkan`, `cuda`, `hip`, or `cpu`."""

    device: Device | None = None
    """The selected device, or None for pure CPU."""

    devices: list[Device] = field(default_factory=list)
    """Every device llama.cpp reported."""

    gpu_layers: int = 0
    """Layers requested for offload, as passed to the server."""

    llama_server: str = ""
    """Path to the llama-server binary used for discovery."""

    raw_output: str = ""
    """Verbatim `--list-devices` output, kept for the record."""

    error: str | None = None
    """Populated when discovery failed; forces CPU and must be reported."""

    forced_cpu: bool = False
    """True when CPU was requested by configuration despite available GPUs."""

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "gpu": self.device.as_dict() if self.device else None,
            "device_count": len(self.devices),
            "devices": [d.as_dict() for d in self.devices],
            "gpu_layers": self.gpu_layers,
            "llama_server": self.llama_server,
            "raw_output": self.raw_output,
            "error": self.error,
            "forced_cpu": self.forced_cpu,
        }

    def summary(self) -> str:
        """One-line human summary used by `kasalix-engine info`."""
        if self.error:
            return f"CPU (device discovery failed: {self.error})"
        if self.device:
            return (
                f"{self.kind.upper()} on {self.device.name} "
                f"[{self.device.description}] ({self.gpu_layers} layers offloaded)"
            )
        if self.forced_cpu and self.devices:
            names = ", ".join(d.name for d in self.devices)
            return f"CPU (forced by configuration; GPU available but unused: {names})"
        return "CPU (no GPU device reported by llama.cpp)"


def _parse_devices(output: str) -> list[Device]:
    devices: list[Device] = []
    for line in output.splitlines():
        if ":" not in line:
            continue
        match = _DEVICE_LINE.match(line)
        if not match:
            continue
        free = match.group("free")
        devices.append(
            Device(
                name=match.group("name"),
                description=match.group("desc"),
                total_mib=int(match.group("total")),
                free_mib=int(free) if free is not None else None,
            )
        )
    return devices


def _select(devices: list[Device], prefer_cpu: bool) -> Device | None:
    """Pick the device to offload to.

    Discrete GPUs are preferred over integrated ones because the latter often
    merely re-exports system RAM, so the larger VRAM total is the better signal.
    `prefer_cpu` forces CPU inference even when a GPU is available.
    """
    if prefer_cpu or not devices:
        return None
    return max(devices, key=lambda d: (d.total_mib, d.name))


def _classify(device: Device | None) -> str:
    if device is None:
        return "cpu"
    return device.kind.lower()


def list_devices() -> BackendInfo:
    """Probe llama.cpp for available compute devices.

    Never raises: a missing binary or a failed probe is reported through
    `BackendInfo.error` so callers degrade to CPU *and say so*.
    """
    exe = llama_server_exe()
    info = BackendInfo(llama_server=str(exe))

    if not exe.is_file():
        info.error = f"llama-server not found at {exe} (run scripts/setup_windows.ps1)"
        return info

    try:
        proc = subprocess.run(
            [str(exe), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        info.error = f"device probe failed: {exc}"
        return info

    info.raw_output = (proc.stdout or "") + (proc.stderr or "")
    info.devices = _parse_devices(info.raw_output)
    info.device = _select(info.devices, prefer_cpu=False)
    info.kind = _classify(info.device)
    return info


@lru_cache(maxsize=1)
def detect(gpu_layers: int = 999) -> BackendInfo:
    """Detect the backend once per process, honouring KASALIX_BACKEND.

    `KASALIX_BACKEND=cpu` forces CPU inference even when a GPU is present,
    which the benchmark uses to produce an honest CPU-vs-CPU comparison.
    """
    from .config import SETTINGS

    if SETTINGS.backend == "cpu":
        info = list_devices()
        info.device = None
        info.kind = "cpu"
        info.gpu_layers = 0
        info.forced_cpu = True
        return info

    info = list_devices()
    if info.device is None:
        info.kind = "cpu"
        info.gpu_layers = 0
    else:
        info.gpu_layers = gpu_layers
    return info