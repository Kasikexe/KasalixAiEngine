"""Measurement for the benchmark: latency, throughput, and resource peaks.

Three ideas drive the design.

*Measure what the user feels.* Time to first token and steady-state decode rate
are what make a chat feel fast or slow. Prefill rate matters too, because a
long prompt is the first thing to stall on.

*Prefer the backend's own numbers when it has them.* llama.cpp and Ollama both
report per-stage timings derived from internal counters; those are more accurate
than wall-clock arithmetic around a socket. They are recorded when present and
fall back to client-side measurement otherwise.

*Sample resources while the request runs.* Peak RSS and VRAM are transient: by
the time the response is complete the allocator has often already given memory
back, so they must be polled during the request, not after it.

VRAM on an AMD card under Windows has no cheap portable counter, so it is
best-effort and labelled as such. A missing number is reported as missing, never
as zero.
"""

from __future__ import annotations

import asyncio
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Any

try:  # psutil is a declared dependency, but a missing install must not kill the run
    import psutil
except ImportError:  # pragma: no cover - exercised only on a broken environment
    psutil = None  # type: ignore[assignment]

SAMPLE_INTERVAL_S = 0.05
"""How often to poll resident memory while a request is in flight. Cheap: it is an in-process read."""

VRAM_SAMPLE_INTERVAL_S = 5.0
"""How often to poll GPU memory, process-wide rather than per request.

Deliberately far slower than RSS. The Windows GPU counters are only reachable by
spawning a `powershell` process, and that spawn competes for CPU with the
inference being measured: an early version of this file did it every 50 ms and
dragged decode from ~240 tok/s to ~4. Peak VRAM for a resident model is
essentially constant across requests, so a few samples per run tell us what we
need without perturbing the thing being measured.
"""

NAMED_PROCESS_SAMPLE_INTERVAL_S = 1.0
"""How often to scan the system process table for an out-of-tree serving process.

Also far slower than the cheap self-tree read. `psutil.process_iter` over every
process on Windows is expensive, and running it at the 50 ms RSS cadence
depressed the engine under test by roughly 5x - Ollama fell from ~167 tok/s to
~32 tok/s when this was added. One second is plenty: an out-of-tree daemon's
memory does not move meaningfully inside a single request.
"""

_VRAM_LAST_SAMPLE = 0.0
_VRAM_LOCK: Any = None


def _vram_lock() -> Any:
    """Lazily created asyncio.Lock, so importing this module needs no loop."""
    global _VRAM_LOCK
    if _VRAM_LOCK is None:
        _VRAM_LOCK = asyncio.Lock()
    return _VRAM_LOCK


def _claim_vram_slot() -> bool:
    """Return True if this caller may run a VRAM probe right now.

    A module-level timestamp keeps the rate limit across every sampler in the
    process, so N concurrent requests still produce at most one probe per
    interval rather than one each.
    """
    global _VRAM_LAST_SAMPLE, _VRAM_LOCK
    now = time.monotonic()
    if now - _VRAM_LAST_SAMPLE < VRAM_SAMPLE_INTERVAL_S:
        return False
    _VRAM_LAST_SAMPLE = now
    return True


@dataclass
class RequestMetrics:
    """One measured request."""

    engine: str
    model: str
    prompt_id: str = ""
    run_index: int = 0
    mode: str = "warm"
    """`cold` (fresh process/model) or `warm` (model already resident)."""

    ttft_ms: float | None = None
    """Time to first token, measured client-side."""

    total_ms: float = 0.0
    decode_tokens_per_second: float | None = None
    """Steady-state generation rate."""

    prefill_tokens_per_second: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0

    backend_reported_decode_tps: float | None = None
    """The backend's own rate, when it reports one. Authoritative if present."""

    backend_reported_prefill_tps: float | None = None

    peak_rss_mb: float | None = None
    """Peak resident memory of the engine process tree, in MiB."""

    peak_vram_mb: float | None = None
    """Best-effort dedicated GPU memory high-water mark, in MiB."""

    backend: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("ttft_ms", "total_ms", "decode_tokens_per_second", "prefill_tokens_per_second"):
            if data.get(key) is not None:
                data[key] = round(float(data[key]), 3)
        for key in ("peak_rss_mb", "peak_vram_mb"):
            if data.get(key) is not None:
                data[key] = round(float(data[key]), 1)
        return data


def _process_tree_rss_mb(pid: int) -> float | None:
    """Resident memory of a process and its children, in MiB."""
    if psutil is None:
        return None
    try:
        parent = psutil.Process(pid)
        processes = [parent, *parent.children(recursive=True)]
    except (psutil.Error, OSError):
        return None

    total = 0.0
    seen = False
    for process in processes:
        try:
            total += process.memory_info().rss
            seen = True
        except (psutil.Error, OSError):
            continue
    return total / (1024 * 1024) if seen else None


def _named_processes_rss_mb(names: tuple[str, ...]) -> float:
    """Resident memory of every process whose name contains one of `names`, in MiB.

    Ollama runs inference in a long-lived daemon that is not a child of the
    benchmark process. Measuring only our own tree would therefore report tens
    of megabytes for Ollama against more than a gigabyte for our engine, which
    would be an artefact of process topology rather than a real difference. Both
    engines have their serving processes counted, or neither does.
    """
    if psutil is None or not names:
        return 0.0
    total = 0.0
    lowered = tuple(name.lower() for name in names)
    for process in psutil.process_iter(["name", "memory_info"]):
        try:
            process_name = (process.info.get("name") or "").lower()
            if not any(name in process_name for name in lowered):
                continue
            total += process.info["memory_info"].rss
        except (psutil.Error, OSError, KeyError):
            continue
    return total / (1024 * 1024)


def _vram_via_rocm_smi() -> float | None:
    """Dedicated VRAM in use, via rocm-smi if the user happens to have it."""
    try:
        proc = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    import json

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    for key, value in data.items():
        if "used" in key.lower():
            return float(value) / (1024 * 1024)
    return None


def _footprint_rss_mb(pid: int, extra_names: tuple[str, ...] = ()) -> float | None:
    """Total memory footprint of one engine, in MiB.

    Combines our own process tree with any separately-running serving process
    belonging to the engine under test. `extra_names` is expected to be empty on
    the cheap path; the caller adds out-of-tree memory on the slower cadence.
    """
    own = _process_tree_rss_mb(pid)
    extra = _named_processes_rss_mb(extra_names) if extra_names else 0.0
    if own is None:
        return extra or None
    return own + extra


def _vram_via_task_manager() -> float | None:
    """Total GPU memory in use across all adapters, via the Windows performance counters.

    This is not per-adapter and it covers all GPUs, so it is an upper bound. It
    is reported as `vram_source: windows_gpu_counters` so a reader knows the
    number is approximate. It also costs a process spawn, so the caller throttles
    it - see `VRAM_SAMPLE_INTERVAL_S`.
    """
    if platform.system() != "Windows":
        return None
    command = (
        "$c = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' "
        "-ErrorAction Stop).CounterSamples; "
        "[math]::Round(($c | Measure-Object -Property CookedValue -Sum).Sum / 1MB, 0)"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return None


def sample_vram() -> tuple[float | None, str]:
    """Best-effort dedicated VRAM in MiB, with the method that produced it."""
    value = _vram_via_rocm_smi()
    if value is not None:
        return value, "rocm-smi"
    value = _vram_via_task_manager()
    if value is not None:
        return value, "windows_gpu_counters"
    return None, "unavailable"


class ResourceSampler:
    """Polls RSS and VRAM on a background task while a request runs.

    Used as an async context manager so a measurement can never be forgotten on
    an error path.

    `extra_process_names` names any serving process that runs outside our tree.
    Ollama's daemon is the reason this exists; see `_named_processes_rss_mb`.
    """

    def __init__(self, pid: int | None = None, extra_process_names: tuple[str, ...] = ()) -> None:
        self.pid = pid or os.getpid()
        self.extra_process_names = extra_process_names
        self.peak_rss_mb: float | None = None
        self.peak_vram_mb: float | None = None
        self.vram_source: str = "unavailable"
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()

    async def _run(self) -> None:
        last_named = 0.0
        while not self._stop.is_set():
            # Our own tree is an in-process read, so it can run at full rate.
            own = _process_tree_rss_mb(self.pid)
            if own is not None:
                self.peak_rss_mb = own if self.peak_rss_mb is None else max(self.peak_rss_mb, own)

            # The system-wide scan is expensive; run it on its own slow cadence
            # and fold it into the same peak.
            now = time.monotonic()
            if self.extra_process_names and now - last_named >= NAMED_PROCESS_SAMPLE_INTERVAL_S:
                last_named = now
                footprint = _footprint_rss_mb(self.pid, self.extra_process_names)
                if footprint is not None:
                    self.peak_rss_mb = max(self.peak_rss_mb or 0.0, footprint)

            if _claim_vram_slot():
                # Runs in a worker thread on purpose. The Windows counter path
                # shells out to PowerShell and `subprocess.run` is blocking; on
                # the event loop it stalled the very request being measured and
                # inflated TTFT by well over a second.
                async with _vram_lock():
                    vram, source = await asyncio.to_thread(sample_vram)
                if vram is not None:
                    self.peak_vram_mb = (
                        vram if self.peak_vram_mb is None else max(self.peak_vram_mb, vram)
                    )
                    self.vram_source = source

            try:
                await asyncio.wait_for(self._stop.wait(), timeout=SAMPLE_INTERVAL_S)
            except asyncio.TimeoutError:
                continue

    async def __aenter__(self) -> ResourceSampler:
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self._stop.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=2.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()
            self._task = None
        # One final synchronous reading: the loop may not have run at all for a
        # very fast request.
        if self.peak_rss_mb is None:
            self.peak_rss_mb = _footprint_rss_mb(self.pid, self.extra_process_names)


async def measure_stream(
    provider: Any,
    prompt: str,
    params: Any,
    *,
    engine: str,
    model: str,
    prompt_id: str = "",
    run_index: int = 0,
    mode: str = "warm",
    pid: int | None = None,
    backend: dict[str, Any] | None = None,
    extra_process_names: tuple[str, ...] = (),
) -> tuple[RequestMetrics, str, str]:
    """Run one streamed request while sampling resources.

    Returns `(metrics, text, reasoning)` so the quality module can score the
    exact output whose latency was measured.
    """
    from engine.providers.base import ChatMessage

    metrics = RequestMetrics(
        engine=engine, model=model, prompt_id=prompt_id, run_index=run_index, mode=mode
    )

    pieces: list[str] = []
    reasoning: list[str] = []
    usage: dict[str, Any] = {}
    started = time.perf_counter()
    first_token_at: float | None = None

    async with ResourceSampler(pid, extra_process_names) as sampler:
        try:
            async for chunk in provider.stream(ChatMessage(role="user", content=prompt), params):
                if first_token_at is None and (chunk.text or chunk.reasoning):
                    first_token_at = time.perf_counter()
                if chunk.text:
                    pieces.append(chunk.text)
                if chunk.reasoning:
                    reasoning.append(chunk.reasoning)
                if chunk.raw:
                    usage.update(chunk.raw)
        except Exception as exc:  # noqa: BLE001 - recorded, then re-raised by caller
            metrics.error = f"{type(exc).__name__}: {exc}"
            metrics.total_ms = (time.perf_counter() - started) * 1000
            metrics.peak_rss_mb = sampler.peak_rss_mb
            metrics.peak_vram_mb = sampler.peak_vram_mb
            if backend:
                metrics.backend = backend
            return metrics, "".join(pieces), "".join(reasoning)

    ended = time.perf_counter()
    metrics.total_ms = (ended - started) * 1000
    if first_token_at is not None:
        metrics.ttft_ms = (first_token_at - started) * 1000

    metrics.prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    metrics.completion_tokens = completion_tokens

    decode_start = first_token_at or started
    decode_seconds = ended - decode_start
    if completion_tokens and decode_seconds > 0:
        metrics.decode_tokens_per_second = completion_tokens / decode_seconds

    backend_decode = usage.get("predicted_per_second")
    backend_prefill = usage.get("prompt_per_second")
    metrics.backend_reported_decode_tps = float(backend_decode) if backend_decode else None
    metrics.backend_reported_prefill_tps = float(backend_prefill) if backend_prefill else None
    metrics.prefill_tokens_per_second = (
        metrics.backend_reported_prefill_tps or metrics.prefill_tokens_per_second
    )

    metrics.peak_rss_mb = sampler.peak_rss_mb
    metrics.peak_vram_mb = sampler.peak_vram_mb
    if backend:
        metrics.backend = backend

    return metrics, "".join(pieces), "".join(reasoning)


def measure_cold_start(load_ms: float, model: str) -> dict[str, Any]:
    """Cold start is time-to-ready for a model that was not resident."""
    return {"model": model, "cold_start_ms": load_ms}


def median(values: list[float]) -> float | None:
    """Median of the finite values, or None when there are none."""
    finite = [v for v in values if v is not None and v == v]
    if not finite:
        return None
    ordered = sorted(finite)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def summarise(runs: list[RequestMetrics]) -> dict[str, Any]:
    """Aggregate repeated runs of the same prompt into medians and a spread.

    The median is the headline because a single slow run (a background process,
    a thermal dip) should not define the result. The full range is kept so an
    unstable engine cannot hide behind a good median.
    """
    if not runs:
        return {}

    def collect(field_name: str) -> list[float]:
        return [getattr(run, field_name) for run in runs if getattr(run, field_name) is not None]

    def stats(field_name: str) -> dict[str, float | None]:
        values = collect(field_name)
        return {
            "median": median(values),
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "n": len(values),
        }

    return {
        "ttft_ms": stats("ttft_ms"),
        "total_ms": stats("total_ms"),
        "decode_tokens_per_second": stats("decode_tokens_per_second"),
        "backend_decode_tps": stats("backend_reported_decode_tps"),
        "prefill_tokens_per_second": stats("prefill_tokens_per_second"),
        "peak_rss_mb": stats("peak_rss_mb"),
        "peak_vram_mb": stats("peak_vram_mb"),
        "runs": len(runs),
        "errors": sum(1 for run in runs if run.error),
    }