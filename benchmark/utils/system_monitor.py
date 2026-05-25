"""
System monitor: polls GPU VRAM usage and KV-cache occupancy.

VRAM is sampled via pynvml (or nvidia-smi fallback) in a background thread.
KV-cache occupancy is read from vLLM's Prometheus /metrics endpoint when a
metrics_url is provided.  This gives an accurate picture of how much of the
pre-allocated KV-cache pool is actually in use — something nvidia-smi cannot
measure because vLLM pre-allocates the full pool at startup.

Usage:
    monitor = SystemMonitor(interval=1.0, metrics_url="http://localhost:8080")
    monitor.start()
    monitor.mark_idle()   # baseline snapshot before sending requests
    # ... run benchmark ...
    monitor.stop()
    result = monitor.get_result()
    # result.kv_cache_pct_idle  — % used at baseline
    # result.kv_cache_pct_peak  — max % observed during the run
"""

from __future__ import annotations

import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GPUSample:
    timestamp: float          # seconds since epoch
    gpu_index: int
    used_mib: float
    total_mib: float
    utilization_pct: float


@dataclass
class MonitorResult:
    samples: list[GPUSample] = field(default_factory=list)
    idle_mib: Optional[float] = None    # VRAM before inference starts
    peak_mib: Optional[float] = None    # max VRAM observed during inference
    kv_cache_growth_mib: Optional[float] = None  # peak - idle (VRAM proxy)
    kv_cache_pct_idle: Optional[float] = None    # % KV-cache blocks in use at baseline
    kv_cache_pct_peak: Optional[float] = None    # max % KV-cache blocks in use


def _query_nvidia_smi() -> list[GPUSample]:
    """Query all GPUs via nvidia-smi. Returns empty list on failure."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).decode()
    except Exception:
        return []

    samples = []
    now = time.time()
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            samples.append(
                GPUSample(
                    timestamp=now,
                    gpu_index=int(parts[0]),
                    used_mib=float(parts[1]),
                    total_mib=float(parts[2]),
                    utilization_pct=float(parts[3]),
                )
            )
        except ValueError:
            continue
    return samples


def _try_pynvml() -> list[GPUSample]:
    """Use pynvml if available for lower-overhead polling."""
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        samples = []
        now = time.time()
        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
            except Exception:
                util = 0.0
            samples.append(
                GPUSample(
                    timestamp=now,
                    gpu_index=i,
                    used_mib=mem.used / 1024**2,
                    total_mib=mem.total / 1024**2,
                    utilization_pct=float(util),
                )
            )
        return samples
    except Exception:
        return _query_nvidia_smi()


def _fetch_kv_cache_pct(metrics_url: str) -> Optional[float]:
    """
    Fetch KV-cache occupancy percentage from vLLM's /metrics endpoint.

    Returns a value in the range [0, 100], or None if unavailable.

    Strategy (tried in order, stops at first success):
    1. ``kv_cache_usage_perc`` — direct gauge [0, 1], present in most builds.
       Also matches the older ``gpu_cache_usage_perc`` name.
    2. ``num_blocks_gpu`` + ``num_free_blocks_gpu`` — block counts exposed by
       some builds; occupancy is ``(total - free) / total * 100``.
    """
    try:
        url = metrics_url.rstrip("/") + "/metrics"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            body = resp.read().decode("utf-8", errors="replace")

        total_blocks: Optional[float] = None
        free_blocks: Optional[float] = None

        for line in body.splitlines():
            if line.startswith("#"):
                continue

            # Strategy 1: direct usage fraction — matches both naming variants
            # seen across vLLM versions:
            #   vllm:kv_cache_usage_perc  (most builds)
            #   vllm:gpu_cache_usage_perc (some older builds)
            if "kv_cache_usage_perc{" in line or "gpu_cache_usage_perc{" in line:
                try:
                    return float(line.split()[-1]) * 100.0
                except ValueError:
                    pass

            # Strategy 2: compute from block counts
            # Match num_blocks_gpu but NOT num_free_blocks_gpu on the same pass
            if "num_free_blocks_gpu{" in line:
                try:
                    free_blocks = float(line.split()[-1])
                except ValueError:
                    pass
            elif "num_blocks_gpu{" in line:
                try:
                    total_blocks = float(line.split()[-1])
                except ValueError:
                    pass

        if total_blocks is not None and free_blocks is not None and total_blocks > 0:
            return (total_blocks - free_blocks) / total_blocks * 100.0

    except Exception:
        pass
    return None


class SystemMonitor:
    """
    Background polling monitor for VRAM and KV-cache occupancy.

    Parameters
    ----------
    interval : float
        Polling interval in seconds.
    metrics_url : str | None
        Base URL of the inference server (e.g. ``http://localhost:8080``).
        When set, the monitor also polls ``{metrics_url}/metrics`` on each
        tick to read ``vllm:gpu_cache_usage_perc``.
    """

    def __init__(self, interval: float = 1.0, metrics_url: str | None = None):
        self._interval = interval
        self._metrics_url = metrics_url
        self._result = MonitorResult()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._idle_snapshot: Optional[list[GPUSample]] = None
        self._kv_pct_samples: list[float] = []

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=self._interval * 3)

    def mark_idle(self) -> None:
        """Snapshot VRAM and KV-cache occupancy as the baseline."""
        self._idle_snapshot = _try_pynvml()
        if self._idle_snapshot:
            self._result.idle_mib = sum(s.used_mib for s in self._idle_snapshot)
        if self._metrics_url:
            pct = _fetch_kv_cache_pct(self._metrics_url)
            self._result.kv_cache_pct_idle = pct

    def _loop(self) -> None:
        while self._running:
            samples = _try_pynvml()
            self._result.samples.extend(samples)

            if self._metrics_url:
                pct = _fetch_kv_cache_pct(self._metrics_url)
                if pct is not None:
                    self._kv_pct_samples.append(pct)

            time.sleep(self._interval)

    def get_result(self) -> MonitorResult:
        result = self._result

        if result.samples:
            total_by_time: dict[float, float] = {}
            for s in result.samples:
                total_by_time.setdefault(s.timestamp, 0.0)
                total_by_time[s.timestamp] += s.used_mib
            peak = max(total_by_time.values())
            result.peak_mib = peak
            if result.idle_mib is not None:
                result.kv_cache_growth_mib = max(0.0, peak - result.idle_mib)

        if self._kv_pct_samples:
            result.kv_cache_pct_peak = max(self._kv_pct_samples)

        return result

    def get_gpu_utilization_summary(self) -> dict[int, dict[str, float]]:
        """Return mean and max GPU utilization per GPU index."""
        per_gpu: dict[int, list[float]] = {}
        for s in self._result.samples:
            per_gpu.setdefault(s.gpu_index, []).append(s.utilization_pct)
        return {
            idx: {
                "mean_util_pct": sum(vals) / len(vals),
                "max_util_pct": max(vals),
            }
            for idx, vals in per_gpu.items()
        }
