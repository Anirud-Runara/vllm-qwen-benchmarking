"""Shared statistics helpers for benchmark modules."""

from __future__ import annotations

import statistics
from typing import Optional

from benchmark.core._request import RequestRecord


def percentile(data: list[float], pct: int) -> float:
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = (pct / 100) * (len(sorted_data) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(sorted_data) - 1)
    frac = idx - lo
    return sorted_data[lo] * (1 - frac) + sorted_data[hi] * frac


def summarise_records(records: list[RequestRecord]) -> dict[str, float]:
    """Compute TTFT/TPS mean/P99, error rate, and latency CV from request records."""
    good = [r for r in records if r.error is None]
    out: dict[str, float] = {
        "ttft_mean_ms": 0.0,
        "ttft_p99_ms": 0.0,
        "tps_mean": 0.0,
        "tps_p99": 0.0,
        "error_rate": (len(records) - len(good)) / max(len(records), 1),
        "latency_cv": 0.0,
    }
    if not good:
        return out

    ttfts = [r.ttft_ms for r in good]
    tpss = [r.tps for r in good]
    latencies = [r.total_latency_ms for r in good]

    out["ttft_mean_ms"] = statistics.mean(ttfts)
    out["ttft_p99_ms"] = percentile(ttfts, 99)
    out["tps_mean"] = statistics.mean(tpss)
    out["tps_p99"] = percentile(tpss, 99)
    if len(latencies) > 1:
        mean_lat = statistics.mean(latencies)
        out["latency_cv"] = statistics.stdev(latencies) / mean_lat if mean_lat else 0.0
    return out


def aggregate_throughput_tps(records: list[RequestRecord]) -> float:
    """System-wide tokens/sec: total completion tokens / wall-clock span of the batch."""
    good = [r for r in records if r.error is None and r.completion_tokens > 0]
    if not good:
        return 0.0
    total_tokens = sum(r.completion_tokens for r in good)
    # Approximate batch wall time as max individual latency (concurrent requests)
    wall_s = max(r.total_latency_ms for r in good) / 1000.0
    if wall_s <= 0:
        return 0.0
    return total_tokens / wall_s
