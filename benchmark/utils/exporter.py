"""
Results exporter: writes benchmark output to CSV and JSON.

Output layout:
  results/<run_id>/
    summary.json
    single_user.csv
    multi_user.csv
    long_context.csv
    stability.csv
    vram_samples.csv
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from benchmark.core.long_context import LongContextResult
from benchmark.core.multi_user import MultiUserResult
from benchmark.core.single_user import SingleUserResult
from benchmark.core.stability import StabilityResult
from benchmark.utils.system_monitor import MonitorResult


@dataclass
class BenchmarkRunData:
    framework: str
    model_name: str
    single_user: list[SingleUserResult] = field(default_factory=list)
    multi_user: Optional[MultiUserResult] = None
    long_context: list[LongContextResult] = field(default_factory=list)
    stability: Optional[StabilityResult] = None


def _make_run_dir(results_root: str, framework: str) -> str:
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{framework}_{ts}"
    path = os.path.join(results_root, run_id)
    os.makedirs(path, exist_ok=True)
    return path


def _vram_metrics(monitor: Optional[MonitorResult]) -> dict[str, Any]:
    if not monitor:
        return {}
    return {
        "vram_idle_mib": round(monitor.idle_mib, 1) if monitor.idle_mib is not None else None,
        "vram_peak_mib": round(monitor.peak_mib, 1) if monitor.peak_mib is not None else None,
        "kv_cache_growth_mib": (
            round(monitor.kv_cache_growth_mib, 1)
            if monitor.kv_cache_growth_mib is not None
            else None
        ),
        # Accurate KV-cache occupancy from vLLM's /metrics endpoint
        "kv_cache_pct_idle": (
            round(monitor.kv_cache_pct_idle, 2)
            if monitor.kv_cache_pct_idle is not None
            else None
        ),
        "kv_cache_pct_peak": (
            round(monitor.kv_cache_pct_peak, 2)
            if monitor.kv_cache_pct_peak is not None
            else None
        ),
    }


def _write_request_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _collect_vram_rows(
    scenario: str,
    context_label: str,
    monitor: Optional[MonitorResult],
) -> list[dict]:
    rows = []
    if not monitor:
        return rows
    for sample in monitor.samples:
        rows.append(
            {
                "scenario": scenario,
                "context_label": context_label,
                "timestamp": round(sample.timestamp, 3),
                "gpu_index": sample.gpu_index,
                "used_mib": round(sample.used_mib, 1),
                "total_mib": round(sample.total_mib, 1),
                "utilization_pct": round(sample.utilization_pct, 1),
            }
        )
    return rows


def export_results(
    data: BenchmarkRunData,
    results_root: str = "results",
) -> str:
    """Persist all scenario results. Returns run directory path."""
    run_dir = _make_run_dir(results_root, data.framework)

    summary: dict[str, Any] = {
        "framework": data.framework,
        "model": data.model_name,
        "run_utc": datetime.utcnow().isoformat() + "Z",
        "scenarios": {},
    }

    vram_rows: list[dict] = []

    # ── single_user ───────────────────────────────────────────────────────────
    if data.single_user:
        su_rows = []
        su_scenarios = []
        for r in data.single_user:
            su_scenarios.append(
                {
                    "scenario": "single_user",
                    "context": r.context_label,
                    "repetitions": len(r.records),
                    "metrics": {
                        "ttft_mean_ms": round(r.ttft_mean_ms, 2),
                        "ttft_p99_ms": round(r.ttft_p99_ms, 2),
                        "tps_mean": round(r.tps_mean, 4),
                        "tps_p99": round(r.tps_p99, 4),
                        "error_rate": round(r.error_rate, 4),
                        "latency_cv": round(r.latency_cv, 4),
                        **_vram_metrics(r.monitor),
                    },
                }
            )
            vram_rows.extend(_collect_vram_rows("single_user", r.context_label, r.monitor))
            for idx, rec in enumerate(r.records):
                su_rows.append(
                    {
                        "context_label": rec.context_label,
                        "repetition": idx + 1,
                        "prompt_tokens": rec.prompt_tokens,
                        "completion_tokens": rec.completion_tokens,
                        "ttft_ms": round(rec.ttft_ms, 3),
                        "total_latency_ms": round(rec.total_latency_ms, 3),
                        "tps": round(rec.tps, 4),
                        "error": rec.error or "",
                    }
                )
        summary["scenarios"]["single_user"] = su_scenarios
        _write_request_csv(os.path.join(run_dir, "single_user.csv"), su_rows)

    # ── multi_user ────────────────────────────────────────────────────────────
    if data.multi_user:
        mu = data.multi_user
        mu_rows: list[dict] = []
        ctx_summaries = []

        for ctx_r in mu.context_results:
            level_summaries = []
            for lv in ctx_r.levels:
                level_summaries.append(
                    {
                        "concurrency": lv.concurrency,
                        "aggregate_tps": round(lv.aggregate_tps, 4),
                        "ttft_mean_ms": round(lv.ttft_mean_ms, 2),
                        "ttft_p99_ms": round(lv.ttft_p99_ms, 2),
                        "tps_mean": round(lv.tps_mean, 4),
                        "tps_p99": round(lv.tps_p99, 4),
                        "error_rate": round(lv.error_rate, 4),
                        **_vram_metrics(lv.monitor),
                    }
                )
                vram_rows.extend(
                    _collect_vram_rows(
                        "multi_user",
                        f"{ctx_r.context_label}_conc{lv.concurrency}",
                        lv.monitor,
                    )
                )
                for idx, rec in enumerate(lv.records):
                    mu_rows.append(
                        {
                            "context_label": ctx_r.context_label,
                            "concurrency": lv.concurrency,
                            "request_index": idx + 1,
                            "prompt_tokens": rec.prompt_tokens,
                            "completion_tokens": rec.completion_tokens,
                            "ttft_ms": round(rec.ttft_ms, 3),
                            "total_latency_ms": round(rec.total_latency_ms, 3),
                            "tps": round(rec.tps, 4),
                            "error": rec.error or "",
                        }
                    )
            ctx_summaries.append(
                {
                    "context": ctx_r.context_label,
                    "max_concurrency": ctx_r.max_concurrency,
                    "peak_aggregate_tps": round(ctx_r.peak_aggregate_tps, 4),
                    "levels": level_summaries,
                }
            )

        summary["scenarios"]["multi_user"] = ctx_summaries
        _write_request_csv(os.path.join(run_dir, "multi_user.csv"), mu_rows)

    # ── long_context ──────────────────────────────────────────────────────────
    if data.long_context:
        lc_rows = []
        lc_scenarios = []
        for r in data.long_context:
            lc_scenarios.append(
                {
                    "scenario": "long_context",
                    "context": r.context_label,
                    "repetitions": len(r.records),
                    "metrics": {
                        "ttft_mean_ms": round(r.ttft_mean_ms, 2),
                        "ttft_p99_ms": round(r.ttft_p99_ms, 2),
                        "tps_mean": round(r.tps_mean, 4),
                        "tps_p99": round(r.tps_p99, 4),
                        "error_rate": round(r.error_rate, 4),
                        "latency_cv": round(r.latency_cv, 4),
                        **_vram_metrics(r.monitor),
                    },
                }
            )
            vram_rows.extend(_collect_vram_rows("long_context", r.context_label, r.monitor))
            for idx, rec in enumerate(r.records):
                lc_rows.append(
                    {
                        "context_label": rec.context_label,
                        "repetition": idx + 1,
                        "completion_tokens": rec.completion_tokens,
                        "ttft_ms": round(rec.ttft_ms, 3),
                        "total_latency_ms": round(rec.total_latency_ms, 3),
                        "tps": round(rec.tps, 4),
                        "error": rec.error or "",
                    }
                )
        summary["scenarios"]["long_context"] = lc_scenarios
        _write_request_csv(os.path.join(run_dir, "long_context.csv"), lc_rows)

    # ── stability ─────────────────────────────────────────────────────────────
    if data.stability:
        st = data.stability
        st_rows = []
        bucket_summaries = []
        for b in st.buckets:
            bucket_summaries.append(
                {
                    "bucket_index": b.bucket_index,
                    "requests": len(b.records),
                    "ttft_mean_ms": round(b.ttft_mean_ms, 2),
                    "tps_mean": round(b.tps_mean, 4),
                    "error_rate": round(b.error_rate, 4),
                    "total_completion_tokens": b.total_completion_tokens,
                    "vram_peak_mib": b.vram_peak_mib,
                }
            )
            for idx, rec in enumerate(b.records):
                st_rows.append(
                    {
                        "bucket_index": b.bucket_index,
                        "request_index": idx + 1,
                        "completion_tokens": rec.completion_tokens,
                        "ttft_ms": round(rec.ttft_ms, 3),
                        "total_latency_ms": round(rec.total_latency_ms, 3),
                        "tps": round(rec.tps, 4),
                        "error": rec.error or "",
                    }
                )
        vram_rows.extend(_collect_vram_rows("stability", "sustained", st.monitor))
        summary["scenarios"]["stability"] = {
            "duration_seconds": st.duration_seconds,
            "concurrency": st.concurrency,
            "verdict": st.verdict,
            "latency_cv_across_buckets": round(st.latency_cv_across_buckets, 4),
            "max_bucket_error_rate": round(st.max_bucket_error_rate, 4),
            "total_requests": st.total_requests,
            "total_errors": st.total_errors,
            **_vram_metrics(st.monitor),
            "buckets": bucket_summaries,
        }
        _write_request_csv(os.path.join(run_dir, "stability.csv"), st_rows)

    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    _write_request_csv(os.path.join(run_dir, "vram_samples.csv"), vram_rows)

    print(f"\nResults written to: {run_dir}")
    for name in ("summary.json", "single_user.csv", "multi_user.csv", "long_context.csv", "stability.csv", "vram_samples.csv"):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            print(f"  {name}")
    return run_dir
