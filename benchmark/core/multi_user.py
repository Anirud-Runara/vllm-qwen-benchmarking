"""
Multi-user inference benchmark.

Sweeps concurrency levels (default 1, 2, 4, 8, 16, 32) across each requested
context size independently.  For each (context, concurrency) pair it fires one
wave of concurrent requests and records per-user and aggregate metrics.

Saturation / max-concurrency is derived per context size: the highest
concurrency level where error_rate < 1% AND aggregate TPS >= 70% of the peak
aggregate TPS seen for that context.  When the error rate first exceeds 1% the
context is considered saturated at the level below.

The result structure groups everything by context label so the exporter can
produce a clear per-context breakdown.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import httpx

from benchmark.core._request import RequestRecord, stream_request_async
from benchmark.core.stats import aggregate_throughput_tps, summarise_records
from benchmark.utils.prompt_generator import (
    CONTEXT_CONFIGS,
    PromptPair,
    build_prompt,
    get_prompt_pairs,
)
from benchmark.utils.system_monitor import MonitorResult, SystemMonitor

DEFAULT_CONCURRENCY_LEVELS = [1, 2, 4, 8, 16, 32]
DEFAULT_MULTI_CONTEXT_LABELS = ["1k", "8k", "32k", "64k", "128k"]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class MultiUserLevelResult:
    concurrency: int
    context_label: str
    records: list[RequestRecord] = field(default_factory=list)
    aggregate_tps: float = 0.0
    ttft_mean_ms: float = 0.0
    ttft_p99_ms: float = 0.0
    tps_mean: float = 0.0
    tps_p99: float = 0.0
    error_rate: float = 0.0
    monitor: Optional[MonitorResult] = None

    def summarise(self) -> None:
        stats = summarise_records(self.records)
        self.ttft_mean_ms = stats["ttft_mean_ms"]
        self.ttft_p99_ms = stats["ttft_p99_ms"]
        self.tps_mean = stats["tps_mean"]
        self.tps_p99 = stats["tps_p99"]
        self.error_rate = stats["error_rate"]
        self.aggregate_tps = aggregate_throughput_tps(self.records)


@dataclass
class MultiUserContextResult:
    """All concurrency levels for a single context size."""
    context_label: str
    levels: list[MultiUserLevelResult] = field(default_factory=list)
    max_concurrency: int = 0
    peak_aggregate_tps: float = 0.0

    def derive_max_concurrency(self, throughput_fraction: float = 0.70) -> None:
        """
        Highest concurrency with error_rate < 1% and aggregate TPS >= fraction
        of the peak.  If all levels pass, max_concurrency is the highest tested
        (meaning the true limit was not found within the sweep range).
        """
        self.peak_aggregate_tps = max(
            (lv.aggregate_tps for lv in self.levels if lv.error_rate < 0.01),
            default=0.0,
        )
        threshold = self.peak_aggregate_tps * throughput_fraction
        self.max_concurrency = 0
        for lv in sorted(self.levels, key=lambda x: x.concurrency):
            if lv.error_rate < 0.01 and lv.aggregate_tps >= threshold:
                self.max_concurrency = lv.concurrency


@dataclass
class MultiUserResult:
    """Full multi-user benchmark: one MultiUserContextResult per context size."""
    context_results: list[MultiUserContextResult] = field(default_factory=list)

    # Convenience accessor — first context result (1k) for summary line in main()
    @property
    def max_concurrency(self) -> int:
        if self.context_results:
            return self.context_results[0].max_concurrency
        return 0

    @property
    def peak_aggregate_tps(self) -> float:
        if self.context_results:
            return self.context_results[0].peak_aggregate_tps
        return 0.0

    # Backward-compat: levels from first context result
    @property
    def levels(self) -> list[MultiUserLevelResult]:
        if self.context_results:
            return self.context_results[0].levels
        return []


# ---------------------------------------------------------------------------
# Async execution helpers
# ---------------------------------------------------------------------------

async def _run_wave(
    base_url: str,
    model_name: str,
    concurrency: int,
    pair: PromptPair,
    max_tokens: int,
    timeout: float,
) -> list[RequestRecord]:
    """Fire `concurrency` requests simultaneously and return all records."""
    async with httpx.AsyncClient() as client:
        tasks = [
            stream_request_async(
                client=client,
                base_url=base_url,
                model_name=model_name,
                prompt=pair.user,
                max_tokens=max_tokens,
                timeout=timeout,
                system_prompt=pair.system,
            )
            for _ in range(concurrency)
        ]
        return await asyncio.gather(*tasks)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_multi_user_benchmark(
    base_url: str,
    model_name: str,
    concurrency_levels: list[int] | None = None,
    context_labels: list[str] | None = None,
    max_output_tokens: int = 512,
    request_timeout: float = 600.0,
    monitor_interval: float = 1.0,
    prompts_file: str | None = None,
) -> MultiUserResult:
    """
    Sweep concurrency levels across each context size.

    Parameters
    ----------
    concurrency_levels:
        Ordered list of concurrency values to test, e.g. [1, 2, 4, 8, 16, 32].
        The sweep stops early for a given context if the error rate exceeds 5%
        at any level (saturation detected).
    context_labels:
        Context sizes to test.  Defaults to all five sizes.
    prompts_file:
        Path to assignment_prompts.jsonl for realistic prompt profiles.
    """
    levels_list = sorted(set(concurrency_levels or DEFAULT_CONCURRENCY_LEVELS))
    ctx_labels = context_labels or DEFAULT_MULTI_CONTEXT_LABELS

    # Build one prompt per context size
    if prompts_file and Path(prompts_file).exists():
        prompt_map: dict[str, PromptPair] = get_prompt_pairs(ctx_labels, prompts_file)
        print(f"  [multi-user] Using JSONL prompts from {prompts_file}")
    else:
        prompt_map = {
            lbl: PromptPair(
                system="",
                user=build_prompt(CONTEXT_CONFIGS.get(lbl, 1_000)),
                profile="fallback",
                workload_type="generic",
            )
            for lbl in ctx_labels
        }

    result = MultiUserResult()

    for ctx_label in ctx_labels:
        pair = prompt_map[ctx_label]
        ctx_result = MultiUserContextResult(context_label=ctx_label)

        print(f"\n{'='*60}")
        print(
            f"  [multi-user] Context: {ctx_label}  |  "
            f"Profile: {pair.profile}  |  Levels: {levels_list}"
        )
        print(f"{'='*60}")

        for n in levels_list:
            print(f"\n  -- concurrency {n} --")

            level = MultiUserLevelResult(concurrency=n, context_label=ctx_label)
            monitor = SystemMonitor(interval=monitor_interval, metrics_url=base_url)
            monitor.start()
            monitor.mark_idle()

            records = asyncio.run(
                _run_wave(
                    base_url=base_url,
                    model_name=model_name,
                    concurrency=n,
                    pair=pair,
                    max_tokens=max_output_tokens,
                    timeout=request_timeout,
                )
            )

            for rec in records:
                rec.context_label = ctx_label
                rec.concurrency_level = n
                rec.scenario = "multi_user"
                level.records.append(rec)
                if rec.error:
                    print(f"  ERROR: {rec.error}")
                else:
                    print(
                        f"  OK  TTFT={rec.ttft_ms:.0f}ms  "
                        f"TPS={rec.tps:.1f}  tokens_in={rec.prompt_tokens}  "
                        f"tokens_out={rec.completion_tokens}"
                    )

            monitor.stop()
            level.monitor = monitor.get_result()
            level.summarise()
            ctx_result.levels.append(level)

            kv_str = ""
            if level.monitor and level.monitor.kv_cache_pct_peak is not None:
                kv_str = f"  KV%={level.monitor.kv_cache_pct_peak:.1f}"
            print(
                f"  Level [{ctx_label}@{n}]: agg_TPS={level.aggregate_tps:.1f}  "
                f"TTFT_mean={level.ttft_mean_ms:.0f}ms  err={level.error_rate:.1%}{kv_str}"
            )

            # Early stop: saturation detected (>5% error rate)
            if level.error_rate > 0.05:
                print(
                    f"  *** Saturation detected at concurrency {n} "
                    f"(error rate {level.error_rate:.1%}) — stopping sweep for {ctx_label} ***"
                )
                break

        ctx_result.derive_max_concurrency()
        print(
            f"\n  [{ctx_label}] Max concurrency: {ctx_result.max_concurrency}  "
            f"Peak agg TPS: {ctx_result.peak_aggregate_tps:.1f}"
        )
        result.context_results.append(ctx_result)

    return result
