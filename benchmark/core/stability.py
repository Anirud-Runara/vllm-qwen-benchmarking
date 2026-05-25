"""
Sustained throughput / runtime stability benchmark.

Keeps fixed concurrency for a wall-clock duration, records per-minute buckets.
PASS if latency CV across buckets < 0.3 and no bucket has error_rate > 5%.

When a prompts_file is supplied, the ``sustained_throughput`` JSONL profile is
used; otherwise the legacy 1k filler prompt is used as fallback.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import httpx

from benchmark.core._request import RequestRecord, stream_request_async
from benchmark.core.stats import summarise_records
from benchmark.utils.prompt_generator import (
    PromptPair,
    build_prompt,
    get_scenario_prompt_pair,
)
from benchmark.utils.system_monitor import MonitorResult, SystemMonitor

STABILITY_PROMPT_TOKENS = 1_000
BUCKET_SECONDS = 60


@dataclass
class StabilityBucket:
    bucket_index: int
    start_time: float
    end_time: float
    records: list[RequestRecord] = field(default_factory=list)
    ttft_mean_ms: float = 0.0
    tps_mean: float = 0.0
    error_rate: float = 0.0
    total_completion_tokens: int = 0
    vram_peak_mib: Optional[float] = None

    def summarise(self) -> None:
        stats = summarise_records(self.records)
        self.ttft_mean_ms = stats["ttft_mean_ms"]
        self.tps_mean = stats["tps_mean"]
        self.error_rate = stats["error_rate"]
        self.total_completion_tokens = sum(
            r.completion_tokens for r in self.records if r.error is None
        )


@dataclass
class StabilityResult:
    duration_seconds: float
    concurrency: int
    buckets: list[StabilityBucket] = field(default_factory=list)
    monitor: Optional[MonitorResult] = None
    latency_cv_across_buckets: float = 0.0
    max_bucket_error_rate: float = 0.0
    verdict: str = "FAIL"
    total_requests: int = 0
    total_errors: int = 0

    def evaluate(self) -> None:
        latencies = [
            statistics.mean([r.total_latency_ms for r in b.records if r.error is None])
            for b in self.buckets
            if any(r.error is None for r in b.records)
        ]
        if len(latencies) > 1:
            mean_lat = statistics.mean(latencies)
            self.latency_cv_across_buckets = (
                statistics.stdev(latencies) / mean_lat if mean_lat else 0.0
            )
        self.max_bucket_error_rate = max((b.error_rate for b in self.buckets), default=0.0)
        self.total_requests = sum(len(b.records) for b in self.buckets)
        self.total_errors = sum(
            1 for b in self.buckets for r in b.records if r.error is not None
        )
        if self.latency_cv_across_buckets < 0.3 and self.max_bucket_error_rate <= 0.05:
            self.verdict = "PASS"
        else:
            self.verdict = "FAIL"


async def _one_request(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
    pair: PromptPair,
    max_tokens: int,
    timeout: float,
) -> RequestRecord:
    return await stream_request_async(
        client=client,
        base_url=base_url,
        model_name=model_name,
        prompt=pair.user,
        max_tokens=max_tokens,
        timeout=timeout,
        system_prompt=pair.system,
    )


async def _sustain_loop(
    base_url: str,
    model_name: str,
    pair: PromptPair,
    max_tokens: int,
    timeout: float,
    concurrency: int,
    duration_seconds: float,
    buckets: list[StabilityBucket],
    stop_event: asyncio.Event,
) -> None:
    bucket_idx = 0
    bucket_start = time.time()
    run_start = bucket_start

    async with httpx.AsyncClient() as client:
        while not stop_event.is_set():
            now = time.time()
            if now - run_start >= duration_seconds:
                break
            if now - bucket_start >= BUCKET_SECONDS:
                bucket_idx += 1
                bucket_start = now

            while len(buckets) <= bucket_idx:
                buckets.append(
                    StabilityBucket(
                        bucket_index=len(buckets),
                        start_time=time.time(),
                        end_time=time.time(),
                    )
                )
            buckets[bucket_idx].end_time = now

            tasks = [
                _one_request(client, base_url, model_name, pair, max_tokens, timeout)
                for _ in range(concurrency)
            ]
            records = await asyncio.gather(*tasks)
            for rec in records:
                rec.context_label = "1k"
                rec.concurrency_level = concurrency
                rec.scenario = "stability"
                buckets[bucket_idx].records.append(rec)

            await asyncio.sleep(0.1)


def run_stability_benchmark(
    base_url: str,
    model_name: str,
    duration_seconds: float = 300.0,
    concurrency: int = 8,
    max_output_tokens: int = 256,
    request_timeout: float = 600.0,
    monitor_interval: float = 1.0,
    prompts_file: str | None = None,
) -> StabilityResult:
    """
    Parameters
    ----------
    prompts_file:
        Path to ``assignment_prompts.jsonl``.  When provided, the
        ``sustained_throughput`` profile is used for all stability requests.
    """
    print(f"\n{'='*60}")
    print(f"  [stability] Duration: {duration_seconds}s  Concurrency: {concurrency}")
    print(f"{'='*60}")

    if prompts_file and Path(prompts_file).exists():
        pair = get_scenario_prompt_pair("stability", prompts_file, STABILITY_PROMPT_TOKENS)
        print(f"  [stability] Using JSONL profile: {pair.profile}")
    else:
        pair = PromptPair(
            system="",
            user=build_prompt(STABILITY_PROMPT_TOKENS),
            profile="fallback",
            workload_type="generic",
        )

    result = StabilityResult(duration_seconds=duration_seconds, concurrency=concurrency)
    buckets: list[StabilityBucket] = []
    stop_event = asyncio.Event()

    monitor = SystemMonitor(interval=monitor_interval, metrics_url=base_url)
    monitor.start()
    monitor.mark_idle()

    async def _run() -> None:
        task = asyncio.create_task(
            _sustain_loop(
                base_url,
                model_name,
                pair,
                max_output_tokens,
                request_timeout,
                concurrency,
                duration_seconds,
                buckets,
                stop_event,
            )
        )
        await asyncio.sleep(duration_seconds)
        stop_event.set()
        await task

    asyncio.run(_run())

    monitor.stop()
    result.monitor = monitor.get_result()
    result.buckets = buckets

    for b in result.buckets:
        b.summarise()
        if result.monitor and result.monitor.peak_mib:
            b.vram_peak_mib = result.monitor.peak_mib
        kv_str = ""
        if result.monitor and result.monitor.kv_cache_pct_peak is not None:
            kv_str = f"  KV%={result.monitor.kv_cache_pct_peak:.1f}"
        print(
            f"  Bucket {b.bucket_index}: requests={len(b.records)}  "
            f"err={b.error_rate:.1%}  TTFT_mean={b.ttft_mean_ms:.0f}ms  "
            f"TPS_mean={b.tps_mean:.2f}{kv_str}"
        )

    result.evaluate()
    print(f"\n  Stability verdict: {result.verdict}")
    print(f"  Latency CV across buckets: {result.latency_cv_across_buckets:.3f}")
    print(f"  Max bucket error rate: {result.max_bucket_error_rate:.1%}")
    return result
