"""
Long-context evaluation: 32k and 64k single-user runs (128k is covered in single_user).

When a prompts_file is supplied, context sizes are mapped to the most
appropriate JSONL profile (synthetic_code_context for 32k,
long_context_code_review for 64k).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import httpx

from benchmark.core._request import RequestRecord, stream_request
from benchmark.core.stats import summarise_records
from benchmark.utils.prompt_generator import (
    LONG_CONTEXT_CONTEXTS,
    PromptPair,
    get_prompt_pairs,
    get_prompts,
)
from benchmark.utils.system_monitor import MonitorResult, SystemMonitor


@dataclass
class LongContextResult:
    context_label: str
    records: list[RequestRecord] = field(default_factory=list)
    ttft_mean_ms: float = 0.0
    ttft_p99_ms: float = 0.0
    tps_mean: float = 0.0
    tps_p99: float = 0.0
    error_rate: float = 0.0
    latency_cv: float = 0.0
    monitor: Optional[MonitorResult] = None

    def summarise(self) -> None:
        stats = summarise_records(self.records)
        self.ttft_mean_ms = stats["ttft_mean_ms"]
        self.ttft_p99_ms = stats["ttft_p99_ms"]
        self.tps_mean = stats["tps_mean"]
        self.tps_p99 = stats["tps_p99"]
        self.error_rate = stats["error_rate"]
        self.latency_cv = stats["latency_cv"]


def run_long_context_benchmark(
    base_url: str,
    model_name: str,
    repetitions: int = 3,
    max_output_tokens: int = 512,
    request_timeout: float = 1200.0,
    monitor_interval: float = 1.0,
    context_labels: list[str] | None = None,
    prompts_file: str | None = None,
) -> list[LongContextResult]:
    """
    Parameters
    ----------
    prompts_file:
        Path to ``assignment_prompts.jsonl``.  When provided, realistic
        long-context profiles are used instead of generic filler text.
    """
    labels = context_labels or list(LONG_CONTEXT_CONTEXTS)

    if prompts_file and Path(prompts_file).exists():
        prompt_map: dict[str, PromptPair] = get_prompt_pairs(labels, prompts_file)
        print(f"  [long-context] Using JSONL prompts from {prompts_file}")
    else:
        legacy = get_prompts(labels)
        prompt_map = {
            lbl: PromptPair(system="", user=txt, profile="fallback", workload_type="generic")
            for lbl, txt in legacy.items()
        }

    results: list[LongContextResult] = []

    with httpx.Client() as client:
        for label, pair in prompt_map.items():
            print(f"\n{'='*60}")
            print(
                f"  [long-context] Context: {label}  |  "
                f"Profile: {pair.profile}  |  Repetitions: {repetitions}"
            )
            print(f"{'='*60}")

            result = LongContextResult(context_label=label)
            monitor = SystemMonitor(interval=monitor_interval, metrics_url=base_url)
            monitor.start()

            # Silent warm-up: primes CUDA kernels for this context length.
            # mark_idle() is called after so the VRAM baseline is post-warmup.
            print(f"  Warming up [{label}] ...", end=" ", flush=True)
            _wu = stream_request(
                client=client,
                base_url=base_url,
                model_name=model_name,
                prompt=pair.user,
                max_tokens=max_output_tokens,
                timeout=request_timeout,
                system_prompt=pair.system,
            )
            if _wu.error:
                print(f"warn: {_wu.error}")
            else:
                print(f"done  (TTFT={_wu.ttft_ms:.0f}ms, discarded)")

            monitor.mark_idle()

            for i in range(repetitions):
                print(f"  Request {i+1}/{repetitions} ...", end=" ", flush=True)
                record = stream_request(
                    client=client,
                    base_url=base_url,
                    model_name=model_name,
                    prompt=pair.user,
                    max_tokens=max_output_tokens,
                    timeout=request_timeout,
                    system_prompt=pair.system,
                )
                record.context_label = label
                record.scenario = "long_context"
                result.records.append(record)

                if record.error:
                    print(f"ERROR: {record.error}")
                else:
                    print(
                        f"TTFT={record.ttft_ms:.0f}ms  "
                        f"TPS={record.tps:.1f}  "
                        f"tokens_out={record.completion_tokens}"
                    )

            monitor.stop()
            result.monitor = monitor.get_result()
            result.summarise()
            results.append(result)

            print(f"\n  Summary [{label}]:")
            print(f"    TTFT mean={result.ttft_mean_ms:.0f}ms  P99={result.ttft_p99_ms:.0f}ms")
            print(f"    TPS  mean={result.tps_mean:.2f}  P99={result.tps_p99:.2f}")
            print(f"    Error rate={result.error_rate:.1%}")
            if result.monitor:
                if result.monitor.idle_mib is not None:
                    print(
                        f"    VRAM idle={result.monitor.idle_mib:.0f}MiB  "
                        f"peak={result.monitor.peak_mib:.0f}MiB"
                    )
                if result.monitor.kv_cache_pct_peak is not None:
                    print(
                        f"    KV-cache idle={result.monitor.kv_cache_pct_idle:.1f}%  "
                        f"peak={result.monitor.kv_cache_pct_peak:.1f}%"
                    )

    return results
