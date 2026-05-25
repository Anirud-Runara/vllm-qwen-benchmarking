"""
Inference Benchmark – main entry point.

Runs single-user, multi-user, long-context, and stability scenarios against
an OpenAI-compatible inference server (vLLM, SGLang, TensorRT-LLM).
"""

from __future__ import annotations

import argparse
import os
import sys

import httpx

from benchmark.core.long_context import run_long_context_benchmark
from benchmark.core.multi_user import (
    DEFAULT_CONCURRENCY_LEVELS,
    DEFAULT_MULTI_CONTEXT_LABELS,
    run_multi_user_benchmark,
)
from benchmark.core.single_user import run_single_user_benchmark
from benchmark.core.stability import run_stability_benchmark
from benchmark.utils.exporter import BenchmarkRunData, export_results
from benchmark.utils.prompt_generator import LONG_CONTEXT_CONTEXTS, SINGLE_USER_CONTEXTS

_DEFAULT_PROMPTS_FILE = "prompts/assignment_prompts.jsonl"


def _resolve_prompts_file(arg: str | None) -> str | None:
    """Return the prompts file path to use, or None if unavailable."""
    if arg:
        return arg
    if os.path.exists(_DEFAULT_PROMPTS_FILE):
        return _DEFAULT_PROMPTS_FILE
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full inference benchmark suite (vLLM / SGLang / TensorRT-LLM)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--url", required=True, help="API base URL, e.g. http://localhost:8000")
    parser.add_argument("--model", required=True, help="Served model name")
    parser.add_argument(
        "--framework",
        required=True,
        choices=["vllm", "sglang", "tensorrt_llm"],
        help="Framework label for output files",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=["single", "multi", "long", "stability"],
        default=["single", "multi", "long", "stability"],
        help="Which scenarios to run",
    )
    parser.add_argument("--reps", type=int, default=5, help="Repetitions per single-user context")
    parser.add_argument(
        "--long-reps",
        type=int,
        default=5,
        help="Repetitions per long-context size",
    )
    parser.add_argument("--max-tokens", type=int, default=512, help="Max output tokens per request")
    parser.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP timeout (seconds)")
    parser.add_argument(
        "--long-timeout",
        type=float,
        default=1200.0,
        help="Timeout for long-context requests (seconds)",
    )
    parser.add_argument("--monitor-interval", type=float, default=1.0, help="VRAM poll interval")
    parser.add_argument("--results-dir", default="results", help="Output directory")
    parser.add_argument(
        "--prompts-file",
        default=None,
        help=(
            "Path to assignment_prompts.jsonl. "
            "Auto-detected in the working directory when not set."
        ),
    )
    parser.add_argument(
        "--context",
        nargs="+",
        choices=["1k", "8k", "128k"],
        default=list(SINGLE_USER_CONTEXTS),
        help="Single-user context sizes",
    )
    parser.add_argument(
        "--long-context",
        nargs="+",
        choices=["32k", "64k", "128k"],
        default=list(LONG_CONTEXT_CONTEXTS),
        help="Long-context evaluation sizes (32k, 64k, 128k)",
    )
    parser.add_argument(
        "--concurrency-levels",
        nargs="+",
        type=int,
        default=DEFAULT_CONCURRENCY_LEVELS,
        help="Concurrency sweep levels for multi-user (applied to each context size)",
    )
    parser.add_argument(
        "--multi-context",
        nargs="+",
        choices=["1k", "8k", "32k", "64k", "128k"],
        default=DEFAULT_MULTI_CONTEXT_LABELS,
        help="Context sizes to sweep in multi-user scenario",
    )
    parser.add_argument(
        "--stability-duration",
        type=float,
        default=300.0,
        help="Sustained stability test duration (seconds)",
    )
    parser.add_argument(
        "--stability-concurrency",
        type=int,
        default=8,
        help="Fixed concurrency during stability test",
    )
    return parser.parse_args()


def _health_check(url: str) -> None:
    try:
        resp = httpx.get(url.rstrip("/") + "/health", timeout=10)
        if resp.status_code == 200:
            print("Health check: OK")
        else:
            print(f"Health check: HTTP {resp.status_code} — continuing")
    except Exception:
        print("Health check: /health not available — continuing")


def main() -> int:
    args = parse_args()

    print("\n" + "=" * 60)
    print("  Inference Benchmark Suite")
    print("=" * 60)
    print(f"  Server     : {args.url}")
    print(f"  Model      : {args.model}")
    print(f"  Framework  : {args.framework}")
    print(f"  Scenarios  : {args.scenarios}")
    print("=" * 60 + "\n")

    _health_check(args.url)

    prompts_file = _resolve_prompts_file(args.prompts_file)
    if prompts_file:
        print(f"  Prompts file : {prompts_file}")
    else:
        print("  Prompts file : not found — using legacy filler prompts")

    run_data = BenchmarkRunData(framework=args.framework, model_name=args.model)

    if "single" in args.scenarios:
        run_data.single_user = run_single_user_benchmark(
            base_url=args.url,
            model_name=args.model,
            repetitions=args.reps,
            max_output_tokens=args.max_tokens,
            request_timeout=args.timeout,
            monitor_interval=args.monitor_interval,
            context_labels=args.context,
            prompts_file=prompts_file,
        )

    if "multi" in args.scenarios:
        run_data.multi_user = run_multi_user_benchmark(
            base_url=args.url,
            model_name=args.model,
            concurrency_levels=args.concurrency_levels,
            context_labels=args.multi_context,
            max_output_tokens=args.max_tokens,
            request_timeout=args.timeout,
            monitor_interval=args.monitor_interval,
            prompts_file=prompts_file,
        )

    if "long" in args.scenarios:
        run_data.long_context = run_long_context_benchmark(
            base_url=args.url,
            model_name=args.model,
            repetitions=args.long_reps,
            max_output_tokens=args.max_tokens,
            request_timeout=args.long_timeout,
            monitor_interval=args.monitor_interval,
            context_labels=args.long_context,
            prompts_file=prompts_file,
        )

    if "stability" in args.scenarios:
        run_data.stability = run_stability_benchmark(
            base_url=args.url,
            model_name=args.model,
            duration_seconds=args.stability_duration,
            concurrency=args.stability_concurrency,
            max_output_tokens=min(args.max_tokens, 256),
            request_timeout=args.timeout,
            monitor_interval=args.monitor_interval,
            prompts_file=prompts_file,
        )

    run_dir = export_results(run_data, results_root=args.results_dir)

    print("\n" + "=" * 60)
    print("  Run complete")
    print("=" * 60)
    print(f"  Results: {run_dir}")

    if run_data.multi_user:
        for ctx_r in run_data.multi_user.context_results:
            print(
                f"  Max concurrency [{ctx_r.context_label}]: {ctx_r.max_concurrency}"
                f"  (peak agg TPS: {ctx_r.peak_aggregate_tps:.1f})"
            )
    if run_data.stability:
        print(f"  Stability verdict: {run_data.stability.verdict}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
