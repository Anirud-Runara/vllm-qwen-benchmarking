# Inference Framework Benchmark

Benchmark suite for **vLLM** (and compatible OpenAI APIs) covering all task scenarios for
**Qwen3-Coder-480B-A35B-Instruct-AWQ** (4-bit quantized Mixture-of-Experts).

| Scenario | What it measures |
|----------|-----------------|
| **single** | 1k / 8k / 128k prompts, sequential — TTFT, TPS mean/P99, VRAM, KV-cache |
| **multi** | Concurrency sweep (1 → 2 → 4 → 8 → 16 → 32) per context size — aggregate TPS, max concurrency |
| **long** | 32k / 64k / 128k context — TTFT scaling, KV-cache growth |
| **stability** | 15-minute sustained load — per-minute buckets, latency CV, PASS/FAIL |

---

## Reproduce

### Prerequisites

- Python 3.10+
- NVIDIA GPU(s) with vLLM installed (`pip install vllm`)
- `huggingface_hub` with HF token for model download

### Step 1 — Clone and install

```bash
git clone <repo-url>
cd Inference_benchmark
pip install -r requirements.txt
```

### Step 2 — Start the server (GPU machine)

**Validation run (30B model, single GPU ≥ 48 GB):**

```bash
bash scripts/serve_30b.sh
```

**Production run (480B model, 4× RTX Pro 6000 Blackwell, 96 GB each):**

```bash
bash scripts/serve_480b.sh
```

Both scripts download the model from HuggingFace and start a vLLM server on port `8000`.
Run this in a `tmux` session or a dedicated terminal — it stays in the foreground.

Override defaults via environment variables:

```bash
MODEL_DIR=/data/qwen3-480b PORT=8080 bash scripts/serve_480b.sh
```

### Step 3 — Run the benchmark (same or separate terminal)

**Validation (30B):**

```bash
bash scripts/run_benchmark_30b.sh
```

**Production (480B):**

```bash
bash scripts/run_benchmark_480b.sh
```

Results are written to `results_480b/vllm_<timestamp>/` (or `results_30b/` for the 30B run).

Override the server URL or results path via environment variables:

```bash
URL=http://10.0.0.5:8000 RESULTS_DIR=my_results bash scripts/run_benchmark_480b.sh
```

---

## Output

```
results_480b/vllm_20260522T225848Z/
  summary.json        # aggregated metrics + stability verdict
  single_user.csv     # per-repetition records
  multi_user.csv      # per-request records across all concurrency levels
  long_context.csv    # per-repetition records
  stability.csv       # per-request records across all buckets
  vram_samples.csv    # raw nvidia-smi / pynvml VRAM samples
```

---

## Results — Qwen3-Coder-480B-A35B-Instruct-AWQ on vLLM

**Hardware:** 4× NVIDIA RTX Pro 6000 Blackwell (96 GB VRAM each, 384 GB total)  
**Framework:** vLLM with tensor-parallel-size=4, max-model-len=131072, gpu-memory-utilization=0.90  
**Model:** `QuantTrio/Qwen3-Coder-480B-A35B-Instruct-AWQ` (Int4 AWQ)  
**Run date:** 2026-05-22

### Single-user inference

| Context | TTFT mean (ms) | TTFT P99 (ms) | TPS mean | TPS P99 | Latency CV | KV-cache peak |
|---------|---------------|--------------|----------|---------|------------|--------------|
| 1k      | 33            | 34           | 85.9     | 85.9    | 0.0005     | 0.28%        |
| 8k      | 76            | 81           | 83.2     | 83.3    | 0.0013     | 2.12%        |
| 128k    | 487           | 501          | 52.7     | 52.9    | 0.0024     | 34.34%       |

TTFT scales with context length as expected (prefill cost). TPS remains high across context sizes.
Latency CV < 0.003 across all sizes confirms very consistent single-user performance.

### Multi-user (concurrency sweep per context)

| Context | Concurrency | Aggregate TPS | TTFT mean (ms) | KV-cache peak |
|---------|-------------|--------------|----------------|--------------|
| 1k      | 1           | 84.4         | 56             | 0.27%        |
| 1k      | 8           | 409.8        | 102            | 0.53%        |
| 1k      | 32          | **1,297.7**  | 210            | 1.49%        |
| 8k      | 1           | 82.8         | 84             | 2.11%        |
| 8k      | 8           | 465.3        | 226            | 2.48%        |
| 8k      | 32          | **1,194.8**  | 687            | 3.90%        |
| 32k     | 8           | 198.1        | 1,085          | 14.93%       |
| 32k     | 32          | 259.2        | 4,095          | 15.29%       |
| 64k     | 8           | 254.9        | 1,321          | 17.59%       |
| 64k     | 32          | 400.6        | 4,119          | 18.77%       |
| 128k    | 1           | 50.7         | 679            | 34.35%       |
| 128k    | 8           | 171.7        | 3,035          | 34.83%       |
| 128k    | 32          | **242.0**    | 10,439         | 36.45%       |

The sweep ran to 32 concurrent users with **zero errors** at all context sizes.
`max_concurrency` is reported as ≥ 32 (sweep ceiling not exceeded — true saturation was not reached).
KV-cache utilization grows sub-linearly due to vLLM's continuous batching and block recycling.

### Long-context inference

| Context | TTFT mean (ms) | TTFT P99 (ms) | TPS mean | Latency CV | KV-cache peak |
|---------|---------------|--------------|----------|------------|--------------|
| 32k     | 221           | 231          | 57.5     | 0.0073     | 14.80%       |
| 64k     | 255           | 264          | 65.2     | 0.0014     | 17.21%       |
| 128k    | 482           | 487          | 52.7     | 0.0006     | 34.34%       |

### Runtime stability (15-minute sustained load)

| Metric | Value |
|--------|-------|
| Duration | 900 s (15 min) |
| Concurrency | 8 |
| Total requests | 5,320 |
| Total errors | 0 |
| Latency CV across buckets | **0.0092** |
| Verdict | **PASS** |
| TTFT mean range (per bucket) | 90 – 97 ms |
| TPS mean range (per bucket) | 57.6 – 58.7 |

15 consecutive one-minute buckets showed near-identical latency and throughput — the model
did not degrade or accumulate errors under sustained load.

### KV-cache note (vLLM-specific)

vLLM pre-allocates the full KV-cache pool at startup, so `kv_cache_growth_mib` is always `0`
(VRAM is flat from nvidia-smi's perspective). The meaningful metric is `kv_cache_pct_peak`,
sourced directly from vLLM's Prometheus `/metrics` endpoint (`vllm:kv_cache_usage_perc`).
At 128k context this reached ~34%, corresponding to roughly ~11,860 MiB of the pre-allocated pool.

---

## CLI reference

```
--url                    API base URL (required)
--model                  Served model name (required)
--framework              vllm | sglang | tensorrt_llm (required)
--scenarios              single multi long stability (default: all four)
--reps                   Single-user repetitions per context size (default: 5)
--long-reps              Long-context repetitions (default: 5)
--context                Context sizes for single-user: 1k 8k 128k
--long-context           Context sizes for long-context: 32k 64k 128k
--concurrency-levels     Concurrency sweep values for multi-user (default: 1 2 4 8 16 32)
--multi-context          Context sizes for multi-user sweep (default: 1k 8k 32k 64k 128k)
--stability-duration     Seconds (default: 300)
--stability-concurrency  Fixed concurrency during stability test (default: 8)
--max-tokens             Output tokens per request (default: 512)
--timeout                Per-request HTTP timeout in seconds (default: 600)
--results-dir            Output root directory (default: results)
--prompts-file           Path to prompts/assignment_prompts.jsonl (auto-detected)
```

---

## Project layout

```
Inference_benchmark/
  run_benchmark.py          # main entry point
  requirements.txt
  scripts/
    serve_480b.sh           # download 480B + start vLLM (production)
    run_benchmark_480b.sh   # run full benchmark suite against 480B
    serve_30b.sh            # download 30B + start vLLM (validation)
    run_benchmark_30b.sh    # run reduced benchmark suite against 30B
  prompts/
    assignment_prompts.jsonl  # JSONL prompt profiles for each workload type
  benchmark/
    core/
      _request.py           # sync/async streaming HTTP client
      stats.py              # percentile helpers, summarise_records
      single_user.py        # single-user scenario
      multi_user.py         # multi-user concurrency sweep
      long_context.py       # long-context scenario
      stability.py          # 15-minute sustained load scenario
    utils/
      prompt_generator.py   # JSONL-based prompt builder + legacy filler
      system_monitor.py     # VRAM (pynvml/nvidia-smi) + KV-cache (Prometheus)
      exporter.py           # CSV + JSON results writer
```
