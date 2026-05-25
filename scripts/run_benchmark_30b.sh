#!/usr/bin/env bash
# Run a reduced validation benchmark against the 30B model.
# Assumes vLLM is already serving at localhost:8000 (see scripts/serve_30b.sh).
# 128k context is excluded due to single-GPU VRAM constraints.
#
# Usage:
#   bash scripts/run_benchmark_30b.sh
#
# Optional environment overrides:
#   URL          – inference server base URL  (default: http://localhost:8000)
#   MODEL        – served model name          (default: qwen3-30b-awq)
#   RESULTS_DIR  – output directory           (default: results_30b)
set -euo pipefail

URL="${URL:-http://localhost:8000}"
MODEL="${MODEL:-qwen3-30b-awq}"
RESULTS_DIR="${RESULTS_DIR:-results_30b}"

echo "=== Installing Python dependencies ==="
pip install -r requirements.txt -q

echo "=== Waiting for server to be ready ==="
for i in $(seq 1 30); do
  if curl -sf "${URL}/health" > /dev/null 2>&1; then
    echo "Server is ready."
    break
  fi
  echo "  Attempt ${i}/30 — waiting 10 s ..."
  sleep 10
done

echo "=== Running validation benchmark suite ==="
python3 run_benchmark.py \
  --url "${URL}" \
  --model "${MODEL}" \
  --framework vllm \
  --scenarios single multi long stability \
  --context 1k 8k \
  --long-context 32k 64k \
  --concurrency-levels 1 2 4 8 16 32 \
  --multi-context 1k 8k 32k 64k \
  --reps 3 \
  --long-reps 3 \
  --max-tokens 512 \
  --stability-duration 300 \
  --stability-concurrency 8 \
  --results-dir "${RESULTS_DIR}" \
  --prompts-file prompts/assignment_prompts.jsonl

echo "=== Validation complete. Results in ${RESULTS_DIR}/ ==="
