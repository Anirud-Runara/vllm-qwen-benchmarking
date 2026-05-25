#!/usr/bin/env bash
# Download Qwen3-Coder-480B-A35B-Instruct-AWQ from HuggingFace and serve it
# with vLLM on 4× NVIDIA RTX Pro 6000 Blackwell (96 GB VRAM each).
#
# Usage:
#   bash scripts/serve_480b.sh
#
# Optional environment overrides:
#   MODEL_DIR  – local path for downloaded weights  (default: /workspace/qwen3-480b-awq)
#   PORT       – vLLM serving port                  (default: 8000)
#   GPU_MEM    – gpu-memory-utilization fraction    (default: 0.90)
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/workspace/qwen3-480b-awq}"
PORT="${PORT:-8000}"
GPU_MEM="${GPU_MEM:-0.90}"

echo "=== Installing HuggingFace transfer tools ==="
pip install "huggingface_hub[cli]" hf_transfer -q

export HF_HUB_ENABLE_HF_TRANSFER=1

echo "=== Downloading model weights to ${MODEL_DIR} ==="
huggingface-cli download QuantTrio/Qwen3-Coder-480B-A35B-Instruct-AWQ \
  --local-dir "${MODEL_DIR}" \
  --local-dir-use-symlinks False

echo "=== Starting vLLM server on port ${PORT} ==="
vllm serve "${MODEL_DIR}" \
  --served-model-name qwen3-480b-awq \
  --tensor-parallel-size 4 \
  --max-model-len 131072 \
  --gpu-memory-utilization "${GPU_MEM}" \
  --enable-metrics \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port "${PORT}"
