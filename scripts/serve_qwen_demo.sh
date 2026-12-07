#!/usr/bin/env bash
# Run on a Linux NVIDIA GPU host, not on the Streamlit Mac/CPU instance.
set -euo pipefail
command -v nvidia-smi >/dev/null || { echo "A Linux NVIDIA GPU host is required." >&2; exit 1; }
command -v vllm >/dev/null || { echo "Install vLLM >=0.17.0 in an isolated GPU environment first." >&2; exit 1; }
exec vllm serve Qwen/Qwen3.5-9B \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --served-model-name Qwen/Qwen3.5-9B \
  --host 127.0.0.1 --port "${QWEN_PORT:-8000}" \
  --dtype bfloat16 --max-model-len 8192 --max-num-seqs 1 \
  --gpu-memory-utilization 0.90 --enforce-eager \
  --default-chat-template-kwargs '{"enable_thinking": false}'
