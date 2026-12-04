#!/usr/bin/env bash
# Serve a Lightning checkpoint with vLLM on one HF Jobs H200; prints the job id.
# Usage: ./serve_vllm.sh <hf-model-repo> <served-name> <job-name>
set -euo pipefail
hf jobs run --detach --name "$3" --flavor h200 --timeout 4h --expose 8000 --secrets HF_TOKEN \
  vllm/vllm-openai:v0.27.1 -- vllm serve --model "$1" --served-model-name "$2" \
  --host 0.0.0.0 --port 8000 --trust-remote-code --max-num-seqs 128 --max-model-len 131072 \
  --enable-prefix-caching --mamba-ssm-cache-dtype float32 \
  --reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder --enable-auto-tool-choice 2>&1 | grep -o 'id=[0-9a-f]*'
