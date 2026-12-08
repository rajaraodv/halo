#!/usr/bin/env bash
# Score a model on BIRD Mini-Dev (500 questions) through Auto Ontology's ReAct agent, 3 seeds.
#
#   bash competition/ft-nemotron/eval.sh <hf-model-id> [seed ...]
#
# Base model:  nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
# Fine-tune:   rajaraodv100/nemotron-3.5-lightning-autoontology-sft
#
# vLLM gets 85% of GPU memory; the rest is for the local query embedder.
# Needs one H100/H200 and vLLM (tested with the vllm/vllm-openai:v0.27.1 image). To score a model that is
# already served, set BASE_URL (and OPENAI_API_KEY if the server wants one); the script then skips vLLM.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL="${1:?usage: eval.sh <hf-model-id> [seed ...]}"; shift
SEEDS="${*:-0 1 2}"
NAME="$(basename "$MODEL")"
OUT="${OUT_DIR:-$HERE/results}/$NAME"
mkdir -p "$OUT"

if [ -z "${BASE_URL:-}" ]; then
  BASE_URL=http://127.0.0.1:8000/v1
  vllm serve "$MODEL" --served-model-name "$NAME" --host 127.0.0.1 --port 8000 --trust-remote-code \
    --max-num-seqs 128 --max-model-len 131072 --enable-prefix-caching --mamba-ssm-cache-dtype float32 \
    --gpu-memory-utilization 0.85 \
    --reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder --enable-auto-tool-choice \
    > "$OUT/vllm.log" 2>&1 &
  VLLM_PID=$!
  trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
  until curl -sf "$BASE_URL/models" >/dev/null; do
    kill -0 $VLLM_PID 2>/dev/null || { tail -50 "$OUT/vllm.log"; echo "vLLM exited" >&2; exit 1; }
    sleep 10
  done
fi

# The eval's own environment. It reuses the image's torch (system site packages) and pins the rest.
if [ ! -x "$HERE/.venv/bin/python" ]; then
  python3 -m venv --system-site-packages "$HERE/.venv"
  "$HERE/.venv/bin/pip" install -q -r "$HERE/ao_lite/requirements.txt"
fi
cd "$HERE"
.venv/bin/python -m ao_lite.eval --base-url "$BASE_URL" --model "$NAME" --seeds $SEEDS \
  --embed local --concurrency 32 --temperature 0.6 --top-p 0.95 --max-tokens 16384 \
  --out "$OUT/ao_lite.jsonl"
