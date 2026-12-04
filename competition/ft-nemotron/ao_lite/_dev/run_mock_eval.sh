#!/bin/sh
# Dev-only: run the full eval against the mock server, with the API embedder (cached).
cd "$(dirname "$0")/../.."
NVIDIA_API_KEY=$(grep '^DEFAULT_MODELS_API_KEY=' vendor/auto-ontology-eval/.env.nvidia | cut -d= -f2-) \
  ao_lite/.venv/bin/python -m ao_lite.eval --base-url http://127.0.0.1:8765/v1 \
  --model nvidia/nemotron-3.5-lightning-30b-a3b --seed 0 --embed api \
  --sqlite-root vendor/auto-ontology-eval/datasets/bird/dev \
  --out ao_lite/_dev/mock_eval.jsonl --concurrency 8 "$@"
