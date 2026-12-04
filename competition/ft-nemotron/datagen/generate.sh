#!/usr/bin/env bash
# End-to-end regeneration of the SFT data, in the order it was actually run.
# The commands are the ones from the generation session; absolute paths were replaced
# with paths relative to a workspace root laid out as:
#
#   ./run_hf.sh                      (copy of datagen/run_hf.sh)
#   ./vendor/auto-ontology-eval      NVIDIA/auto-ontology-eval @ 871bb9244ae8efc57a950721e4496dbb4c3adbb5 (+ patch)
#   ./vendor/auto-ontology           NVIDIA/auto-ontology      @ b0f7fbb8a8d3a0973c7939e9763a53ccfd6ba9b5
#   ./vendor/Gym                     NVIDIA-NeMo/Gym           @ 5d6429f5b1362af47954d8cf72f03cbe443ff941
#   ./data, ./results                outputs
#
# It is meant to be read and run step by step (the GPU servers take ~10-20 min to load and
# cost money), not fired blind. Prerequisites: auto-ontology-eval set up per its README
# (local Postgres for the Auto Ontology catalog, .env with your NVIDIA API settings, BIRD dev
# seeded with scripts/seed/seed_bird.py so datasets/bird/dev exists), `hf` CLI logged in.
set -euo pipefail
WS=$(pwd)
DATAGEN=${DATAGEN:-$WS/datagen}          # this folder
AOE=$WS/vendor/auto-ontology-eval
NS=${HF_NAMESPACE:?set HF_NAMESPACE to your HF user/org for hf jobs}

# --- 0. Harness patch (adds the `birdtrain` DatasetSpec) -----------------------------------
git -C "$AOE" apply "$DATAGEN/auto-ontology-eval-birdtrain.patch"
# pyproject.toml was also pointed at the local auto-ontology checkout at b0f7fbb8 and at the
# local Gym checkout (editable) -- see README "Harness".

# --- 1. BIRD train download + birdtrain dataset (47 DBs, 1851 questions, seed 0) ------------
mkdir -p data/bird_train_dl
( cd data/bird_train_dl
  curl -sS -L -C - --retry 10 --retry-delay 5 -o train.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip
  unzip -q -o train.zip "train/train_databases.zip" "train/train.json" )
( cd "$AOE" && uv run python "$DATAGEN/make_birdtrain.py" "$WS/data/bird_train_dl" )

# Connection strings for every birdtrain DB (needed by both ingest and the teacher run).
R=$AOE/datasets/birdtrain/dev
CS=$(for d in $(ls "$R"); do printf "sqlite:///%s/%s/%s.sqlite," "$R" "$d" "$d"; done | sed 's/,$//')

# --- 2. Build the Auto Ontology catalog (semantic layer) with Nemotron 3.5 Lightning --------
# Self-hosted Lightning on HF Jobs (1x H200, vLLM v0.27.1). Embeddings/rerank stay on
# build.nvidia.com (nemotron-3.5-embed-1b / nemotron-3.5-rerank-8b), set by run_hf.sh.
hf jobs run --detach --flavor h200 --timeout 3h --expose 8000 --name lightning-vllm --secrets HF_TOKEN \
  vllm/vllm-openai:v0.27.1 -- vllm serve --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --served-model-name nvidia/nemotron-3.5-lightning-30b-a3b --host 0.0.0.0 --port 8000 --trust-remote-code \
  --max-num-seqs 128 --max-model-len 131072 --enable-prefix-caching --mamba-ssm-cache-dtype float32 \
  --reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder --enable-auto-tool-choice
LIGHTNING_URL=${LIGHTNING_URL:?set to https://<lightning-job-id>--8000.hf.jobs/v1 once the job is up}
VLLM_URL=$LIGHTNING_URL EXTRA_ENV="CONNECTION_STRINGS=$CS" \
  ./run_hf.sh uv run python main.py --database-name birdtrain --skip-eval > results/birdtrain_ingest.log 2>&1
# In the original run the Lightning endpoint failed while compiling DB 19/47, so only the first
# 18 DBs (alphabetical) have a complete catalog; select_tasks.py keeps exactly those 18.
hf jobs cancel "$NS/<lightning-job-id>"

# --- 3. Teacher: Nemotron 3.5 Super on HF Jobs (4x H200, vLLM v0.32.0) ------------------------
hf jobs run --detach --flavor h200x4 --timeout 5h --expose 8000 --name super-vllm --secrets HF_TOKEN \
  vllm/vllm-openai:v0.32.0 -- vllm serve --model nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 \
  --served-model-name nvidia/nemotron-3.5-super-120b-a12b --host 0.0.0.0 --port 8000 --tensor-parallel-size 4 \
  --trust-remote-code --async-scheduling --max-num-seqs 32 --max-model-len 131072 \
  --enable-mamba-shared-prefix-checkpoint --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 \
  --speculative_config.method mtp --speculative_config.num_speculative_tokens 5
SUPER_URL=${SUPER_URL:?set to https://<super-job-id>--8000.hf.jobs/v1 once the job is up}
S=nvidia/nemotron-3.5-super-120b-a12b
TEACHER_ENV="DEFAULT_MODELS_MODEL=$S
REASONING_MODEL=$S
NON_REASONING_MODEL=$S
GYM_MODEL=$S
CONNECTION_STRINGS=$CS"

# Gym tasks for the Auto Ontology arm, restricted to the 18 compiled DBs (1851 -> 703).
TASKS=resources_servers/auto_ontology_sql/data/tasks.jsonl
( cd "$AOE" && uv run python scripts/build_gym_tasks.py --dataset birdtrain --arm auto_ontology \
  && python3 "$DATAGEN/select_tasks.py" dbs "$TASKS" \
  && rm -f resources_servers/auto_ontology_sql/data/tasks_{metrics.json,prepare.jsonl,metrics_conflict.json} )

# Pass 1: all 703 questions, one rollout each (original: 423/703 execution-matched).
mkdir -p results/teacher_super_pass1
VLLM_URL=$SUPER_URL EXTRA_ENV="$TEACHER_ENV" ./run_hf.sh env GYM_CONCURRENCY=24 \
  ./scripts/run_gym_arm.sh auto_ontology_sql "$WS/results/teacher_super_pass1/birdtrain.jsonl" \
  --max-output-tokens 1024 +auto_ontology_sql_resources_server.resources_servers.auto_ontology_sql.max_concurrency=24 \
  > results/teacher_super_pass1.log 2>&1
# (Originally written to results/teacher_super and copied to results/teacher_super_pass1.)

# Pass 2: one more rollout on the 280 misses (original: 22/280 execution-matched).
( cd "$AOE" && python3 "$DATAGEN/select_tasks.py" retry "$TASKS" "$WS/results/teacher_super_pass1/birdtrain.jsonl" \
  && rm -f resources_servers/auto_ontology_sql/data/tasks_{metrics.json,prepare.jsonl,metrics_conflict.json} )
mkdir -p results/teacher_super_pass2
VLLM_URL=$SUPER_URL EXTRA_ENV="$TEACHER_ENV" ./run_hf.sh env GYM_CONCURRENCY=24 \
  ./scripts/run_gym_arm.sh auto_ontology_sql "$WS/results/teacher_super_pass2/birdtrain.jsonl" \
  --max-output-tokens 1024 +auto_ontology_sql_resources_server.resources_servers.auto_ontology_sql.max_concurrency=24 \
  > results/teacher_super_pass2.log 2>&1
hf jobs cancel "$NS/<super-job-id>"

# --- 4. SFT rows ----------------------------------------------------------------------------
mkdir -p data/sft
python3 "$DATAGEN/build_sft.py" data/sft/pass1.jsonl results/teacher_super_pass1          # 423 rows (intermediate)
python3 "$DATAGEN/build_sft.py" data/sft/train.jsonl results/teacher_super_pass1 results/teacher_super_pass2   # 445 rows
python3 "$DATAGEN/filter_16k.py" data/sft/train.jsonl data/sft/train_16k.jsonl            # 444 rows (final)
