# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Best-use tracks: none
- Team lead: @rajaraodv
- Branch of the public fork that holds the final code: work
- Write-up: https://huggingface.co/spaces/rajaraodv100/nemotron-lightning-autoontology
- Model: https://huggingface.co/rajaraodv100/nemotron-3.5-lightning-autoontology-sft · Dataset: https://huggingface.co/datasets/rajaraodv100/auto-ontology-bird-react-sft
- Agent trajectories: https://huggingface.co/datasets/rajaraodv100/halo-nemotron-autoontology-trajectories

## What changed and why

NVIDIA Auto Ontology answers questions over a SQL database with a ReAct agent that has three tools: `retrieve`, `run_sql` and `submit`. With Nemotron 3.5 Lightning as the agent it answered 45.9% of BIRD Mini-Dev. We ran Nemotron 3.5 Super, self-hosted on vLLM, through the same agent on 18 BIRD train databases that share nothing with the test databases, and kept only the 444 episodes whose final SQL returned the gold result. We then LoRA-fine-tuned Lightning on them with Halo's Nemotron recipe (`competition/ft-nemotron/configs/`, 8x H200, 13 minutes). The fine-tune answers more questions with fewer tool calls, because it learned to look up the schema first and write the query once. `competition/ft-nemotron/` also holds the data generation code (`datagen/`) and `ao_lite/`, a standalone replica of Auto Ontology's agent and BIRD grader that scores any model with one command.

## Result

BIRD Mini-Dev (500 questions), execution accuracy as the Auto Ontology agent: **45.9% → 52.7%** (3 eval seeds; paired gain +6.8 points, 95% CI 4.0–9.6). For scale, the 120B teacher Nemotron 3.5 Super scores 56.9% on the same eval, so the fine-tune closes 62% of the gap on one GPU. Model `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` served with vLLM 0.27.1 on one H200; temperature 0.6, top_p 0.95, max_tokens 16384 per call, thinking on. Training seed 42.

| Point | Base | Fine-tune |
|---|---|---|
| Nemotron 3.5 Super (teacher, 4× active parameters), same eval, 3 seeds | — | 56.9 (reference) |
| Mini-Dev seed 0 | 44.0 | 52.8 |
| Mini-Dev seed 1 | 47.0 | 53.0 |
| Mini-Dev seed 2 | 46.8 | 52.2 |
| Tool calls per question (lower is better) | 6.7 | 5.8 |
| Prompt tokens per question, thousands (lower is better) | 44.1 | 29.3 |
| IFEval prompt-level strict (541, 1 seed) | 90.6 | 90.0 |
| MMLU-Pro (300, 1 seed) | 73.0 | 71.7 |
| GSM8K (300, 1 seed) | 97.0 | 97.3 |
| BFCL v3 simple + multiple (600, 1 seed) | 91.3 | 89.5 |

## How to reproduce

```bash
# train (run.command): 8 GPUs, measured on H200, 13 minutes
halo launch sft competition/ft-nemotron/configs/lightning-autoontology-lora.yaml --nproc 8
# score a model (finetune.eval_command): 1 GPU, starts vLLM itself, 3 seeds
bash competition/ft-nemotron/eval.sh MODEL_ID
```

## What it builds on

- NVIDIA Auto Ontology and its eval harness: https://github.com/NVIDIA/auto-ontology-eval. `ao_lite` ports its ReAct loop and BIRD grader.
- BIRD (train and dev databases, Mini-Dev questions; CC BY-SA 4.0): https://bird-bench.github.io
- Halo's `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml`, which our recipe adapts.

## Limits

One domain: text-to-SQL through Auto Ontology on SQLite. Training used 444 episodes from 18 BIRD train databases; we did not test other databases or the Postgres deployment. BFCL function calling drops 1.8 points (borderline, paired z about −2); IFEval and MMLU-Pro move within about 1 point; the general checks ran with 1 seed. 48 Mini-Dev gold queries fail on SQLite, so no model can score above 452 of 500.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rajaraodv, 2026-12-07
