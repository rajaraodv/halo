# How the SFT data was generated

This folder records how `train_16k.jsonl`, the 444-row SFT set used to fine-tune
Nemotron 3.5 Lightning, was produced: which models wrote it, which harness ran them,
which questions were attempted, and how rows were filtered. The commands and scripts
here are the ones that were run; where code was reconstructed or lightly edited from an
interactive session, this README says so.

## What the data is

Each row is one complete, successful episode of NVIDIA Auto Ontology's text-to-SQL ReAct
agent answering one question from the **BIRD train split**, with **Nemotron 3.5 Super** as
the agent's model.

```
{"prompt": [system, user, assistant, tool, assistant, tool, ..., assistant(submit)],
 "tools":  [retrieve, run_sql, submit],          # OpenAI function schemas, as sent to the model
 "task_id": "birdtrain-1000NN",                    # 100000 + index into datasets/birdtrain/evaluation.json
 "db_id":  "<BIRD train database>"}
```

- `system`: Auto Ontology's ReAct system prompt (sqlite dialect), verbatim as the harness sent it.
- `user`: `QUESTION\n<BIRD question>\n\nEVIDENCE\n<BIRD evidence>\n`. All 444 questions appear
  verbatim in BIRD's `train/train.json` for the same `db_id`.
- `assistant` turns: Super's output. `reasoning_content` is Super's thinking (vLLM
  `nemotron_v3` reasoning parser); `tool_calls` are its calls with `arguments` decoded to
  JSON objects. Every assistant turn in the set carries `reasoning_content`.
- `tool` turns: the harness's real observations: `retrieve` returns Auto Ontology semantic-layer
  search results (tables, column descriptions, join paths), `run_sql` returns rows from the
  real SQLite database. The semantic-layer text was compiled earlier by Nemotron 3.5
  Lightning from the BIRD databases and their description CSVs (see step 2 below), so tool
  observations contain some Lightning-written descriptions.
- The last assistant turn always calls `submit`, and the submitted SQL **execution-matched**
  BIRD's gold SQL (BIRD rule: `set(gold_rows) == set(pred_rows)`), checked by the harness.

Nothing in the rows was written or edited by hand.

## Models

| Role | Model | Where it ran |
|---|---|---|
| Agent (teacher), writes every assistant turn | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`, served as `nvidia/nemotron-3.5-super-120b-a12b` | Self-hosted on Hugging Face Jobs, 4x H200, `vllm/vllm-openai:v0.32.0` |
| Catalog compile (Auto Ontology ingest: column descriptions, keys, terms) | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, served as `nvidia/nemotron-3.5-lightning-30b-a3b` | Self-hosted on Hugging Face Jobs, 1x H200, `vllm/vllm-openai:v0.27.1` |
| Embeddings (catalog vectors and `retrieve` queries) | `nvidia/nemotron-3.5-embed-1b` | NVIDIA hosted API (integrate.api.nvidia.com) |
| Rerank (inside Auto Ontology) | `nvidia/nemotron-3.5-rerank-8b` | NVIDIA hosted API (ai.api.nvidia.com) |

The teacher's chat calls did **not** go to NVIDIA's hosted API; `run_hf.sh` points every chat
endpoint (`DEFAULT_MODELS_ENDPOINT`, `REASONING_ENDPOINT`, `NON_REASONING_ENDPOINT`,
`GYM_MODEL_URL`) at the HF Jobs vLLM server and keeps only embed/rerank on NVIDIA's API.
All 2,962 captured agent calls in pass 1 name `nvidia/nemotron-3.5-super-120b-a12b`.

Super vLLM server (exact command in `generate.sh`):
`--tensor-parallel-size 4 --async-scheduling --max-num-seqs 32 --max-model-len 131072
--enable-mamba-shared-prefix-checkpoint --limit-mm-per-prompt '{"image":0,"video":0}'
--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3
--speculative_config.method mtp --speculative_config.num_speculative_tokens 5 --trust-remote-code`.

**Sampling** (read from the captured requests, identical on every agent call): Chat
Completions, `temperature=0.6`, `top_p=0.95`, `max_completion_tokens=16384`,
`chat_template_kwargs={"enable_thinking": true}`, no `seed`, no streaming. These are Auto
Ontology's own settings for a reasoning model, not ones we chose. Because no seed is set
(and MTP speculative decoding is on), rerunning reproduces the procedure, not byte-identical
trajectories.

`--max-output-tokens 1024` on the Gym command caps only NeMo Gym's own policy-model call,
which the `auto_ontology_sql` resources server ignores (it runs Auto Ontology's agent itself
in `verify`); `build_sft.py` drops that call (it is the one request without `tools`).

## Harness

| Repo | Commit |
|---|---|
| https://github.com/NVIDIA/auto-ontology-eval | `871bb9244ae8efc57a950721e4496dbb4c3adbb5` |
| https://github.com/NVIDIA/auto-ontology | `b0f7fbb8a8d3a0973c7939e9763a53ccfd6ba9b5` |
| https://github.com/NVIDIA-NeMo/Gym | `5d6429f5b1362af47954d8cf72f03cbe443ff941` |

The episodes come from auto-ontology-eval's Auto Ontology arm: Gym tasks built with
`scripts/build_gym_tasks.py --arm auto_ontology` and run with `scripts/run_gym_arm.sh
auto_ontology_sql` (resources server `resources_servers/auto_ontology_sql`, which drives
`auto_ontology.retrieval.text_to_sql` in-process and grades with
`ontology_sql_eval/gym/exec_match.py`). Gym's model-call capture
(`observability_enabled`, `model_call_capture_dir`) records every request/response per rollout;
`build_sft.py` reads those captures.

Our changes to auto-ontology-eval:

1. `auto-ontology-eval-birdtrain.patch`: adds a `birdtrain` `DatasetSpec` (sqlite, databases
   at `datasets/birdtrain/dev/<db_id>/`). Nothing else in the harness changed.
2. `pyproject.toml` (not included as a patch because it holds local paths): the
   `auto-ontology-server` dependency was pointed at a local checkout of NVIDIA/auto-ontology
   at `b0f7fbb8` (`git+file://.../auto-ontology@b0f7fbb8...`) instead of upstream's pin
   `e83ea37c`, and `nemo-gym` was taken from a local editable checkout of NVIDIA-NeMo/Gym at
   `5d6429f5` (`[tool.uv.sources] nemo-gym = { path = "../Gym", editable = true }`), which is the
   same commit upstream pins. `uv.lock` was regenerated accordingly.

## Questions and databases

`make_birdtrain.py` builds the `birdtrain` dataset from BIRD's official train download
(`https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip`, 69 databases, 9,428 questions):

- keep a train DB if its `.sqlite` is <= 70 MiB, it has >= 20 questions, and it is not a BIRD
  dev DB -> **47 DBs**;
- per DB (sorted by name), shuffle its questions with `random.seed(0)` (one seed set once,
  before the loop) and take up to 40 -> **1,851 questions**.

The Auto Ontology catalog was then compiled for all 47 DBs with Lightning. The Lightning
endpoint went into an error state while compiling DB 19 (`ice_hockey_draft`), so DBs 19-47
have incomplete catalogs. Only the **18 DBs** whose compile finished cleanly were used
(`select_tasks.py dbs`): 17 DBs x 40 questions + `genes` (23) = **703 questions**.

| db_id | attempted | pass 1 | pass 2 | rows in train_16k |
|---|---:|---:|---:|---:|
| address | 40 | 23 | 3 | 25 (1 dropped by length) |
| app_store | 40 | 18 | 1 | 19 |
| beer_factory | 40 | 26 | 3 | 29 |
| book_publishing_company | 40 | 26 | 1 | 27 |
| books | 40 | 33 | 1 | 34 |
| car_retails | 40 | 17 | 0 | 17 |
| cars | 40 | 33 | 3 | 36 |
| chicago_crime | 40 | 23 | 0 | 23 |
| college_completion | 40 | 12 | 0 | 12 |
| computer_student | 40 | 25 | 3 | 28 |
| cookbook | 40 | 31 | 1 | 32 |
| cs_semester | 40 | 31 | 1 | 32 |
| disney | 40 | 24 | 3 | 27 |
| european_football_1 | 40 | 26 | 1 | 27 |
| food_inspection | 40 | 28 | 0 | 28 |
| genes | 23 | 6 | 0 | 6 |
| hockey | 40 | 15 | 0 | 15 |
| human_resources | 40 | 26 | 1 | 27 |
| **total** | **703** | **423** | **22** | **444** |

- **Pass 1**: one Super rollout per question, all 703. 423 execution-matched (60.2%); 0
  harness failures.
- **Pass 2**: one more Super rollout on each of the 280 pass-1 misses (`select_tasks.py
  retry`). 22 execution-matched.
- An earlier launch of pass 1 ran without the train DBs' `CONNECTION_STRINGS`; every rollout
  failed with "no Auto Ontology connector" (0/703). Its output was deleted and nothing from it
  was used.

## Filtering

1. **Execution match only.** `build_sft.py` keeps a rollout only when the harness recorded
   `execution_match` = 1 for it, its captured calls all returned HTTP 200, the conversation
   history lines up with the captured calls, and the final turn calls `submit`. (0 passing
   rollouts were skipped by these checks.)
2. **One row per question.** Run dirs are read in order (pass 1, then pass 2), and the first
   passing rollout per `task_id` wins. Since pass 2 only re-ran pass-1 misses, there is no
   overlap: 423 + 22 = 445 rows (`data/sft/train.jsonl`).
   `data/sft/pass1.jsonl` (423 rows) is the same builder run on pass 1 alone, an intermediate
   file that was not used for training.
3. **Length.** `filter_16k.py` drops rows whose JSON `prompt` + `tools` is >= 62,000
   characters, a proxy for the 16,384-token training `max_length`. It removed one row
   (`birdtrain-100004`, `address`, 17,886 tokens), giving **444 rows** (`train_16k.jsonl`).

Both `build_sft.py` runs were re-executed while writing this record and reproduce
`pass1.jsonl` and `train.jsonl` byte for byte from the saved run dirs; `filter_16k.py`
reproduces `train_16k.jsonl` exactly.

## Disjointness from the test set

The competition eval is BIRD Mini-Dev, on the 11 BIRD **dev** databases: california_schools,
card_games, codebase_community, debit_card_specializing, european_football_2, financial,
formula_1, student_club, superhero, thrombosis_prediction, toxicology.

- BIRD's train and dev splits use different databases, and `make_birdtrain.py` additionally
  excludes any DB present in `datasets/bird/dev`.
- Checked on the final file: the 18 `db_id`s in `train_16k.jsonl` (listed above) share **none**
  with the 11 dev DBs; all 444 questions come from BIRD `train.json`, none from dev.

The Auto Ontology catalog lived in one Postgres instance holding both the dev and the train
DBs' semantic layers. Auto Ontology's lexical search over terms/definitions is not scoped by
database, so a `retrieve` observation in a training row can in principle mention a term from
another database in that catalog. We audited this: every `TABLE ...` block in every tool observation
of the 444 rows (2,301 table mentions) names a table of that row's own database. None comes from
another train DB or from any of the 11 dev DBs.

## Dataset stats (train_16k.jsonl)

| | |
|---|---|
| rows | 444 (444 unique questions) |
| databases | 18 BIRD train DBs |
| tool calls per row | mean 4.02, median 4, min 3, max 15 |
| `retrieve` / `run_sql` per row | mean 1.29 / 1.71 (plus 1 `submit`) |
| assistant turns per row | mean 3.70 |
| tokens per row (Lightning chat template incl. tools) | total 2,352,289; mean 5,297; median 4,847; p95 8,915; min 2,849; max 14,704 |
| BIRD difficulty labels | none (train has none; set to `unknown`) |

## Files

| File | What it is |
|---|---|
| `make_birdtrain.py` | Builds `datasets/birdtrain/` (47 DBs, 1,851 questions). Run as an inline block; this copy only takes the download dir as an argument and adds comments. |
| `auto-ontology-eval-birdtrain.patch` | The `tasks.py` change to auto-ontology-eval. |
| `select_tasks.py` | Restricts the Gym task file to the 18 compiled DBs (`dbs`) and to pass-1 misses (`retry`). Reconstructed from two inline blocks; logic unchanged. |
| `run_hf.sh` | Helper that runs an auto-ontology-eval command with chat endpoints pointed at the HF Jobs vLLM server. Verbatim plus a header comment. |
| `generate.sh` | Every step in order: download, dataset build, Lightning server + catalog compile, Super server, pass 1, pass 2, build, filter. Absolute paths replaced by workspace-relative ones; job ids are placeholders. |
| `build_sft.py` | Captures -> SFT rows. Verbatim. |
| `filter_16k.py` | Final length filter. Run inline; logic unchanged. |

## Regenerating

Follow `generate.sh` step by step from a workspace containing the three repos at the commits
above (with the patch and the pyproject change), an auto-ontology-eval `.env` filled in per its
`.env.example` with `DEFAULT_MODELS_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b` and your NVIDIA
API key for embeddings/rerank, its local Postgres running, and BIRD dev seeded
(`uv run python scripts/seed/seed_bird.py`). Expect the same 703 questions and similar but not
identical pass counts, since the teacher samples at temperature 0.6 without a seed. To rebuild
rows from saved run dirs only, run step 4.
