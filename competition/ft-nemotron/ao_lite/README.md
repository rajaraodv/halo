# ao_lite: Auto Ontology's ReAct text-to-SQL agent on BIRD Mini-Dev, run offline

ao_lite reproduces the NVIDIA Auto Ontology ReAct agent and the harness that graded it. It does not need the Auto Ontology server or Postgres at eval time. The agent works through three tools: `retrieve`, `run_sql` and `submit`. Grading reproduces `auto-ontology-eval`'s BIRD grader.

At eval time, ao_lite needs the following:
- An OpenAI-compatible endpoint, such as vLLM, serving the policy model.
- The committed catalog export (`catalog/`, 7 MB).
- The 11 BIRD dev SQLite files. These are downloaded on first run.
- One of two query embedders:
  - the NVIDIA embedding API, if `NVIDIA_API_KEY` is set, or
  - the same model run locally from Hugging Face.

## Run

```bash
pip install -r ao_lite/requirements.txt        # Python 3.12
# from the directory that contains ao_lite/:
python -m ao_lite.eval --base-url http://localhost:8000/v1 --model NAME --seed 0 --out results_seed0.jsonl
# three seeds in one go (writes results_seed0/1/2.jsonl + .summary.json each, prints mean/std):
python -m ao_lite.eval --base-url http://localhost:8000/v1 --model NAME --seeds 0 1 2 --out results.jsonl
```

### Output

The command prints the following:
- Accuracy overall and by difficulty.
- Average tool calls, retrieve calls and run_sql calls per question.
- Average completion and prompt tokens per question.
- How episodes ended, and failure counts.

It also writes these files:
- A per-question JSONL. Pass `--save-traces` to include each episode's messages.
- A `.summary.json` next to the JSONL.

### Options

| Option | Default | What it does |
|---|---|---|
| `--limit N` | all | Runs only the first N questions. |
| `--concurrency` | 16 | Number of episodes run at once. |
| `--temperature` | 0.6 | Sampling temperature. |
| `--top-p` | 0.95 | Nucleus sampling. |
| `--max-tokens` | 8192 | Per model call. The recorded reference run used **16384**. |
| `--disable-thinking`, `--no-thinking-kwarg` | thinking on | By default `chat_template_kwargs.enable_thinking=true` is sent, as in the reference run. The first flag sends `false`; the second sends no `chat_template_kwargs` at all. |
| `--embed auto\|api\|local` | auto | `auto` picks the API when `NVIDIA_API_KEY` is set and the local model otherwise. |
| `--embed-device` | auto | Device for the local embedder (cuda, mps or cpu). |
| `--sqlite-root` | `ao_lite/data/bird_dev` | Folder holding `<db_id>/<db_id>.sqlite`. |
| `--resume` | off | Skips questions already in `--out`. |

### Downloads on first run

- **BIRD dev databases:** `dev.zip` (346 MB) from the BIRD maintainers' mirror, downloaded into `ao_lite/data/bird_dev`. ao_lite checks each file's SHA-256 against the files the reference run used. To fetch them ahead of time, run `python -m ao_lite.fetch_data`.
- **Local embedder:** about 3.1 GB, downloaded only when no API key is set.

## Files

| File | What it is |
|---|---|
| `eval.py` | The one-command eval. Grading copies `ontology_sql_eval/gym/exec_match.py` for BIRD: the prediction runs first, then gold, under **one shared 30 s limit**; rows are compared as sets; any failure scores 0 and stays in the denominator. |
| `agent.py` | Port of `react/loop.py` (`run_episode`, `_dispatch`, budget, repeats, nudges) for the configuration the reference run used. |
| `retrieve.py` | Port of `react/catalog.py` and `react/siblings.py`, with per-episode state from `react/context.py`. |
| `sql_tools.py` | Port of `react/run_sql.py`, `submit` from `react/loop.py`, `agents/sql_execution.py`, `chat_sql.py` and `connectors/sqlite.py`. |
| `prompts.py` | `react/prompts.py` copied **verbatim**, with only the imports changed, plus the SQLite dialect rules. |
| `config.py` | Same environment variables and defaults as `react/config.py`. |
| `catalog_store.py` | Loads the exported catalog. Runs exact cosine search over the float16 vectors and the name search. |
| `embed.py` | Query embedder: API or local, with a disk cache keyed by backend and text (`ao_lite/cache/`). |
| `embed_local.py` | Local embedder using `nvidia/Nemotron-3.5-Embed-1B-BF16`. |
| `export_catalog.py` | Dev-time only. Dumps the live catalog into `catalog/`. |
| `replay_check.py` | Fidelity test. |
| `fetch_data.py` | Downloads the BIRD dev databases and checks them. |
| `data/minidev.json` | The 500 Mini-Dev questions with their gold SQL, exactly as the reference run used them (BIRD, CC BY-SA 4.0). |

The ported files keep NVIDIA's Apache-2.0 SPDX header and a note saying where each was ported from (Auto Ontology @ `b0f7fbb`).

### Configuration reproduced

The settings below are what the `auto_ontology_sql` resources server ran:
- **Tools:**
  - The `submit` tool is on, and `grep` is off.
  - Answers come from SQL only; no information or conversation answers.
  - There is no `predict` tool.
- **Prompt:**
  - The SQLite dialect rules are included.
  - `SHORT_ANSWER_RULES` ("OUTPUT SHAPE") is appended to the system prompt.
  - There are no exemplars and no value anchors.
- **Limits:**
  - 24 tool calls per episode. After that comes the `LAST_CALL` message, and only `submit` is offered.
  - 10 `run_sql` calls per episode.
  - Observations are capped at 8000 characters.
  - `run_sql` shows at most 100 rows.
  - At most 6 new tables per `retrieve`.
  - A 30 s statement cap on agent SQL.
- **Model calls:** as recorded, `temperature` 0.6, `top_p` 0.95 and `enable_thinking=true`. Assistant turns are sent back without their reasoning text, as LangChain did.

## How retrieve is served offline

`export_catalog.py` runs against the live catalog with Auto Ontology installed, using the auto-ontology-eval venv. It calls Auto Ontology's own DAL functions and stores the results per database:
- `fetch_tables_by_ids`: rendered tables, with description fallbacks and `semantic_fk` resolved.
- `fetch_attr_column_contexts`: attribute to its owning column.
- `fetch_term_table_pairs`: Term to the tables it REPRESENTS.
- `fetch_semantic_coverage`: the covered sets.
- `find_column_id_by_table_and_name` + `find_join_path`: the anchor column of every table, and the join route for every ordered table pair.
- `fetch_table_column_names`: the sibling catalog.
- `expand_info`: hit enrichment.

It also stores:
- the `run_sql` name-check schema;
- COUNT(*) per table, for the SIMILAR lines;
- the pgvector rows, with vectors kept as float16 (exactly the stored halfvec).

At eval time, searches work as follows:
- **Vector search** is exact numpy cosine distance, with the query rounded to fp16 as the `::halfvec` cast does. On a catalog this small, Postgres plans the production query as a sequential scan plus sort, which is also exact. ao_lite does not reproduce the HNSW index's approximation, because production never uses it here.
- **Name search** reproduces `fetch_global_search`:
  - It is a substring match on name, or on description where production asks for one, and every token must match.
  - Ranking is: name hit first, then the shorter `lower(name)`, then `lower(name)` in C collation, then `id`. The limit is 10.
  - Physical Table and Column names are searched in the target database only.
  - Terms, attributes and definitions are searched **across all databases**, as production does. The index covers the 11 dev databases only: the BIRD-train databases were ingested a day after the reference run, so they are excluded.

## Fidelity: replaying the recorded run

`python -m ao_lite.replay_check` takes the recorded baseline (`results/bird_minidev_lightning_base/treatment`). For each of the 500 episodes, it rebuilds the conversation from the last captured request and the final response. It then replays every tool call, in order, through ao_lite's loop bookkeeping and tools, and compares each observation with the recorded tool message byte for byte.

Results with the API embedder, as recorded:

| | exact match |
|---|---|
| system prompt / user message / tool schemas | 500/500, 500/500, 1074/1074 requests |
| `retrieve` | **672/672 (100%)** |
| `run_sql` | **2073/2073 (100%)** with `--workers 4`. With 8 workers, one heavy query hit the 30 s cap under load. |
| `submit` (rejections mid-episode) | 9/9 |
| final `submit` accepted iff the run accepted it | 491/491 |

**Local embedder** (`--embed local`, no API key): `retrieve` matches 667/672 (99.3%). The 5 differences come from near-ties in the vector ranking, such as a column's "← matches the query" mark or which table makes the cut. `run_sql` and `submit` stay at 100%.

**End to end:** a mock OpenAI server answers each request with the recorded response for the identical message list (`_dev/mock_server.py`). Running `eval.py` against it reproduces the reference run: every one of the 500 questions gets the same reward as the reference, and accuracy is 210/500 versus the reference's 209/500. The reference JSONL holds a duplicate rollout for two tasks.

## Known differences and caveats

- **Embedder:** without `NVIDIA_API_KEY`, the local model is used. Its cosine against the API vectors is 0.99998 or higher, and `retrieve` output is identical 99.3% of the time.
- **Machine-dependent timeouts:** these exist in the original too.
  - `run_sql` and `submit` stop agent SQL at 30 s.
  - Grading gives the prediction and gold one shared 30 s.
  - Question index 340 has a gold query that runs past 60 s (the harness notes about 157 s), so it can never pass. Question index 393's gold takes about 26–31 s, so it depends on load.
- **Gold SQL errors:** the gold SQL in `data/minidev.json` is the copy the reference graded with. **47 gold queries fail on SQLite** because they use MySQL syntax (`DATE_FORMAT(CAST(… AS DATETIME))`), and one more always times out. Under BIRD's rule these score 0 for every model and stay in the denominator, so **the ceiling is 452/500**. This is faithful to the reference number (0.418). Swapping in corrected gold SQL would make results incomparable with it.
- **Paths not ported:** `predict`, `grep`, information and conversation answers, value anchors, SQL exemplars, cost budgets, and BigQuery shard wildcards. None of these is active in the BIRD configuration.
- **Invalid tool-call JSON:** a tool call whose arguments are not valid JSON is dropped. LangChain moves such calls to `invalid_tool_calls` the same way, so they get no observation.
- **Model retries:** a failed model call is retried 6 times with exponential backoff, like `invoke_with_retry`. A response without `choices` also counts as a failure.
- **Floating point:** vector distances are computed in float64. pgvector accumulates in float32, so exact ties could be ordered differently. No such tie appeared in the replay.
- **Term order:** when a Term represents more than 3 tables, the first 3 come from the store's union order as exported. Production fetches them per call. No difference appeared in the replay.

## Regenerating the catalog (dev only)

```bash
vendor/auto-ontology-eval/.venv/bin/python -m ao_lite.export_catalog \
    --env-file vendor/auto-ontology-eval/.env.nvidia
```

The script reads the Postgres connection details from the env file and never prints them.
