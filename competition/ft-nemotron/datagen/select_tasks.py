"""Restrict auto-ontology-eval's built Gym task file to the questions we ran.

Reconstructed from two inline python blocks that were run during generation
(logic unchanged, wrapped as two subcommands):

  dbs     keep only tasks on the 18 BIRD train DBs whose Auto Ontology catalog
          compiled cleanly (1851 -> 703 tasks in the original run).
  retry   keep only tasks that did NOT execution-match in a previous run
          (703 -> 280 in the original run), for the second teacher pass.

Usage (from the auto-ontology-eval checkout; TASKS is
resources_servers/auto_ontology_sql/data/tasks.jsonl):
  python select_tasks.py dbs   TASKS
  python select_tasks.py retry TASKS PASS1_DIR/birdtrain.jsonl
"""

import json
import sys

# The 18 DBs whose semantic-layer compile finished before the ingest LLM endpoint failed.
COMPILED_DBS = set(
    "address app_store beer_factory book_publishing_company books car_retails cars "
    "chicago_crime college_completion computer_student cookbook cs_semester disney "
    "european_football_1 food_inspection genes hockey human_resources".split()
)


def _db(r):
    s = json.dumps(r)
    for d in COMPILED_DBS:
        if f'"db_id": "{d}"' in s:
            return d
    return None


def main():
    mode, tasks = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in open(tasks)]
    if mode == "dbs":
        keep = [r for r in rows if _db(r)]
    elif mode == "retry":
        out = [json.loads(l) for l in open(sys.argv[3])]
        bad = {r["task_id"] for r in out if not float(r.get("execution_match") or 0)}
        keep = [r for r in rows if r.get("task_id") in bad or r.get("verifier_metadata", {}).get("task_id") in bad]
    else:
        raise SystemExit(f"unknown mode {mode!r}")
    open(tasks, "w").write("".join(json.dumps(r) + "\n" for r in keep))
    print(len(rows), "->", len(keep))


if __name__ == "__main__":
    main()
