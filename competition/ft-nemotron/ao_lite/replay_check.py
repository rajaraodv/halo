"""Fidelity test: replay a recorded Auto Ontology run's tool calls through ao_lite.

The reference run captured every model call. For each task, the last request
of the ReAct model holds the whole conversation: every assistant tool call and
the tool observation Auto Ontology returned for it, in order; the last
response holds the final call (usually the accepted ``submit``). This replays
those calls, in order, through ao_lite's loop bookkeeping and tools, and diffs
each observation against the recorded one.

    python -m ao_lite.replay_check \
        --run-dir results/bird_minidev_lightning_base/treatment \
        --env-file vendor/auto-ontology-eval/.env.nvidia

The query embedder defaults to the NVIDIA API (as recorded), with the key read
from ``DEFAULT_MODELS_API_KEY`` / ``EMBED_API_KEY`` in the env file (never
printed), so differences reflect the port rather than the embedder.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import json
import logging
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ao_lite import agent, prompts
from ao_lite.embed import Embedder

REPO = Path(__file__).resolve().parent.parent
DEFAULT_RUN = REPO / "results/bird_minidev_lightning_base/treatment"
DEFAULT_ENV = REPO / "vendor/auto-ontology-eval/.env.nvidia"
DEFAULT_SQLITE = REPO / "vendor/auto-ontology-eval/datasets/bird/dev"


def _env_key(path: Path) -> str:
    vals = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip()
    return vals.get("EMBED_API_KEY") or vals.get("DEFAULT_MODELS_API_KEY") or ""


def load_episode(path: str) -> dict | None:
    lines = [json.loads(line) for line in open(path)]
    lines = [
        x
        for x in lines
        if x["model_ref"]["name"] == "auto_ontology_reasoning_model"
        and x.get("request", {}).get("messages")
    ]
    if not lines:
        return None
    last = lines[-1]
    return {
        "messages": last["request"]["messages"],
        "tools": last["request"].get("tools"),
        "final": ((last.get("response") or {}).get("choices") or [{}])[0].get("message"),
        "first_tools": lines[0]["request"].get("tools"),
    }


def _calls(message: dict) -> list[tuple[str, dict, str]]:
    out = []
    for tc in message.get("tool_calls") or []:
        fn = tc["function"]
        try:
            args = json.loads(fn["arguments"]) if fn["arguments"] else {}
        except json.JSONDecodeError:
            continue
        if isinstance(args, dict):
            out.append((fn["name"], args, tc.get("id")))
    return out


def replay(task: dict, ep: dict, embed, sqlite_root: Path) -> dict:
    ctx = agent.new_episode(task["db_id"], embed, sqlite_root)
    session = agent.ToolSession(ctx)
    msgs = ep["messages"]
    records = []
    checks = {
        "system": msgs[0]["content"] == agent.system_prompt(),
        "user": msgs[1]["content"] == agent.user_message(task["question"], task.get("evidence")),
    }
    offered = [t["function"]["name"] for t in agent.tools()]
    i = 2
    diverged = False
    while i < len(msgs):
        m = msgs[i]
        if m["role"] == "user":
            if m["content"] == prompts.LAST_CALL:
                offered = [t["function"]["name"] for t in agent.tools(last_turn=True)]
            i += 1
            continue
        if m["role"] == "assistant":
            calls = _calls(m)
            j = i + 1
            recorded = []
            while j < len(msgs) and msgs[j]["role"] == "tool":
                recorded.append(msgs[j]["content"])
                j += 1
            if calls:
                outs = session.handle_reply([(n, a) for n, a, _ in calls], offered)
                for k, (name, args, _id) in enumerate(calls):
                    got = outs[k][0] if k < len(outs) else None
                    want = recorded[k] if k < len(recorded) else None
                    same = got == want
                    records.append(
                        {
                            "tool": name,
                            "args": args,
                            "match": same,
                            "clean_prefix": not diverged,
                            "got": got,
                            "want": want,
                        }
                    )
                    if not same and name == "retrieve":
                        diverged = True
            i = j
            continue
        i += 1
    # The final response: its submit was accepted iff the run ended with that SQL.
    final = ep.get("final") or {}
    calls = _calls(final)
    final_obs = None
    if calls:
        outs = session.handle_reply([(n, a) for n, a, _ in calls], offered)
        for (name, args, _), (obs, ans) in zip(calls, outs):
            if name == "submit":
                final_obs = obs
                rec_sql = (task.get("extracted_sql") or "").strip()
                accepted_in_run = bool(rec_sql) and rec_sql == str(args.get("sql") or "").strip().rstrip(";")
                records.append(
                    {
                        "tool": "submit(final)",
                        "args": args,
                        "match": (obs == "Accepted.") == accepted_in_run,
                        "clean_prefix": not diverged,
                        "got": obs,
                        "want": "Accepted." if accepted_in_run else "(not accepted)",
                    }
                )
    return {"task": task["task_index"], "db_id": task["db_id"], "checks": checks, "records": records, "final": final_obs}


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay recorded AO tool calls through ao_lite.")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--env-file", type=Path, default=DEFAULT_ENV)
    ap.add_argument("--sqlite-root", type=Path, default=DEFAULT_SQLITE)
    ap.add_argument("--embed", choices=["api", "local"], default="api")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tasks", type=str, default=None, help="comma-separated task indexes")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "_dev" / "replay_report.jsonl")
    args = ap.parse_args()

    tasks = []
    for line in open(args.run_dir / "bird.jsonl"):
        r = json.loads(line)
        rollout = (r.get("ng_model_call_capture") or {}).get("rollout_id") or (
            f"{r['_ng_task_index']}-{r['_ng_rollout_index']}"
        )
        attempt = int(r.get("_ng_attempt_index") or 0)
        name = rollout if (not attempt or rollout.endswith(f"-a{attempt}")) else f"{rollout}-a{attempt}"
        tasks.append(
            {
                "task_index": rollout,
                "capture": str(args.run_dir / "model_call_capture" / f"{name}.capture.jsonl"),
                "db_id": r["db_id"],
                "question": r["question"],
                "evidence": r.get("evidence") or "",
                "extracted_sql": r.get("extracted_sql"),
                "reward": r.get("reward"),
            }
        )
    if args.tasks:
        want = set(args.tasks.split(","))
        tasks = [t for t in tasks if t["task_index"] in want or t["task_index"].split("-")[0] in want]
    if args.limit:
        tasks = tasks[: args.limit]

    key = _env_key(args.env_file) if args.embed == "api" else None
    embed = Embedder(backend=args.embed, api_key=key)

    def work(task: dict):
        if not os.path.exists(task["capture"]):
            return None
        ep = load_episode(task["capture"])
        if ep is None:
            return None
        return replay(task, ep, embed, args.sqlite_root)

    logging.disable(logging.WARNING)
    with ThreadPoolExecutor(args.workers) as pool:
        results = [r for r in pool.map(work, tasks) if r is not None]
    print(f"tasks: {len(tasks)}; with a ReAct capture: {len(results)}")

    stats = defaultdict(Counter)
    for r in results:
        for c, ok in r["checks"].items():
            stats["prompt:" + c][ok] += 1
        for rec in r["records"]:
            stats[rec["tool"]][rec["match"]] += 1
            if rec["clean_prefix"]:
                stats[rec["tool"] + " (no earlier retrieve diff)"][rec["match"]] += 1
    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"episodes replayed: {len(results)}")
    for name in sorted(stats):
        c = stats[name]
        n = c[True] + c[False]
        print(f"  {name:45s} {c[True]:5d}/{n:<5d} exact = {c[True] / n:.1%}" if n else name)
    shown = 0
    for r in results:
        for rec in r["records"]:
            if not rec["match"] and shown < 3 and rec["clean_prefix"]:
                shown += 1
                print(f"\n--- task {r['task']} ({r['db_id']}) {rec['tool']} {json.dumps(rec['args'])[:200]}")
                diff = difflib.unified_diff(
                    (rec["want"] or "").splitlines(), (rec["got"] or "").splitlines(),
                    "recorded", "ao_lite", lineterm="", n=1,
                )
                print("\n".join(list(diff)[:40]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
