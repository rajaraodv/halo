"""One-command BIRD Mini-Dev eval of the Auto Ontology ReAct agent, offline.

    python -m ao_lite.eval --base-url http://localhost:8000/v1 --model NAME \
        --seed 0 --out results_seed0.jsonl

Runs all 500 Mini-Dev questions (``--limit N`` for the first N) through the
ReAct agent (retrieve / run_sql / submit) against an OpenAI-compatible
endpoint, grades each submitted query with BIRD's set-equality rule exactly as
``ontology_sql_eval/gym/exec_match.py`` does for BIRD (prediction then gold
under ONE shared 30 s limit; any failure scores 0 and stays in the
denominator), and prints accuracy overall and by difficulty, average tool /
retrieve calls, average completion tokens and failure counts.

Query embeddings: the NVIDIA API when ``NVIDIA_API_KEY`` is set, else the
local Hugging Face model (``--embed local`` forces it).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "data" / "minidev.json"
DEFAULT_SQLITE_ROOT = HERE / "data" / "bird_dev"
GRADE_TIMEOUT_S = 30.0  # resources_servers/auto_ontology_sql sql_execution_timeout_s


# ---- grading (exec_match.py, BIRD shared-timeout rule) ----------------------


def _run_sqlite(db_path: Path, sql: str, timeout_s: float) -> tuple[list | None, str]:
    if timeout_s <= 0:
        return None, "timeout"
    deadline = time.monotonic() + timeout_s
    try:
        with sqlite3.connect(str(db_path)) as conn:
            conn.text_factory = lambda b: b.decode(errors="ignore")
            conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
            return conn.execute(sql).fetchall(), ""
    except Exception:
        if time.monotonic() > deadline:
            return None, "timeout"
        return None, "error"


def result_sets_match(gold: list, pred: list) -> bool:
    try:
        return set(gold) == set(pred)
    except TypeError:
        try:
            return sorted(map(repr, gold)) == sorted(map(repr, pred))
        except Exception:
            return False


def grade(db_path: Path, gold_sql: str, pred_sql: str | None) -> tuple[bool, str | None]:
    """``_execute_and_compare_shared_timeout``: (match, error_tag)."""
    budget = GRADE_TIMEOUT_S
    start = time.monotonic()
    if pred_sql is None:
        pred_rows, pred_status = None, "missing"
    else:
        pred_rows, pred_status = _run_sqlite(db_path, pred_sql, budget)
    remaining = budget - (time.monotonic() - start)
    gold_rows = None
    if remaining > 0:
        gold_rows, _ = _run_sqlite(db_path, gold_sql, remaining)
    if pred_rows is None:
        return False, f"pred_sql_{pred_status or 'error'}"
    if gold_rows is None:
        return False, "gold_sql_scored"
    return result_sets_match(gold_rows, pred_rows), None


# ---- driver -------------------------------------------------------------------


def summarize(rows: list[dict]) -> dict[str, Any]:
    n = len(rows)
    by_diff: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_diff[r["difficulty"]].append(r["reward"])
    failures = Counter(r["failure"] for r in rows if r["reward"] == 0)
    return {
        "n": n,
        "accuracy": sum(r["reward"] for r in rows) / n if n else 0.0,
        "by_difficulty": {
            d: {"n": len(v), "accuracy": sum(v) / len(v)} for d, v in sorted(by_diff.items())
        },
        "avg_tool_calls": statistics.mean(r["tool_calls"] for r in rows) if n else 0,
        "avg_retrieve_calls": statistics.mean(r["tool_counts"].get("retrieve", 0) for r in rows)
        if n
        else 0,
        "avg_run_sql_calls": statistics.mean(r["tool_counts"].get("run_sql", 0) for r in rows)
        if n
        else 0,
        "avg_completion_tokens": statistics.mean(r["usage"]["completion_tokens"] for r in rows)
        if n
        else 0,
        "avg_prompt_tokens": statistics.mean(r["usage"]["prompt_tokens"] for r in rows) if n else 0,
        "avg_model_calls": statistics.mean(r["usage"]["model_calls"] for r in rows) if n else 0,
        "end_reasons": dict(Counter(r["reason"] for r in rows)),
        "failures": dict(failures),
    }


def print_summary(s: dict[str, Any], label: str = "") -> None:
    print(f"\n== ao_lite BIRD Mini-Dev {label}==")
    print(f"accuracy: {s['accuracy']:.4f}  ({round(s['accuracy'] * s['n'])}/{s['n']})")
    for d in ("simple", "moderate", "challenging"):
        if d in s["by_difficulty"]:
            v = s["by_difficulty"][d]
            print(f"  {d:12s} {v['accuracy']:.4f}  (n={v['n']})")
    print(f"avg tool calls: {s['avg_tool_calls']:.2f}   avg retrieve calls: {s['avg_retrieve_calls']:.2f}"
          f"   avg run_sql calls: {s['avg_run_sql_calls']:.2f}")
    print(f"avg completion tokens/question: {s['avg_completion_tokens']:.0f}   "
          f"avg prompt tokens/question: {s['avg_prompt_tokens']:.0f}   avg model calls: {s['avg_model_calls']:.2f}")
    print(f"episode end reasons: {s['end_reasons']}")
    print(f"failures (reward 0): {s['failures']}")


def run_seed(args: argparse.Namespace, seed: int | None, out_path: Path) -> dict[str, Any]:
    from openai import OpenAI

    from ao_lite import agent
    from ao_lite.embed import Embedder
    from ao_lite.fetch_data import ensure_databases

    sqlite_root = ensure_databases(args.sqlite_root)
    questions = json.loads(QUESTIONS.read_text())
    items = list(enumerate(questions))
    if args.limit:
        items = items[: args.limit]

    done: dict[int, dict] = {}
    if args.resume and out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["index"]] = r
    todo = [(i, q) for i, q in items if i not in done]

    client = OpenAI(base_url=args.base_url, api_key=args.api_key, max_retries=0)
    settings = agent.ModelSettings(
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=seed,
        enable_thinking=None if args.no_thinking_kwarg else (not args.disable_thinking),
    )
    embed = Embedder(backend=args.embed, device=args.embed_device)
    lock = threading.Lock()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(out_path, "a" if args.resume else "w")
    for r in done.values():
        if not args.resume:
            fh.write(json.dumps(r) + "\n")

    def work(i: int, q: dict) -> dict:
        t0 = time.time()
        try:
            ep = agent.run_episode(
                client, settings, q["db_id"], q["question"], q.get("evidence"), embed, sqlite_root
            )
        except Exception as error:  # noqa: BLE001 — one broken question must not end the run
            ep = {"sql": None, "reason": f"agent_error: {error}", "tool_calls": 0,
                  "tool_counts": {}, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "model_calls": 0},
                  "trace": []}
        sql = (ep["sql"] or "").strip() or None
        match, err = grade(sqlite_root / q["db_id"] / f"{q['db_id']}.sqlite", q["SQL"], sql)
        if match:
            failure = "none"
        elif sql is None:
            failure = "no_model_output"
        elif err == "pred_sql_timeout":
            failure = "execution_timeout"
        elif err == "pred_sql_error":
            failure = "execution_error"
        elif err == "gold_sql_scored":
            failure = "gold_failure_scored"
        else:
            failure = "wrong_result"
        return {
            "index": i,
            "question_id": q.get("question_id"),
            "db_id": q["db_id"],
            "difficulty": q.get("difficulty"),
            "question": q["question"],
            "seed": seed,
            "pred_sql": sql,
            "gold_sql": q["SQL"],
            "reward": 1.0 if match else 0.0,
            "failure": failure,
            "reason": ep["reason"],
            "tool_calls": ep["tool_calls"],
            "tool_counts": ep["tool_counts"],
            "usage": ep["usage"],
            "elapsed_s": round(time.time() - t0, 2),
            "trace": ep["trace"] if args.save_traces else None,
        }

    rows = list(done.values())
    with ThreadPoolExecutor(args.concurrency) as pool:
        futures = [pool.submit(work, i, q) for i, q in todo]
        for k, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            rows.append(r)
            with lock:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
            if k % 10 == 0 or k == len(futures):
                acc = sum(x["reward"] for x in rows) / len(rows)
                print(f"[seed {seed}] {len(rows)}/{len(items)} done, running accuracy {acc:.3f}",
                      file=sys.stderr, flush=True)
    fh.close()
    rows.sort(key=lambda r: r["index"])
    s = summarize(rows)
    s.update({"seed": seed, "model": args.model, "base_url": args.base_url,
              "embed_backend": embed.backend, "max_tokens": args.max_tokens,
              "temperature": args.temperature, "top_p": args.top_p})
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(s, indent=2))
    print_summary(s, f"(seed {seed}) ")
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline Auto Ontology ReAct eval on BIRD Mini-Dev.")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint, e.g. http://localhost:8000/v1")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="*", help="run several seeds back to back (overrides --seed)")
    ap.add_argument("--out", type=Path, default=Path("ao_lite_results.jsonl"),
                    help="per-question JSONL; with --seeds, '_seed<N>' is inserted before the suffix")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=16384,
                    help="per model call (the recorded reference run used 16384)")
    ap.add_argument("--disable-thinking", action="store_true",
                    help="send chat_template_kwargs.enable_thinking=false (default true, as recorded)")
    ap.add_argument("--no-thinking-kwarg", action="store_true",
                    help="do not send chat_template_kwargs at all")
    ap.add_argument("--embed", choices=["auto", "api", "local"], default="auto")
    ap.add_argument("--embed-device", default=None, help="local embedder device (cuda/mps/cpu)")
    ap.add_argument("--sqlite-root", type=Path, default=DEFAULT_SQLITE_ROOT,
                    help="dir with <db_id>/<db_id>.sqlite; downloaded here if missing")
    ap.add_argument("--resume", action="store_true", help="skip questions already in --out")
    ap.add_argument("--save-traces", action="store_true", help="keep each episode's message trace")
    args = ap.parse_args()

    seeds = args.seeds if args.seeds else [args.seed]
    summaries = []
    for seed in seeds:
        out = args.out
        if args.seeds:
            out = out.with_name(f"{out.stem}_seed{seed}{out.suffix}")
        summaries.append(run_seed(args, seed, out))
    if len(summaries) > 1:
        accs = [s["accuracy"] for s in summaries]
        print(f"\n== {len(accs)} seeds: accuracy mean {statistics.mean(accs):.4f} "
              f"std {statistics.pstdev(accs):.4f} ({', '.join(f'{a:.4f}' for a in accs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
