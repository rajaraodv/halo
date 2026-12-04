"""Turn verified-correct teacher rollouts into Halo SFT rows.

Each row: {"prompt": [system, user, assistant(reasoning_content, tool_calls), tool, ..., assistant(submit)],
           "tools": [...], "task_id", "db_id"}.
Only rollouts whose submitted SQL execution-matches the gold answer are kept, one per question
(first passing run wins, in the order the run dirs are given).

Usage: python build_sft.py OUT.jsonl RUN_DIR [RUN_DIR ...]
"""

import json
import sys
from pathlib import Path


def _j(x):
    return json.loads(x) if isinstance(x, str) else x


def trajectory(capture: Path):
    calls = [json.loads(l) for l in capture.open()]
    react = []
    for c in calls:
        req = _j(c["request"])
        if not req.get("tools"):
            continue  # the discarded policy-model call
        if c.get("status_code") != 200:
            return None
        resp = _j(c["response"])
        react.append((req, resp["choices"][0]["message"], resp["choices"][0].get("finish_reason")))
    if not react:
        return None
    final_req, final_msg, _ = react[-1]
    msgs = [dict(m) for m in final_req["messages"]]
    assistants = [m for m in msgs if m["role"] == "assistant"]
    if len(assistants) != len(react) - 1:
        return None  # history doesn't line up with the calls we saw
    for m, (_, resp_msg, _) in zip(assistants, react[:-1]):
        if resp_msg.get("reasoning"):
            m["reasoning_content"] = resp_msg["reasoning"]
    last = {"role": "assistant", "content": final_msg.get("content") or "",
            "tool_calls": final_msg.get("tool_calls") or []}
    if final_msg.get("reasoning"):
        last["reasoning_content"] = final_msg["reasoning"]
    msgs.append(last)
    if not any(tc["function"]["name"] == "submit" for tc in last["tool_calls"]):
        return None  # must end by submitting
    for m in msgs:
        if m["role"] == "assistant":
            m["content"] = m.get("content") if m.get("content") not in (None, "None") else ""
            for tc in m.get("tool_calls") or []:
                tc["function"]["arguments"] = _j(tc["function"]["arguments"])
    return msgs, final_req["tools"]


def main():
    out, runs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    seen, rows, skipped = set(), [], 0
    for run in runs:
        for line in (run / "birdtrain.jsonl").open():
            r = json.loads(line)
            if r["task_id"] in seen or not float(r.get("execution_match") or 0):
                continue
            cap = run / "model_call_capture" / f"{r['_ng_task_index']}-0.capture.jsonl"
            t = cap.exists() and trajectory(cap)
            if not t:
                skipped += 1
                continue
            msgs, tools = t
            seen.add(r["task_id"])
            rows.append({"prompt": msgs, "tools": tools, "task_id": r["task_id"], "db_id": r["db_id"]})
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    n_calls = [sum(len(m.get("tool_calls") or []) for m in r["prompt"]) for r in rows]
    n_ret = [sum(1 for m in r["prompt"] for tc in (m.get("tool_calls") or []) if tc["function"]["name"] == "retrieve") for r in rows]
    print(f"rows={len(rows)} skipped={skipped} dbs={len({r['db_id'] for r in rows})} "
          f"avg_tool_calls={sum(n_calls)/len(rows):.1f} avg_retrieve={sum(n_ret)/len(rows):.2f}")


if __name__ == "__main__":
    main()
