"""Short general-capability check: instruction following, knowledge, math, tool use.

Mirrors the kinds of checks the Halo judges run on the base model and the fine-tune, so a regression shows up
before submission. Every task runs through the same OpenAI-compatible endpoint with the same sampling.

  IFEval      google/IFEval, all 541 prompts, lm-eval's official strict/loose checkers
  MMLU-Pro    TIGER-Lab/MMLU-Pro test, 300 questions (fixed seed), 10-option multiple choice
  GSM8K       openai/gsm8k test, 300 problems (fixed seed), numeric match on the final answer
  BFCL        Berkeley Function Calling v3 "simple" (400) + "multiple" (200), single-call AST-style match

Usage: python run.py --base-url URL --model NAME --out results/NAME.json
"""

import argparse
import asyncio
import json
import os
import random
import re
import urllib.request
from pathlib import Path

from datasets import load_dataset
from lm_eval.tasks.ifeval.utils import process_results as ifeval_score
from openai import AsyncOpenAI

HERE = Path(__file__).parent
SAMPLE_SEED = 1234
LETTERS = "ABCDEFGHIJ"


async def chat(client, sem, args, messages, tools=None):
    kw = dict(model=args.model, messages=messages, temperature=args.temperature, top_p=args.top_p,
              max_tokens=args.max_tokens, seed=args.seed)
    if tools:
        kw["tools"] = tools
    async with sem:
        for attempt in range(4):
            try:
                r = await client.chat.completions.create(**kw)
                return r.choices[0].message, r.usage.completion_tokens, r.choices[0].finish_reason
            except Exception as e:  # transient server errors: retry, then score as empty
                err = e
                await asyncio.sleep(2 ** attempt)
    print("request failed:", err)
    return None, 0, "error"


# ---------- IFEval ----------
async def run_ifeval(client, sem, args):
    ds = list(load_dataset("google/IFEval", split="train"))[: args.limit]
    outs = await asyncio.gather(*[chat(client, sem, args, [{"role": "user", "content": d["prompt"]}]) for d in ds])
    rows, strict, loose, inst_s, inst_l, toks = [], 0, 0, [], [], []
    for d, (m, n, fin) in zip(ds, outs):
        text = (m.content or "") if m else ""
        s = ifeval_score(d, [text])
        strict += s["prompt_level_strict_acc"]; loose += s["prompt_level_loose_acc"]
        inst_s += s["inst_level_strict_acc"]; inst_l += s["inst_level_loose_acc"]; toks.append(n)
        rows.append({"key": d["key"], "response": text, "finish": fin, **{k: v for k, v in s.items()}})
    n = len(ds)
    return {"prompt_strict": strict / n, "prompt_loose": loose / n, "inst_strict": sum(inst_s) / len(inst_s),
            "inst_loose": sum(inst_l) / len(inst_l), "n": n, "avg_completion_tokens": sum(toks) / n}, rows


# ---------- MMLU-Pro ----------
def mmlu_answer(text):
    m = re.findall(r"answer is \(?([A-J])\)?", text or "")
    if m:
        return m[-1]
    m = re.findall(r"\b([A-J])\b", (text or "")[-50:])
    return m[-1] if m else None


async def run_mmlu_pro(client, sem, args):
    ds = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))
    ds = random.Random(SAMPLE_SEED).sample(ds, args.n_mmlu)
    def prompt(d):
        opts = "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(d["options"]))
        return (f"The following is a multiple choice question about {d['category']}.\n\n{d['question']}\n\n{opts}\n\n"
                'Think it through, then finish with "The answer is (X)" where X is the letter of the correct option.')
    outs = await asyncio.gather(*[chat(client, sem, args, [{"role": "user", "content": prompt(d)}]) for d in ds])
    rows, ok, toks = [], 0, []
    for d, (m, n, fin) in zip(ds, outs):
        text = (m.content or "") if m else ""
        pred = mmlu_answer(text); hit = pred == d["answer"]
        ok += hit; toks.append(n)
        rows.append({"question_id": d["question_id"], "pred": pred, "gold": d["answer"], "correct": hit, "finish": fin})
    return {"accuracy": ok / len(ds), "n": len(ds), "avg_completion_tokens": sum(toks) / len(ds)}, rows


# ---------- GSM8K ----------
def last_number(text):
    text = (text or "").replace(",", "").replace("$", "")
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    src = boxed[-1] if boxed else text
    nums = re.findall(r"-?\d+(?:\.\d+)?", src)
    return float(nums[-1]) if nums else None


async def run_gsm8k(client, sem, args):
    ds = list(load_dataset("openai/gsm8k", "main", split="test"))
    ds = random.Random(SAMPLE_SEED).sample(ds, args.n_gsm8k)
    p = "{q}\n\nSolve the problem. Put the final numeric answer in \\boxed{{}}."
    outs = await asyncio.gather(*[chat(client, sem, args, [{"role": "user", "content": p.format(q=d["question"])}])
                                  for d in ds])
    rows, ok, toks = [], 0, []
    for d, (m, n, fin) in zip(ds, outs):
        text = (m.content or "") if m else ""
        gold = float(d["answer"].split("####")[-1].strip().replace(",", ""))
        pred = last_number(text); hit = pred is not None and abs(pred - gold) < 1e-6
        ok += hit; toks.append(n)
        rows.append({"question": d["question"][:80], "pred": pred, "gold": gold, "correct": hit, "finish": fin})
    return {"accuracy": ok / len(ds), "n": len(ds), "avg_completion_tokens": sum(toks) / len(ds)}, rows


# ---------- BFCL (simple + multiple) ----------
def _schema(p):
    """BFCL uses Python-ish types ('dict', 'float', 'tuple'); map them to JSON Schema."""
    p = dict(p)
    t = p.get("type")
    p["type"] = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}.get(t, t)
    if "properties" in p:
        p["properties"] = {k: _schema(v) for k, v in p["properties"].items()}
    if "items" in p:
        p["items"] = _schema(p["items"])
    return p


def _norm(v):
    if isinstance(v, str):
        return re.sub(r"[\s\.,'\"\-_/]", "", v.lower())
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def bfcl_match(call_name, call_args, truth, name_map):
    (gt_name, gt_params), = truth.items()
    if name_map.get(call_name, call_name) != gt_name:
        return False
    for p, allowed in gt_params.items():
        if p not in call_args:
            if "" not in allowed and None not in allowed:
                return False
            continue
        if _norm(call_args[p]) not in [_norm(a) for a in allowed if a != ""]:
            return False
    return all(p in gt_params for p in call_args)


BFCL_URL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/"


def _bfcl_file(remote):
    local = HERE / "data" / remote.replace("/", "_")
    if not local.exists():
        local.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(BFCL_URL + remote, local)
    return local


async def run_bfcl(client, sem, args):
    items = []
    for cat in ("simple", "multiple"):
        qs = [json.loads(l) for l in open(_bfcl_file(f"BFCL_v3_{cat}.json"))]
        ans = {r["id"]: r["ground_truth"] for r in map(json.loads, open(_bfcl_file(f"possible_answer/BFCL_v3_{cat}.json")))}
        items += [(cat, q, ans[q["id"]]) for q in qs]

    def tools_for(q):
        name_map, tools = {}, []
        for f in q["function"]:
            safe = f["name"].replace(".", "_")
            name_map[safe] = f["name"]
            tools.append({"type": "function", "function": {"name": safe, "description": f["description"],
                                                            "parameters": _schema(f["parameters"])}})
        return tools, name_map

    prepared = [(cat, q, gt, *tools_for(q)) for cat, q, gt in items][:: (len(items) // args.limit if args.limit else 1)]
    outs = await asyncio.gather(*[chat(client, sem, args, q["question"][0], tools) for _, q, _, tools, _ in prepared])
    rows, by_cat, toks = [], {}, []
    for (cat, q, gt, _, name_map), (m, n, fin) in zip(prepared, outs):
        calls = (m.tool_calls or []) if m else []
        hit = False
        if len(calls) == 1:
            try:
                a = json.loads(calls[0].function.arguments or "{}")
                hit = bfcl_match(calls[0].function.name, a, gt[0], name_map)
            except json.JSONDecodeError:
                pass
        by_cat.setdefault(cat, []).append(hit); toks.append(n)
        rows.append({"id": q["id"], "n_calls": len(calls), "correct": hit, "finish": fin,
                     "calls": [(c.function.name, c.function.arguments) for c in calls]})
    allhits = [h for v in by_cat.values() for h in v]
    return {"accuracy": sum(allhits) / len(allhits), **{f"{c}_accuracy": sum(v) / len(v) for c, v in by_cat.items()},
            "n": len(allhits), "avg_completion_tokens": sum(toks) / len(toks)}, rows


TASKS = {"ifeval": run_ifeval, "mmlu_pro": run_mmlu_pro, "gsm8k": run_gsm8k, "bfcl": run_bfcl}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--n-mmlu", type=int, default=300)
    ap.add_argument("--n-gsm8k", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: cap IFEval/BFCL items")
    ap.add_argument("--concurrency", type=int, default=64)
    args = ap.parse_args()
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=1800, max_retries=0)
    sem = asyncio.Semaphore(args.concurrency)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    summary = json.loads(out.read_text()) if out.exists() else {}
    for t in args.tasks:
        res, rows = await TASKS[t](client, sem, args)
        summary[t] = res
        out.with_suffix(f".{t}.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
        out.write_text(json.dumps(summary, indent=2))
        print(t, json.dumps(res), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
