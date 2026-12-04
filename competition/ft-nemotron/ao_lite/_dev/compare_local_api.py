"""Compare embed_local vs saved API query vectors across a few variants. Run from repo root:
   ao_lite/.venv/bin/python -m ao_lite._dev.compare_local_api  (or directly with sys.path tweak)"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from ao_lite import embed_local as E  # noqa: E402

d = np.load(Path(__file__).with_name("api_query_vectors.npz"))
texts = [str(t) for t in d["texts"]]
api = d["vectors"].astype(np.float32)
print("API norms min/max", np.linalg.norm(api, axis=1).min(), np.linalg.norm(api, axis=1).max())

# check our manual template matches the checkpoint chat template
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(E.DEFAULT_MODEL_ID, revision=E.DEFAULT_REVISION)
for t in texts[:10] + ["a [b] <c> test"]:
    r = tok.apply_chat_template(
        [{"role": "system", "content": "query:"}, {"role": "user", "content": t}], tokenize=False
    )
    assert r == E.format_query(t), (r, E.format_query(t))
print("template check ok")


def stats(name, loc):
    cos = (loc / np.linalg.norm(loc, axis=1, keepdims=True) * api).sum(1)
    p = np.percentile(cos, [1, 5, 50])
    print(f"{name:40s} mean={cos.mean():.5f} min={cos.min():.5f} p1={p[0]:.5f} p5={p[1]:.5f} median={p[2]:.5f}")
    return cos


variants = sys.argv[1:] or ["mps:float32", "mps:bfloat16", "cpu:float32", "cpu:bfloat16"]
for v in variants:
    dev, dt = v.split(":")[:2]
    prefix = v.split(":", 2)[2] if v.count(":") >= 2 else E.QUERY_PREFIX
    E._CACHE.clear()
    E.embed_queries_local(texts[:2], device=dev, dtype=dt, prefix=prefix)  # warm load
    t0 = time.time()
    loc = E.embed_queries_local(texts, device=dev, dtype=dt, prefix=prefix)
    el = time.time() - t0
    t0 = time.time()
    for t in texts[:10]:
        E.embed_queries_local([t], device=dev, dtype=dt, prefix=prefix)
    single = (time.time() - t0) / 10
    cos = stats(f"{dev} {dt} prefix={prefix!r}", loc)
    print(f"   batch-50 {el:.2f}s ({el/len(texts)*1000:.0f} ms/q), single-query {single*1000:.0f} ms; worst: {texts[int(cos.argmin())]!r}")
