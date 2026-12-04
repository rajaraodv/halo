"""Extract ~50 distinct `retrieve` queries from model-call captures and embed them with the
hosted NVIDIA API (input_type=query). Saves texts + float32 vectors to api_query_vectors.npz.
The API key is read from .env.nvidia and never printed."""
import glob
import json
import random
from pathlib import Path

import numpy as np
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
CAP = ROOT / "results/bird_minidev_lightning_base/treatment/model_call_capture"
ENV = ROOT / "vendor/auto-ontology-eval/.env.nvidia"
OUT = ROOT / "ao_lite/_dev/api_query_vectors.npz"
N = 50


def read_key() -> str:
    for line in ENV.read_text().splitlines():
        line = line.strip()
        if line.startswith("DEFAULT_MODELS_API_KEY"):
            v = line.split("=", 1)[1].strip()
            if v.startswith("export "):
                v = v[7:]
            return v.strip().strip('"').strip("'")
    raise SystemExit("key not found")


def collect() -> list[str]:
    seen: dict[str, None] = {}
    for f in sorted(glob.glob(str(CAP / "*.jsonl"))):
        for line in open(f):
            try:
                rec = json.loads(line)
            except Exception:
                continue
            for m in (rec.get("request") or {}).get("messages") or []:
                if m.get("role") != "assistant":
                    continue
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    if fn.get("name") != "retrieve":
                        continue
                    try:
                        q = json.loads(fn.get("arguments") or "{}").get("query")
                    except Exception:
                        continue
                    if isinstance(q, str) and q.strip():
                        seen.setdefault(q, None)
    qs = list(seen)
    print(f"distinct retrieve queries: {len(qs)}")
    random.Random(0).shuffle(qs)
    return qs[:N]


def main():
    texts = collect()
    client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=read_key())
    r = client.embeddings.create(
        model="nvidia/nemotron-3.5-embed-1b",
        input=texts,
        encoding_format="float",
        extra_body={"input_type": "query", "truncate": "END", "modality": "text"},
    )
    vecs = np.asarray([d.embedding for d in sorted(r.data, key=lambda d: d.index)], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1)
    print("shape", vecs.shape, "norm min/max", norms.min(), norms.max())
    np.savez(OUT, texts=np.array(texts, dtype=str), vectors=vecs)
    print("saved", OUT)
    for t in texts[:5]:
        print("  ", repr(t))


if __name__ == "__main__":
    main()
