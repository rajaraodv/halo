"""Local (no API key) query embeddings matching NVIDIA's hosted `nvidia/nemotron-3.5-embed-1b`.

Hugging Face checkpoint: nvidia/Nemotron-3.5-Embed-1B-BF16
  revision ca306f290762413d93288ace2cb4dcdf2ab7635d (ungated, OpenMDW-1.1 license, ~3.1 GB download)
  Loaded with plain `transformers.AutoModel` (Mistral3Model, no trust_remote_code).

Recipe (from the model card / sentence-transformers config, text-only query path):
  * input string = the checkpoint's chat template with system="query:" and the user text,
    i.e. "query: " + text, where "[" and "<" in the user text get a U+200C (ZWNJ) appended
    (the template's mark_user_text). No BOS/EOS (add_special_tokens=False).
  * last_hidden_state -> mean pooling over all tokens (prefix included) -> L2 normalize.
  * 2048-dim output; hosted API vectors are also unit-norm (measured |v| = 1 +/- 2e-5).

Measured agreement vs the hosted API (input_type=query, truncate=END) on 50 real `retrieve`
queries from BIRD mini-dev captures (_dev/compare_local_api.py, API vectors in _dev/api_query_vectors.npz):
  * fp32 (MPS or CPU): cosine mean 1.00000, min 0.99998, p1/p5 0.99999 -> effectively identical.
  * bf16 (MPS):        cosine mean 0.99996, min 0.99985.
  * wrong prefix ("passage:") drops to mean 0.84, so the "query:" prefix is essential.
Speed (M-series, fp32): ~60-90 ms for a single query, ~10 ms/query batched on MPS; first load ~5 s.
"""
from __future__ import annotations

import threading

import numpy as np

DEFAULT_MODEL_ID = "nvidia/Nemotron-3.5-Embed-1B-BF16"
DEFAULT_REVISION = "ca306f290762413d93288ace2cb4dcdf2ab7635d"
QUERY_PREFIX = "query:"
MAX_LEN = 8192  # queries are short; the model supports 32768
BATCH_SIZE = 16

AGREEMENT = "fp32 cosine vs API on 50 queries: mean 1.00000, min 0.99998"

_LOCK = threading.Lock()
_CACHE: dict[tuple, tuple] = {}


def _pick_device(device: str | None) -> str:
    if device:
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load(model_id: str, device: str, dtype_name: str):
    key = (model_id, device, dtype_name)
    with _LOCK:
        if key not in _CACHE:
            import torch
            from transformers import AutoModel, AutoTokenizer

            rev = DEFAULT_REVISION if model_id == DEFAULT_MODEL_ID else None
            tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
            tok.padding_side = "right"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModel.from_pretrained(
                model_id, revision=rev, dtype=getattr(torch, dtype_name)
            ).to(device).eval()
            _CACHE[key] = (tok, model)
        return _CACHE[key]


def format_query(text: str, prefix: str = QUERY_PREFIX) -> str:
    """Render exactly what the checkpoint's chat template renders for a text-only input."""
    body = text.replace("[", "[‌").replace("<", "<‌")
    return prefix.rstrip(" ") + " " + body


def embed_queries_local(
    texts: list[str],
    model_id: str | None = None,
    device: str | None = None,
    dtype: str = "float32",
    prefix: str = QUERY_PREFIX,
) -> np.ndarray:
    """Embed search queries locally. Returns (n, 2048) float32, L2-normalized rows."""
    import torch

    model_id = model_id or DEFAULT_MODEL_ID
    device = _pick_device(device)
    tok, model = _load(model_id, device, dtype)
    out = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = [format_query(t, prefix) for t in texts[i : i + BATCH_SIZE]]
        enc = tok(
            batch,
            add_special_tokens=False,
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            hidden = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            emb = (hidden * mask).sum(1) / mask.sum(1)
            emb = torch.nn.functional.normalize(emb.float(), dim=-1)
        out.append(emb.cpu().numpy())
    if not out:
        return np.zeros((0, 2048), dtype=np.float32)
    return np.concatenate(out).astype(np.float32)
