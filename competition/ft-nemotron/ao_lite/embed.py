"""Query embeddings for ``retrieve``: NVIDIA API when a key is set, else a local model.

Production (``auto_ontology/utils/embedding.py``) embeds a search string with
``nvidia/nemotron-3.5-embed-1b`` on integrate.api.nvidia.com, as
``input_type="query"``, ``truncate="END"``, text stripped. The local fallback
runs the same model from Hugging Face (``nvidia/Nemotron-3.5-Embed-1B-BF16``,
see ``embed_local.py``); measured cosine vs the API on 50 real queries: mean
1.00000, min 0.99998.

Every vector is cached on disk, keyed by backend + text, so repeated queries
(common across seeds) cost nothing.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path

import numpy as np

API_URL = "https://integrate.api.nvidia.com/v1"
API_MODEL = "nvidia/nemotron-3.5-embed-1b"
DEFAULT_CACHE = Path(__file__).resolve().parent / "cache" / "query_embeddings"


class Embedder:
    def __init__(
        self,
        backend: str = "auto",
        cache_dir: Path | str | None = DEFAULT_CACHE,
        api_key: str | None = None,
        api_url: str = API_URL,
        api_model: str = API_MODEL,
        device: str | None = None,
    ) -> None:
        api_key = api_key or os.environ.get("NVIDIA_API_KEY") or ""
        if backend == "auto":
            backend = "api" if api_key else "local"
        if backend == "api" and not api_key:
            raise ValueError("embed backend 'api' needs NVIDIA_API_KEY")
        self.backend = backend
        self._api_key = api_key
        self._api_url = api_url
        self._api_model = api_model
        self._device = device
        self._client = None
        self._lock = threading.Lock()
        self.cache_dir = Path(cache_dir) / backend if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: dict[str, np.ndarray] = {}

    def _key(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def __call__(self, text: str) -> np.ndarray:
        text = (text or "").strip()
        key = self._key(text)
        if key in self._mem:
            return self._mem[key]
        path = self.cache_dir / f"{key}.npy" if self.cache_dir else None
        if path is not None and path.exists():
            vec = np.load(path)
        else:
            vec = self._embed(text)
            if path is not None:
                tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp.npy")
                np.save(tmp, vec)
                os.replace(tmp, path)
        self._mem[key] = vec
        return vec

    def _embed(self, text: str) -> np.ndarray:
        if self.backend == "api":
            return self._embed_api(text)
        from ao_lite.embed_local import embed_queries_local

        with self._lock:
            return embed_queries_local([text], device=self._device)[0].astype(np.float32)

    def _embed_api(self, text: str) -> np.ndarray:
        from openai import APIConnectionError, APIStatusError, OpenAI

        if self._client is None:
            self._client = OpenAI(base_url=self._api_url, api_key=self._api_key, max_retries=0)
        for attempt in range(1, 7):
            try:
                resp = self._client.embeddings.create(
                    model=self._api_model,
                    input=[text],
                    encoding_format="float",
                    extra_body={"input_type": "query", "truncate": "END", "modality": "text"},
                    timeout=60,
                )
                return np.asarray(resp.data[0].embedding, dtype=np.float32)
            except (APIConnectionError, APIStatusError) as exc:
                transient = isinstance(exc, APIConnectionError) or (
                    exc.status_code in (408, 429) or exc.status_code >= 500
                )
                if attempt == 6 or not transient:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("unreachable")
