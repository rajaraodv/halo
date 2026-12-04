"""The exported catalog of one BIRD database, and the searches over it.

Replaces, at eval time, the three stores Auto Ontology's ``retrieve`` reads:

* ``vdb.semantic_layer`` / ``vdb.data_objects_layer`` (pgvector, halfvec,
  cosine): exact numpy search over the exported float16 vectors. Production
  runs ``ORDER BY embedding <=> $1::halfvec LIMIT k`` with a ``label`` +
  ``database_name`` filter; on a catalog this small Postgres plans it as a
  sequential scan + sort, i.e. exact search, so exact search here is faithful.
  The query vector is rounded to float16 first, as the ``::halfvec`` cast does.
* ``dal/search.py`` ``fetch_global_search``: substring name/description search
  with the same ranking (name hit first, then shorter lower(name), then
  lower(name) in C collation, then id) and limit.
* The DAL lookups (tables, attribute owners, term tables, coverage, join
  routes, sibling catalog, row counts): precomputed by ``export_catalog.py``.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

CATALOG_DIR = Path(__file__).resolve().parent / "catalog"

PHYSICAL = {"Table", "Column"}


class DbCatalog:
    def __init__(self, db_id: str, root: Path = CATALOG_DIR) -> None:
        data = json.loads((root / f"{db_id}.json").read_text())
        glob = _global(str(root))
        self.db_id = db_id
        self.schema_ids: list[str] = data["schema_ids"]
        self.tables: dict[str, dict] = data["tables"]
        self.catalog_tables: list[dict] = data["catalog_tables"]
        self.expand: dict[str, dict] = {**glob["expand"], **data["expand"]}
        self.attr_ctx: dict[str, dict] = {**glob["attr_ctx"], **data["attr_ctx"]}
        self.term_tables: dict[str, list[str]] = data["term_tables"]
        self.covered = {
            "Column": set(data["covered_columns"]),
            "Table": set(data["covered_tables"]),
        }
        self.anchors: dict[str, str | None] = data["anchors"]
        self.joins: dict[str, list[dict]] = data["joins"]
        self.row_counts: dict[str, int | None] = data["row_counts"]
        self.check_schema: dict[str, dict[str, list[str]]] = data["check_schema"]
        vecs = np.load(root / f"{db_id}.npz")
        self._stores = {
            "semantic": (data["semantic_rows"], _unit(vecs["semantic"])),
            "data": (data["data_rows"], _unit(vecs["data"])),
        }
        self._lex_semantic: list[dict] = glob["lexical_semantic"]
        self._lex_physical: list[dict] = [
            t for t in data["lexical_tables"]
        ] + data["lexical_columns"]

    # ---- vector search -------------------------------------------------
    def vector_search(
        self, store: str, query_vec: np.ndarray, label: str, k: int
    ) -> list[dict]:
        """Top-*k* rows of *label* by cosine distance: ``{"text","metadata","_distance"}``-like rows."""
        rows, mat = self._stores[store]
        idx = [i for i, r in enumerate(rows) if r["label"] == label]
        if not idx:
            return []
        q = np.asarray(query_vec, dtype=np.float32).astype(np.float16).astype(np.float64)
        q = q / (np.linalg.norm(q) or 1.0)
        dist = 1.0 - mat[idx] @ q
        order = np.argsort(dist, kind="stable")[:k]
        return [dict(rows[idx[j]], score=float(dist[j])) for j in order]

    # ---- name search ---------------------------------------------------
    def name_search(
        self,
        tokens: list[str],
        object_types: set[str],
        *,
        include_description: bool,
        physical_scope: bool,
        limit: int = 10,
    ) -> list[dict]:
        """``fetch_global_search`` without synonyms, tags or zones.

        *physical_scope* is the db-scoped call (``data_ids`` = this database's
        schemas), which admits only Table and Column; otherwise the semantic
        kinds are searched across every (dev) database, as production does.
        """
        if not tokens or not object_types:
            return []
        pool = self._lex_physical if physical_scope else self._lex_semantic
        hits = []
        for entry in pool:
            label = entry["label"]
            if label not in object_types:
                continue
            if not physical_scope and label in PHYSICAL:
                continue
            if label == "Table" and (entry.get("table_type") or "").lower() in (
                "view",
                "materialized view",
            ):
                continue
            name = (entry.get("name") or "").lower()
            name_hit = entry.get("name") is not None and all(t in name for t in tokens)
            desc = entry.get("description")
            desc_hit = (
                include_description
                and desc is not None
                and all(t in desc.lower() for t in tokens)
            )
            if not (name_hit or desc_hit):
                continue
            hits.append(((0 if name_hit else 2, len(name), name, entry["id"]), entry))
        hits.sort(key=lambda h: h[0])
        return [e for _, e in hits[:limit]]


def _unit(mat: np.ndarray) -> np.ndarray:
    m = mat.astype(np.float64)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


@lru_cache(maxsize=4)
def _global(root: str) -> dict[str, Any]:
    return json.loads((Path(root) / "_global.json").read_text())


@lru_cache(maxsize=16)
def load_catalog(db_id: str) -> DbCatalog:
    return DbCatalog(db_id)
