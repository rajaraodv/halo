"""Dump everything ``retrieve`` / ``run_sql`` need from a live Auto Ontology catalog.

Dev-time only: judges never run this, they use the committed ``catalog/`` dir.

Run it with a Python that has Auto Ontology installed (the auto-ontology-eval
venv does, at the same commit as vendor/auto-ontology) and the catalog's
Postgres running::

    vendor/auto-ontology-eval/.venv/bin/python -m ao_lite.export_catalog \
        --env-file vendor/auto-ontology-eval/.env.nvidia

Connection settings are read from the env file programmatically; nothing
secret is printed or written.

Precomputed views are produced by calling Auto Ontology's own DAL functions
(``fetch_tables_by_ids``, ``fetch_attr_column_contexts``,
``fetch_term_table_pairs``, ``fetch_semantic_coverage``, ``find_join_path``,
``find_column_id_by_table_and_name``, ``fetch_table_column_names``,
``expand_info``), so the port only has to reproduce the code in
``react/catalog.py`` and ``react/siblings.py``, not the SQL behind them.

Output per BIRD dev db_id: ``catalog/<db_id>.json`` + ``catalog/<db_id>.npz``
(float16 vectors, which is exactly what the store holds: halfvec). Plus
``catalog/_global.json``: the lexical index for Terms / attributes /
definitions, which production searches across every database (not scoped to
the target), restricted here to the 11 dev databases -- the state of the
catalog when the reference run was recorded (the BIRD-train databases were
ingested a day later).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np

DEV_DBS = [
    "california_schools",
    "card_games",
    "codebase_community",
    "debit_card_specializing",
    "european_football_2",
    "financial",
    "formula_1",
    "student_club",
    "superhero",
    "thrombosis_prediction",
    "toxicology",
]

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_ENV = REPO / "vendor/auto-ontology-eval/.env.nvidia"
DEFAULT_SQLITE_ROOT = REPO / "vendor/auto-ontology-eval/datasets/bird/dev"


def load_env_file(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _vec_rows(cur, table: str, db: str) -> tuple[list[dict], np.ndarray]:
    cur.execute(
        f"SELECT content, embedding::text, label, database_name, langchain_metadata "
        f"FROM vdb.{table} WHERE database_name = %s ORDER BY langchain_id",
        (db,),
    )
    rows, vecs = [], []
    for content, emb, label, database_name, meta in cur.fetchall():
        meta = dict(meta or {})
        if isinstance(meta, str):
            meta = json.loads(meta)
        # langchain-postgres hands back the JSON metadata plus the metadata
        # columns; the columns win.
        meta["label"] = label
        meta["database_name"] = database_name
        row = {"text": (content or "").strip(), "id": meta.get("id"), "label": label}
        for field in ("name", "schema_name", "database_name", "data_type", "source"):
            if meta.get(field) is not None:
                row[field] = meta[field]
        rows.append(row)
        vecs.append(np.array(json.loads(emb), dtype=np.float32))
    mat = np.stack(vecs).astype(np.float16) if vecs else np.zeros((0, 2048), np.float16)
    return rows, mat


def _expand_view(info: dict) -> dict:
    """The fields of an ``expand_info`` entry that retrieve reads."""
    out = {}
    for key in ("name", "description", "sql", "term_name", "text"):
        if key in info:
            out[key] = info[key]
    out["relevant_table_ids"] = [
        str(t["id"])
        for t in info.get("relevant_tables") or []
        if isinstance(t, dict) and t.get("id") is not None
    ]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env-file", type=Path, default=DEFAULT_ENV)
    ap.add_argument("--sqlite-root", type=Path, default=DEFAULT_SQLITE_ROOT)
    ap.add_argument("--out", type=Path, default=HERE / "catalog")
    ap.add_argument("--dbs", nargs="*", default=DEV_DBS)
    args = ap.parse_args()

    env = load_env_file(args.env_file)
    for k in ("POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DATABASE"):
        if k in env:
            os.environ[k] = env[k]

    import psycopg
    from auto_ontology.dal.attributes import fetch_attr_column_contexts, find_join_path
    from auto_ontology.dal.candidates import expand_info
    from auto_ontology.dal.datasources import (
        fetch_schema_ids_for_database,
        fetch_table_column_names,
        fetch_tables_by_ids,
        find_column_id_by_table_and_name,
    )
    from auto_ontology.dal.terms import fetch_semantic_coverage, fetch_term_table_pairs
    from auto_ontology.semantic.constants import REL_REPRESENTS

    conn = psycopg.connect(
        host=os.environ["POSTGRES_HOST"],
        port=os.environ["POSTGRES_PORT"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        dbname=os.environ["POSTGRES_DATABASE"],
    )
    cur = conn.cursor()
    args.out.mkdir(parents=True, exist_ok=True)
    dbs = list(args.dbs)

    # ---- global lexical index (semantic kinds are not scoped to a database) ----
    dev_tuple = tuple(DEV_DBS)
    table_db_cte = """
        WITH tdb AS (
            SELECT t.id AS table_id, d.name AS db
            FROM catalog_table t
            JOIN catalog_schema s ON s.id = t.schema_id
            JOIN catalog_database d ON d.id = s.database_id
        )
    """
    # Visible Terms (source=semantic, represented by some table) of the dev dbs.
    cur.execute(
        table_db_cte
        + """
        SELECT te.id::text, te.name, te.description
        FROM term te
        WHERE te.source = 'semantic'
          AND EXISTS (SELECT 1 FROM table__term tt WHERE tt.term_id = te.id)
          AND EXISTS (SELECT 1 FROM table__term tt JOIN tdb ON tdb.table_id = tt.table_id
                      WHERE tt.term_id = te.id AND tdb.db = ANY(%s))
        ORDER BY te.id
        """,
        (list(dev_tuple),),
    )
    visible_terms = {r[0]: r for r in cur.fetchall()}
    lexical = []
    for tid, name, desc in visible_terms.values():
        lexical.append({"id": tid, "label": "Term", "name": name, "description": desc})
    # Attributes reach the UI only through a visible Term.
    for label, table, link in (
        ("ColumnAttribute", "column_attribute", "column_attribute__term"),
        ("SqlAttribute", "sql_attribute", "sql_attribute__term"),
    ):
        cur.execute(
            f"""
            SELECT a.id::text, a.name, a.description, array_agg(l.term_id::text)
            FROM {table} a JOIN {link} l ON l.attribute_id = a.id
            GROUP BY a.id, a.name, a.description ORDER BY a.id
            """
        )
        for aid, name, desc, term_ids in cur.fetchall():
            if any(t in visible_terms for t in term_ids):
                lexical.append({"id": aid, "label": label, "name": name, "description": desc})
    cur.execute("SELECT id::text, name, description FROM custom_analysis ORDER BY id")
    for aid, name, desc in cur.fetchall():
        lexical.append({"id": aid, "label": "CustomAnalysis", "name": name, "description": desc})

    lex_attr_ids = [e["id"] for e in lexical if e["label"] == "ColumnAttribute"]
    attr_ctx_global = {
        k: {"table_id": v["table_id"] and str(v["table_id"]), "col_name": v["col_name"]}
        for k, v in fetch_attr_column_contexts(lex_attr_ids, database_name=None).items()
    }
    def_ids = [{"id": e["id"], "label": e["label"]} for e in lexical if e["label"] in ("SqlAttribute", "CustomAnalysis")]
    expand_global = {str(k): _expand_view(v) for k, v in expand_info(def_ids).items()}
    global_out = {
        "dev_dbs": DEV_DBS,
        "lexical_semantic": lexical,
        "attr_ctx": attr_ctx_global,
        "expand": expand_global,
    }
    (args.out / "_global.json").write_text(json.dumps(global_out, default=str, ensure_ascii=False))
    print(f"_global: {len(lexical)} lexical semantic entries", file=sys.stderr)

    # ---- per database ----
    for db in dbs:
        schema_ids = [str(x) for x in fetch_schema_ids_for_database(db)]
        catalog_tables = fetch_table_column_names(db)
        table_ids = [t["id"] for t in catalog_tables]
        tables = {str(t["id"]): t for t in fetch_tables_by_ids(table_ids)}

        sem_rows, sem_vecs = _vec_rows(cur, "semantic_layer", db)
        data_rows, data_vecs = _vec_rows(cur, "data_objects_layer", db)

        # Physical rows for the db-scoped name search.
        cur.execute(
            """
            SELECT t.id::text, t.name, t.description, t.table_type
            FROM catalog_table t WHERE t.schema_id::text = ANY(%s) ORDER BY t.id
            """,
            (schema_ids,),
        )
        lex_tables = [
            {"id": i, "label": "Table", "name": n, "description": d, "table_type": tt}
            for i, n, d, tt in cur.fetchall()
        ]
        cur.execute(
            """
            SELECT c.id::text, c.name, c.description, c.table_id::text
            FROM catalog_column c JOIN catalog_table t ON t.id = c.table_id
            WHERE t.schema_id::text = ANY(%s) ORDER BY c.id
            """,
            (schema_ids,),
        )
        lex_columns = [
            {"id": i, "label": "Column", "name": n, "description": d}
            for i, n, d, _t in cur.fetchall()
        ]

        # expand_info for every object a hit can name.
        to_expand = [{"id": r["id"], "label": r["label"]} for r in sem_rows + data_rows]
        to_expand += [{"id": r["id"], "label": r["label"]} for r in lex_tables + lex_columns]
        expand = {str(k): _expand_view(v) for k, v in expand_info(to_expand).items()}

        attr_ids = sorted({r["id"] for r in sem_rows if r["label"] == "ColumnAttribute"})
        attr_ctx = {
            k: {"table_id": v["table_id"] and str(v["table_id"]), "col_name": v["col_name"]}
            for k, v in fetch_attr_column_contexts(attr_ids, database_name=db).items()
        }

        # REPRESENTS pairs in the order the store returns them.
        term_tables: dict[str, list[str]] = {}
        for pair in fetch_term_table_pairs(database_name=db):
            if pair.get("path") != REL_REPRESENTS:
                continue
            term_tables.setdefault(str(pair["term_id"]), []).append(str(pair["table_id"]))

        all_col_ids = [r["id"] for r in data_rows if r["label"] == "Column"]
        all_tab_ids = [r["id"] for r in data_rows if r["label"] == "Table"]
        covered_columns, covered_tables = fetch_semantic_coverage(all_col_ids, all_tab_ids)

        # Join routes between every ordered pair of tables, from the anchor
        # column retrieve would pick (the table's first column).
        anchors = {}
        for tid, t in tables.items():
            cols = t.get("columns") or []
            anchors[tid] = (
                find_column_id_by_table_and_name(str(t.get("name")), str(cols[0].get("name")), t.get("database_name") or db)
                if cols
                else None
            )
        joins = {}
        for a in tables:
            for b in tables:
                if a == b or not anchors[a] or not anchors[b]:
                    continue
                hops = find_join_path(anchors[a], anchors[b])
                if hops:
                    joins[f"{a}|{b}"] = hops

        # Row counts for SIMILAR lines.
        row_counts = {}
        sqlite_path = args.sqlite_root / db / f"{db}.sqlite"
        with sqlite3.connect(str(sqlite_path)) as sconn:
            for t in catalog_tables:
                try:
                    row_counts[t["id"]] = int(
                        sconn.execute(f'SELECT COUNT(*) FROM "{t["schema_name"]}"."{t["name"]}"').fetchone()[0]
                    )
                except Exception:
                    row_counts[t["id"]] = None

        # Names the run_sql check resolves against (SchemaCatalog), lowercased.
        cur.execute(
            """
            SELECT s.name, t.name, c.name FROM catalog_column c
            JOIN catalog_table t ON t.id = c.table_id
            JOIN catalog_schema s ON s.id = t.schema_id
            WHERE t.schema_id::text = ANY(%s) ORDER BY s.name, t.name, c.ordinal_position
            """,
            (schema_ids,),
        )
        check_schema: dict[str, dict[str, list[str]]] = {}
        for sname, tname, cname in cur.fetchall():
            cols = check_schema.setdefault(sname.lower(), {}).setdefault(tname.lower(), [])
            lc = cname.strip('"').lower()
            if lc not in cols:
                cols.append(lc)

        out = {
            "db_id": db,
            "schema_ids": schema_ids,
            "tables": tables,
            "catalog_tables": catalog_tables,
            "semantic_rows": sem_rows,
            "data_rows": data_rows,
            "lexical_tables": lex_tables,
            "lexical_columns": lex_columns,
            "expand": expand,
            "attr_ctx": attr_ctx,
            "term_tables": term_tables,
            "covered_columns": sorted(covered_columns),
            "covered_tables": sorted(covered_tables),
            "anchors": anchors,
            "joins": joins,
            "row_counts": row_counts,
            "check_schema": check_schema,
        }
        (args.out / f"{db}.json").write_text(json.dumps(out, default=str, ensure_ascii=False))
        np.savez_compressed(args.out / f"{db}.npz", semantic=sem_vecs, data=data_vecs)
        print(
            f"{db}: {len(tables)} tables, {len(sem_rows)} semantic + {len(data_rows)} data vectors, "
            f"{len(joins)} join routes",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
