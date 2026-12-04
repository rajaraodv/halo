# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Ported for ao_lite from auto_ontology/retrieval/text_to_sql/react/catalog.py,
# react/siblings.py and react/context.py (Auto Ontology @ b0f7fbb, Apache-2.0).
# The control flow and every rendered string are kept as in the original; the
# Postgres/pgvector reads are replaced by lookups into the exported catalog
# (see catalog_store.py and export_catalog.py).

"""The ``retrieve`` tool, offline: search the exported catalog and render what was found."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sqlglot
from sqlglot import exp

from ao_lite import config
from ao_lite.catalog_store import DbCatalog

LABEL_TERM = "Term"
LABEL_COLUMN_ATTRIBUTE = "ColumnAttribute"
LABEL_SQL_ATTRIBUTE = "SqlAttribute"
LABEL_CUSTOM_ANALYSIS = "CustomAnalysis"
LABEL_TABLE = "Table"
LABEL_COLUMN = "Column"

KIND_LABELS = config.KIND_LABELS

_PHYSICAL_LABELS: dict[str, str] = {
    LABEL_TERM: LABEL_TABLE,
    LABEL_COLUMN_ATTRIBUTE: LABEL_COLUMN,
}

_PER_LABEL_K: dict[str, int] = {
    LABEL_TERM: 8,
    LABEL_COLUMN_ATTRIBUTE: 15,
    LABEL_SQL_ATTRIBUTE: 3,
    LABEL_CUSTOM_ANALYSIS: 3,
}

_PHYSICAL_SEARCH_K: dict[str, int] = {LABEL_TABLE: 10, LABEL_COLUMN: 20}
_PHYSICAL_KEEP: dict[str, int] = {LABEL_TABLE: 3, LABEL_COLUMN: 5}

_NAME_SEARCH_LIMIT = 10
_TERM_TABLE_LIMIT = 3
_JOIN_PAIRS_PER_CALL = 10
_MAX_DESCRIPTION_CHARS = 160
_MAX_DEFINITION_CHARS = 500
_MAX_SAMPLE_VALUES = 5

_IDENTIFIER_RE = re.compile(r"^(?=.*[_\-\d]|.+[A-Z]).+$")

# dal/search.py token separators.
_SEPARATORS = (
    "-", "\\", "/", "#", "%", "*", ",", '"', "$", "&", "?", "!", "@", "^", "<",
    ">", "|", "+", ":", ";", "~", "(", ")", "{", "}", "[", "]",
)


def search_tokens(search_term: str) -> list[str]:
    out = search_term
    for char in _SEPARATORS:
        if char in out:
            out = out.replace(char, " ")
    return out.lower().split()


# --------------------------------------------------------------------------
# Episode state (react/context.py ToolContext, the parts the tools use)
# --------------------------------------------------------------------------


@dataclass
class Episode:
    catalog: DbCatalog
    embed: Callable[[str], np.ndarray]
    database_name: str = ""
    seen_tables: dict[str, dict[str, Any]] = field(default_factory=dict)
    joined_pairs: set[frozenset[str]] = field(default_factory=set)
    anchor_column_ids: dict[str, str | None] = field(default_factory=dict)
    sibling_pairs: set[frozenset[str]] = field(default_factory=set)
    row_counts: dict[str, int | None] = field(default_factory=dict)
    counts_left: int = 0
    shown_tables: set[tuple[str, str]] = field(default_factory=set)
    sql_runs: int = 0
    # Filled by the SQL tools: the sqlite file the episode runs on.
    sqlite_path: str = ""

    def show_table(self, schema: str | None, name: str | None) -> None:
        if name:
            self.shown_tables.add(((schema or "").lower(), name.lower()))

    def was_shown(
        self, schema: str | None, name: str, owners: Collection[str] = ()
    ) -> bool:
        wanted = name.lower()
        owner_set = {o.lower() for o in owners}
        only = next(iter(owner_set)) if len(owner_set) == 1 else ""
        target = (schema or "").lower() or only
        return any(
            shown == wanted and (s or only) == target for s, shown in self.shown_tables
        )


# --------------------------------------------------------------------------
# Searches
# --------------------------------------------------------------------------


def resolve_kinds(kinds: list[str] | None) -> list[str]:
    labels = [
        label for kind in (kinds or []) for label in KIND_LABELS.get(kind.lower(), [])
    ]
    return labels or [label for labels in KIND_LABELS.values() for label in labels]


def _identifier_words(query: str) -> list[str]:
    words = [w for w in (w.strip("\"'`.,;:()[]?") for w in query.split()) if w]
    if len(words) > 1:
        words = [w for w in words if _IDENTIFIER_RE.match(w)]
    return list(dict.fromkeys(words))


def _with_expand(ctx: Episode, hit: dict) -> dict:
    extra = ctx.catalog.expand.get(str(hit["id"]))
    if extra:
        hit.update({k: v for k, v in extra.items() if k != "relevant_table_ids"})
        hit["relevant_tables"] = [{"id": t} for t in extra.get("relevant_table_ids", [])]
    return hit


def _candidates(
    ctx: Episode, store: str, query: str, labels: list[str], per_label_k: dict[str, int]
) -> list[dict]:
    """``_get_candidates_information``: one k-NN per label, enrich, sort by distance."""
    vector = ctx.embed(query)
    results: list[dict] = []
    for label in labels:
        for row in ctx.catalog.vector_search(store, vector, label, per_label_k.get(label, 10)):
            hit = {"text": row["text"], "id": row["id"], "label": row["label"], "score": row["score"]}
            for f in ("name", "schema_name", "database_name", "data_type", "source"):
                if row.get(f) is not None:
                    hit[f] = row[f]
            results.append(_with_expand(ctx, hit))
    results.sort(key=lambda item: float(item["score"]))
    return results


def _meaning_hits(ctx: Episode, query: str, labels: list[str]) -> list[dict]:
    return _candidates(
        ctx, "semantic", query, labels, {label: _PER_LABEL_K.get(label, 5) for label in labels}
    )


def _uncovered_physical_hits(ctx: Episode, query: str, labels: list[str]) -> list[dict]:
    physical = [_PHYSICAL_LABELS[lb] for lb in labels if lb in _PHYSICAL_LABELS]
    if not physical:
        return []
    hits = _candidates(
        ctx, "data", query, physical, {label: _PHYSICAL_SEARCH_K[label] for label in physical}
    )
    covered = ctx.catalog.covered
    kept: list[dict] = []
    counts = dict.fromkeys(physical, 0)
    for hit in hits:
        label = hit.get("label")
        if label not in counts or str(hit.get("id")) in covered[label]:
            continue
        if counts[label] < _PHYSICAL_KEEP[label]:
            counts[label] += 1
            kept.append(hit)
    return kept


def _name_hits(ctx: Episode, query: str, labels: list[str]) -> list[dict]:
    semantic = set(labels)
    physical = semantic | {_PHYSICAL_LABELS[lb] for lb in labels if lb in _PHYSICAL_LABELS}
    searches = [(search_tokens(query), True, semantic)]
    searches += [(search_tokens(word), False, physical) for word in _identifier_words(query)]
    raw: list[dict] = []
    for tokens, include_description, object_types in searches:
        if not tokens:
            continue
        # _name_scopes: the physical kinds under this database's schemas, then the rest.
        phys = object_types & set(_PHYSICAL_LABELS.values())
        rest = object_types - phys
        for types, scoped in ((phys, True), (rest, False)):
            if not types:
                continue
            raw += ctx.catalog.name_search(
                tokens,
                types,
                include_description=include_description,
                physical_scope=scoped,
                limit=_NAME_SEARCH_LIMIT,
            )
    hits = [{"id": h["id"], "label": h["label"], "name": h.get("name")} for h in raw]
    for hit in hits:
        _with_expand(ctx, hit)
    return hits


def _merge_hits(*searches: list[dict]) -> list[dict]:
    merged: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for hit in [h for hits in searches for h in hits]:
        if hit.get("id") is None:
            continue
        key = (str(hit.get("label")), str(hit["id"]))
        if key in seen:
            continue
        seen.add(key)
        merged.append(hit)
    return merged


def _hit_table_ids(hit: dict) -> list[str]:
    return [
        str(table["id"])
        for table in hit.get("relevant_tables") or []
        if isinstance(table, dict) and table.get("id") is not None
    ]


def _resolve_tables(ctx: Episode, hits: list[dict]) -> tuple[list[str], dict[str, set[str]]]:
    attr_contexts = ctx.catalog.attr_ctx
    term_tables: dict[str, list[str]] = {}
    for hit in hits:
        if hit.get("label") == LABEL_TERM:
            tid = str(hit["id"])
            tables: list[str] = []
            for table_id in ctx.catalog.term_tables.get(tid, []):
                if len(tables) < _TERM_TABLE_LIMIT and table_id not in tables:
                    tables.append(table_id)
            if tables:
                term_tables[tid] = tables

    table_ids: list[str] = []
    matched: dict[str, set[str]] = {}
    for hit in hits:
        label = hit.get("label")
        hit_id = str(hit["id"])
        if label == LABEL_TABLE:
            ids = [hit_id]
        elif label == LABEL_COLUMN_ATTRIBUTE:
            context = attr_contexts.get(hit_id) or {}
            ids = [str(context["table_id"])] if context.get("table_id") else []
            if ids and context.get("col_name"):
                matched.setdefault(ids[0], set()).add(context["col_name"])
        elif label == LABEL_TERM:
            ids = term_tables.get(hit_id, [])
        else:
            ids = _hit_table_ids(hit)
            if label == LABEL_COLUMN and ids and hit.get("name"):
                matched.setdefault(ids[0], set()).add(str(hit["name"]))
        table_ids += [tid for tid in ids if tid not in table_ids]
    return table_ids, matched


# --------------------------------------------------------------------------
# Rendering (verbatim from react/catalog.py)
# --------------------------------------------------------------------------


def _qualified(table: dict) -> str:
    return ".".join(p for p in (table.get("schema_name"), table.get("name")) if p)


def _clip(text: Any, limit: int) -> str:
    collapsed = " ".join(str(text or "").split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "…"


def _sample_values(values: Any) -> str:
    if not values:
        return ""
    if isinstance(values, str):
        values = [values]
    shown = [repr(v) for v in list(values)[:_MAX_SAMPLE_VALUES]]
    return ", ".join(shown)


_MATCH_MARK = " ← matches the query"


def _column_line(column: dict, matched: set[str] | frozenset[str] = frozenset()) -> str:
    parts = [f"  {column.get('name')} {column.get('data_type') or ''}".rstrip()]
    if str(column.get("name") or "").lower() in matched:
        parts.append(_MATCH_MARK)
    details = []
    if column.get("description"):
        details.append(_clip(column["description"], _MAX_DESCRIPTION_CHARS))
    if samples := _sample_values(column.get("sample_values")):
        details.append(f"values: {samples}")
    if column.get("format"):
        details.append(f"format: {column['format']}")
    if column.get("semantic_fk"):
        details.append(f"references {column['semantic_fk']}")
    if details:
        parts.append(" — " + "; ".join(details))
    return "".join(parts)


def _shown_columns(table: dict, matched: set[str]) -> tuple[list[dict], int]:
    columns = list(table.get("columns") or [])
    cap = config.max_columns_per_table()
    if len(columns) <= cap:
        return columns, 0
    keys = {str(k) for k in table.get("pk") or []}
    lowered = {m.lower() for m in matched}

    def priority(column: dict) -> int:
        name = str(column.get("name") or "")
        if name.lower() in lowered:
            return 0
        if name in keys:
            return 1
        return 2 if column.get("semantic_fk") else 3

    chosen = sorted((c for c in columns if priority(c) < 3), key=lambda c: priority(c))[:cap]
    return chosen, len(columns) - len(chosen)


def _table_block(table: dict, matched: set[str], seen_before: bool) -> str:
    header = f"TABLE {_qualified(table)}"
    if table.get("description"):
        header += f" — {_clip(table['description'], _MAX_DESCRIPTION_CHARS)}"
    if seen_before:
        lowered = {m.lower() for m in matched}
        columns = [
            c for c in table.get("columns") or [] if str(c.get("name")).lower() in lowered
        ]
        lines = [header + " (shown earlier; matched columns only)"]
        return "\n".join(lines + [_column_line(c) for c in columns])
    columns, hidden = _shown_columns(table, matched)
    lowered = {m.lower() for m in matched}
    lines = [header] + [_column_line(c, lowered) for c in columns]
    if hidden:
        lines.append(
            f"  … {hidden} more columns not shown; retrieve with a narrower query "
            "to see them"
        )
    return "\n".join(lines)


def _short_table_block(table: dict, matched: set[str]) -> str:
    header = f"TABLE {_qualified(table)}"
    if table.get("description"):
        header += f" — {_clip(table['description'], _MAX_DESCRIPTION_CHARS)}"
    keys = {str(k) for k in table.get("pk") or []}
    lowered = {m.lower() for m in matched}
    columns = list(table.get("columns") or [])
    kept = [
        c
        for c in columns
        if str(c.get("name") or "").lower() in lowered
        or str(c.get("name")) in keys
        or c.get("semantic_fk")
    ]
    lines = [header + " (shortened to fit)"]
    for column in kept:
        line = f"  {column.get('name')} {column.get('data_type') or ''}".rstrip()
        if str(column.get("name") or "").lower() in lowered:
            line += _MATCH_MARK
        if column.get("semantic_fk"):
            line += f" — references {column['semantic_fk']}"
        lines.append(line)
    if hidden := len(columns) - len(kept):
        lines.append(
            f"  … {hidden} more columns not shown; retrieve {_qualified(table)} "
            "to see all of them"
        )
    return "\n".join(lines)


def _definition_block(hit: dict) -> str | None:
    label = hit.get("label")
    name = hit.get("name") or hit.get("text") or ""
    description = _clip(hit.get("description"), _MAX_DESCRIPTION_CHARS)
    if label == LABEL_SQL_ATTRIBUTE:
        line = f"ATTRIBUTE {name}"
        if hit.get("term_name"):
            line += f" (of {hit['term_name']})"
        if description:
            line += f" — {description}"
        if hit.get("sql"):
            line += f"\n  SQL: {_clip(hit['sql'], _MAX_DEFINITION_CHARS)}"
        return line
    if label == LABEL_CUSTOM_ANALYSIS:
        line = f"ANALYSIS {name}" + (f" — {description}" if description else "")
        if hit.get("sql"):
            line += f"\n  SQL: {_clip(hit['sql'], _MAX_DEFINITION_CHARS)}"
        return line
    return None


def _anchor_column_id(ctx: Episode, table: dict) -> str | None:
    table_id = str(table["id"])
    if table_id not in ctx.anchor_column_ids:
        ctx.anchor_column_ids[table_id] = (
            ctx.catalog.anchors.get(table_id) if table.get("columns") else None
        )
    return ctx.anchor_column_ids[table_id]


def _hop_text(hop: dict) -> str:
    left = ".".join(p for p in (hop.get("source_schema"), hop.get("source_table")) if p)
    right = ".".join(p for p in (hop.get("target_schema"), hop.get("target_table")) if p)
    return f"{left}.{hop.get('source_column')} = {right}.{hop.get('target_column')}"


def _hop_tables(hops: list[dict]) -> set[tuple[str | None, str | None]]:
    return {
        (hop.get(f"{side}_schema"), hop.get(f"{side}_table"))
        for hop in hops
        for side in ("source", "target")
    }


def _sql_tables(sql: str | None) -> set[tuple[str | None, str | None]]:
    if not sql:
        return set()
    try:
        statements = sqlglot.parse(sql)
    except sqlglot.errors.SqlglotError:
        return set()
    return {
        (table.db or None, table.name)
        for statement in statements
        if statement is not None
        for table in statement.find_all(exp.Table)
    }


def _tables_in_view(sql: str | None) -> set[tuple[str | None, str | None]]:
    shown = _clip(sql, _MAX_DEFINITION_CHARS).lower()
    return {
        (schema, name)
        for schema, name in _sql_tables(sql)
        if name and re.search(rf"(?<![\w$]){re.escape(name.lower())}(?![\w$])", shown)
    }


def _find_join_path(ctx: Episode, table: dict, other: dict, anchor: str, dest: str) -> list[dict]:
    """``find_join_path(anchor, dest)``, precomputed per ordered table pair."""
    if anchor == dest:
        return []
    return ctx.catalog.joins.get(f"{table['id']}|{other['id']}", [])


def _join_lines(
    ctx: Episode, new_tables: list[dict]
) -> list[tuple[str, set[tuple[str | None, str | None]]]]:
    lines: list[tuple[str, set[tuple[str | None, str | None]]]] = []
    lookups = 0
    others = list(ctx.seen_tables.values()) + new_tables
    for table in new_tables:
        for other in others:
            pair = frozenset((str(table["id"]), str(other["id"])))
            if len(pair) < 2 or pair in ctx.joined_pairs:
                continue
            if lookups >= _JOIN_PAIRS_PER_CALL:
                return lines
            lookups += 1
            ctx.joined_pairs.add(pair)
            anchor = _anchor_column_id(ctx, table)
            dest = _anchor_column_id(ctx, other)
            if not anchor or not dest:
                continue
            hops = _find_join_path(ctx, table, other, anchor, dest)
            if hops:
                line = f"JOIN {_qualified(table)} ↔ {_qualified(other)}: " + " → ".join(
                    _hop_text(h) for h in hops
                )
                lines.append((line, _hop_tables(hops)))
    return lines


# ---- siblings (react/siblings.py) -----------------------------------------

_MIN_SHARED = 3
_MIN_JACCARD = 0.5
_MIN_CONTAINMENT = 0.8
_MAX_WIDTH_RATIO = 2.0
_SIBLINGS_PER_TABLE = 3
_MAX_LISTED_COLUMNS = 6


@dataclass(frozen=True)
class Sibling:
    table: dict[str, Any]
    shared: int
    only_here: list[str]
    only_there: list[str]
    jaccard: float


def _column_names(table: dict) -> dict[str, str]:
    names = [
        str(c.get("name") if isinstance(c, dict) else c) for c in table.get("columns") or []
    ]
    return {n.lower(): n for n in names}


def find_siblings(table: dict[str, Any], catalog: list[dict[str, Any]]) -> list[Sibling]:
    mine = _column_names(table)
    found: list[Sibling] = []
    for other in catalog:
        if str(other.get("id")) == str(table.get("id")):
            continue
        if other.get("database_name") != table.get("database_name"):
            continue
        theirs = _column_names(other)
        shared = mine.keys() & theirs.keys()
        if len(shared) < _MIN_SHARED:
            continue
        jaccard = len(shared) / len(mine.keys() | theirs.keys())
        narrow, wide = sorted((len(mine), len(theirs)))
        contained = (
            len(shared) / narrow >= _MIN_CONTAINMENT and wide <= _MAX_WIDTH_RATIO * narrow
        )
        if jaccard < _MIN_JACCARD and not contained:
            continue
        found.append(
            Sibling(
                table=other,
                shared=len(shared),
                only_here=[mine[k] for k in mine if k not in shared],
                only_there=[theirs[k] for k in theirs if k not in shared],
                jaccard=jaccard,
            )
        )
    found.sort(key=lambda s: (-s.jaccard, _qualified(s.table)))
    return found[:_SIBLINGS_PER_TABLE]


def _row_count(ctx: Episode, table: dict) -> int | None:
    key = str(table.get("id"))
    if key in ctx.row_counts:
        return ctx.row_counts[key]
    if ctx.counts_left <= 0:
        return None
    ctx.counts_left -= 1
    # Counted with COUNT(*) at export time; production counts it live under a
    # 5 s cap, which every BIRD dev table finishes well inside.
    ctx.row_counts[key] = ctx.catalog.row_counts.get(key)
    return ctx.row_counts[key]


def _with_rows(ctx: Episode, table: dict) -> str:
    count = _row_count(ctx, table)
    return _qualified(table) + (f" ({count} rows)" if count is not None else "")


def _only(table: dict, columns: list[str]) -> str:
    if not columns:
        return f"{_qualified(table)} has no columns of its own"
    listed = ", ".join(columns[:_MAX_LISTED_COLUMNS])
    if len(columns) > _MAX_LISTED_COLUMNS:
        listed += f" and {len(columns) - _MAX_LISTED_COLUMNS} more"
    return f"only {_qualified(table)} has {listed}"


def sibling_lines(ctx: Episode, new_tables: list[dict]) -> list[tuple[str, list[dict]]]:
    lines: list[tuple[str, list[dict]]] = []
    ctx.counts_left = config.max_sibling_counts()
    catalog = ctx.catalog.catalog_tables if new_tables else []
    for table in new_tables:
        for sibling in find_siblings(table, catalog):
            pair = frozenset((str(table["id"]), str(sibling.table["id"])))
            if pair in ctx.sibling_pairs:
                continue
            ctx.sibling_pairs.add(pair)
            line = (
                f"SIMILAR {_with_rows(ctx, table)} ~ {_with_rows(ctx, sibling.table)}: "
                f"{sibling.shared} shared columns; "
                f"{_only(table, sibling.only_here)}; "
                f"{_only(sibling.table, sibling.only_there)}"
            )
            lines.append((line, [table, sibling.table]))
    return lines


# ---- size cap ---------------------------------------------------------------


def _cap(
    blocks: list[str],
    shorter: dict[str, str] | None = None,
    names: dict[str, str] | None = None,
    also_found: list[str] | None = None,
    quiet: set[str] | None = None,
) -> str:
    limit = config.max_observation_chars()
    shorter = shorter or {}
    names = names or {}
    quiet = quiet or set()
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    used = 0
    missed = list(also_found or [])
    unnamed = 0

    def miss(block: str) -> None:
        nonlocal unnamed
        if block in quiet:
            return
        if names.get(block):
            missed.append(names[block])
        else:
            unnamed += 1

    for block in blocks:
        if block in seen:
            continue
        seen.add(block)
        shown = block
        if used + len(block) + 2 > limit:
            shown = shorter.get(block, "")
            if not shown or used + len(shown) + 2 > limit:
                miss(block)
                continue
        out.append((shown, block))
        used += len(shown) + 2
    while out and used + len(_missed_line(missed, unnamed)) > limit:
        shown, block = out.pop()
        used -= len(shown) + 2
        miss(block)
    note = _truncate_note(_missed_line(missed, unnamed), limit)
    return "\n\n".join([shown for shown, _ in out] + ([note] if note else []))


def _truncate_note(note: str, limit: int) -> str:
    if len(note) <= limit:
        return note
    kept = note[: max(limit - 1, 0)]
    if ", " in kept:
        kept = kept[: kept.rindex(", ")]
    return kept.rstrip() + "…"


def _missed_line(missed: list[str], unnamed: int) -> str:
    if missed:
        line = (
            "ALSO FOUND, not shown for space — retrieve one by name to see it: "
            + ", ".join(dict.fromkeys(missed))
        )
        return line + (f"; and {unnamed} join or similar lines" if unnamed else "")
    if unnamed:
        return f"… {unnamed} join or similar lines not shown; narrow the query to see them"
    return ""


# ---- the tool ---------------------------------------------------------------


def retrieve(ctx: Episode, query: str, kinds: list[str] | None = None) -> str:
    """Search the ontology for *query* and render what was found."""
    query = (query or "").strip()
    if not query:
        return "Error: query is empty. Say what you are looking for."
    labels = resolve_kinds(kinds)
    hits = _merge_hits(
        _meaning_hits(ctx, query, labels),
        _uncovered_physical_hits(ctx, query, labels),
        _name_hits(ctx, query, labels),
    )

    table_ids, matched = _resolve_tables(ctx, hits)
    new_ids = [tid for tid in table_ids if tid not in ctx.seen_tables]
    fetched = ctx.catalog.tables
    found = [fetched[tid] for tid in new_ids if tid in fetched]
    new_tables = found[: config.max_tables_per_retrieve()]
    past_limit = [
        _qualified(t)
        for t in found[config.max_tables_per_retrieve() :]
        if not ctx.was_shown(t.get("schema_name"), str(t.get("name")))
    ]
    revisited = [
        ctx.seen_tables[tid] for tid in table_ids if tid in ctx.seen_tables and matched.get(tid)
    ]

    def own(table: dict) -> set[tuple[str | None, str | None]]:
        return {(table.get("schema_name"), table.get("name"))}

    new_blocks = {
        str(t["id"]): _table_block(t, matched.get(str(t["id"]), set()), False)
        for t in new_tables
    }
    named: list[tuple[str, set[tuple[str | None, str | None]]]] = [
        (new_blocks[str(t["id"])], own(t)) for t in new_tables
    ]
    named += _join_lines(ctx, new_tables)
    if config.siblings_enabled():
        named += [
            (line, set().union(*(own(t) for t in tables)))
            for line, tables in sibling_lines(ctx, new_tables)
        ]
    definitions = [
        (block, _tables_in_view(hit.get("sql")))
        for hit in hits
        if (block := _definition_block(hit)) is not None
    ]
    named += definitions
    earlier = [(_table_block(t, matched[str(t["id"])], True), t) for t in revisited]
    named += [(block, own(t)) for block, t in earlier]
    block_names = {
        **{new_blocks[str(t["id"])]: _qualified(t) for t in new_tables},
        **{block: block.split("\n")[0].split(" — ")[0] for block, _ in definitions},
    }
    if not named:
        return (
            f"No matches for {query!r}. Try other words, an exact column or table "
            "name, or a broader query."
        )
    short_blocks = {
        new_blocks[str(t["id"])]: _short_table_block(t, matched.get(str(t["id"]), set()))
        for t in new_tables
    }
    result = _cap(
        [block for block, _ in named],
        short_blocks,
        block_names,
        past_limit,
        quiet={block for block, _ in earlier},
    )
    ctx.seen_tables.update(
        {str(t["id"]): t for t in new_tables if new_blocks[str(t["id"])] in result}
    )
    for block, tables in named:
        if block in result or short_blocks.get(block, "\0") in result:
            for schema, name in tables:
                ctx.show_table(schema, name)
    return result
