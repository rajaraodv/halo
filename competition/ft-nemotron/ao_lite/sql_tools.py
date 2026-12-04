# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Ported for ao_lite from auto_ontology/retrieval/text_to_sql/react/run_sql.py,
# react/loop.py (submit), agents/sql_execution.py, chat_sql.py and
# connectors/sqlite.py (Auto Ontology @ b0f7fbb, Apache-2.0). The checks and
# every rendered string are kept as in the original; the catalog the checks
# resolve names against comes from the exported catalog.

"""``run_sql`` and ``submit`` against a BIRD SQLite file."""

from __future__ import annotations

import difflib
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any

import pandas as pd
import sqlglot
from sqlglot import exp

from ao_lite import config
from ao_lite.retrieve import Episode

_MAX_PROBLEMS = 10
_MAX_CELL_CHARS = 120
_PROGRESS_INTERVAL = 10_000

_WRITING_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Command,
    exp.Into,
    exp.Lock,
)

_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "currval",
        "lastval",
        "nextval",
        "setval",
        "set_config",
        "query_to_xml",
        "query_to_xmlschema",
        "query_to_xml_and_xmlschema",
        "cursor_to_xml",
        "cursor_to_xmlschema",
    }
)
_FORBIDDEN_FUNCTION_PREFIXES = ("pg_", "dblink", "lo_")
_ALLOWED_PG_FUNCTIONS = frozenset({"pg_typeof", "pg_column_size", "pg_size_pretty"})

DIALECT = "sqlite"


# ---- catalog names ----------------------------------------------------------


class SchemaCatalog:
    """``SchemaCatalog`` over the exported ``{schema: {table_lower: [col_lower]}}`` map."""

    def __init__(self, schemas: dict[str, dict[str, list[str]]]):
        self._schemas = schemas

    def _owners(self, table: str, schema: str | None) -> list[str]:
        return [
            key
            for key, tables in self._schemas.items()
            if (not schema or (key or "").lower() == schema.lower())
            and table.lower() in tables
        ]

    def columns(self, table: str, schema: str | None) -> list[str] | None:
        owners = self._owners(table, schema)
        if not owners:
            return None
        return list(
            dict.fromkeys(c for o in owners for c in self._schemas[o].get(table.lower(), []))
        )

    def schemas_with(self, table: str) -> list[str]:
        return [key for key, tables in self._schemas.items() if key and table.lower() in tables]


@dataclass
class CheckResult:
    problems: list[str]
    statement: exp.Expression | None = None


def _derived_names(statement: exp.Expression) -> set[str]:
    names = {cte.alias_or_name.lower() for cte in statement.find_all(exp.CTE)}
    names |= {sq.alias.lower() for sq in statement.find_all(exp.Subquery) if sq.alias}
    return names


def _suggest(name: str, options: list[str]) -> str:
    close = difflib.get_close_matches(name.lower(), [o.lower() for o in options], n=3)
    return f" (did you mean: {', '.join(close)}?)" if close else ""


def catalog_table(name: str, schema: str | None, catalog: SchemaCatalog) -> str:
    # The BigQuery shard wildcard never applies to SQLite.
    return name


def find_unknown_names(statement: exp.Expression, catalog: SchemaCatalog) -> list[str]:
    derived = _derived_names(statement)
    output_aliases = {a.alias.lower() for a in statement.find_all(exp.Alias) if a.alias}

    problems: list[str] = []
    tables: dict[str, list[str] | None] = {}
    for table in statement.find_all(exp.Table):
        name = table.name
        if not name or name.lower() in derived:
            continue
        name = catalog_table(name, table.db or None, catalog)
        columns = catalog.columns(name, table.db or None)
        tables[table.alias_or_name.lower()] = columns
        tables.setdefault(name.lower(), columns)
        if columns is None:
            problems.append(f"Unknown table: {table.sql()}")

    known_columns = {c.lower() for columns in tables.values() if columns for c in columns}
    for column in statement.find_all(exp.Column):
        name = column.name
        if not name or isinstance(column.this, exp.Star):
            continue
        qualifier = (column.table or "").lower()
        if qualifier:
            if qualifier in derived or qualifier not in tables:
                continue
            columns = tables[qualifier]
            if columns is not None and name.lower() not in {c.lower() for c in columns}:
                problems.append(
                    f"Unknown column: {column.table}.{name}{_suggest(name, columns)}"
                )
        elif (
            not derived
            and name.lower() not in output_aliases
            and tables
            and all(cols is not None for cols in tables.values())
            and name.lower() not in known_columns
        ):
            problems.append(f"Unknown column: {name}{_suggest(name, sorted(known_columns))}")
    return list(dict.fromkeys(problems))[:_MAX_PROBLEMS]


def _function_name(func: exp.Func) -> str:
    name = func.name if isinstance(func, exp.Anonymous) else func.sql_name()
    return (name or "").lower()


def _is_forbidden_function(name: str) -> bool:
    if name in _ALLOWED_PG_FUNCTIONS:
        return False
    return name in _FORBIDDEN_FUNCTIONS or name.startswith(_FORBIDDEN_FUNCTION_PREFIXES)


def find_side_effects(statement: exp.Expression) -> list[str]:
    problems = [
        f"Not allowed in a read query: {type(node).__name__.upper()}"
        for node in statement.find_all(*_WRITING_NODES)
    ]
    problems += [
        f"Not allowed in a read query: function {name}()"
        for func in statement.find_all(exp.Func)
        if _is_forbidden_function(name := _function_name(func))
    ]
    return list(dict.fromkeys(problems))[:_MAX_PROBLEMS]


def check_sql(sql: str, dialect: str | None, catalog: SchemaCatalog) -> CheckResult:
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect or None) if s]
    except sqlglot.errors.ParseError as error:
        return CheckResult([f"SQL does not parse: {str(error).splitlines()[0]}"])
    if len(statements) != 1:
        return CheckResult(["Send exactly one SQL statement."])
    statement = statements[0]
    if not isinstance(statement, exp.Query):
        return CheckResult(["Only read queries (SELECT or WITH … SELECT) can run."])
    side_effects = find_side_effects(statement)
    if side_effects:
        return CheckResult(side_effects)
    return CheckResult(find_unknown_names(statement, catalog), statement)


def tables_not_shown(
    statement: exp.Expression, ctx: Episode, catalog: SchemaCatalog
) -> list[str]:
    derived = _derived_names(statement)
    problems = []
    for table in statement.find_all(exp.Table):
        if not table.name or table.name.lower() in derived:
            continue
        name = catalog_table(table.name, table.db or None, catalog)
        owners = catalog.schemas_with(name)
        if ctx.was_shown(table.db or None, name, owners):
            continue
        if not table.db and len(owners) > 1:
            problems.append(
                f"Ambiguous: {table.name} is in {', '.join(sorted(owners))}. Name its schema."
            )
            continue
        problems.append(
            f"Not in view: {'.'.join(p for p in (table.db, table.name) if p)}. "
            "Retrieve it (its exact name works) before using it."
        )
    return list(dict.fromkeys(problems))[:_MAX_PROBLEMS]


def check_query(ctx: Episode, sql: str) -> CheckResult:
    catalog = SchemaCatalog(ctx.catalog.check_schema)
    check = check_sql(sql, DIALECT, catalog)
    if check.problems or check.statement is None:
        return check
    # SQLite is a two-level engine: no bound catalog, so no foreign-catalog check.
    return CheckResult(tables_not_shown(check.statement, ctx, catalog), check.statement)


# ---- execution (connectors/sqlite.py + chat_sql.py) -------------------------

_local = threading.local()


class StatementTimeout(TimeoutError):
    def __init__(self, timeout_s: float) -> None:
        super().__init__(
            f"Query cancelled: it ran longer than the {timeout_s:g}s statement "
            "timeout. Simplify the query or raise the timeout in Agent Settings."
        )


def _conn(path: str) -> sqlite3.Connection:
    """One connection per thread and database file, as the connector keeps."""
    conns = getattr(_local, "conns", None)
    if conns is None:
        conns = _local.conns = {}
    conn = conns.get(path)
    if conn is None:
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        conns[path] = conn
    return conn


def execute_sqlite(path: str, sql: str, timeout_s: float | None) -> pd.DataFrame:
    conn = _conn(path)

    def _execute() -> pd.DataFrame:
        cur = conn.execute(sql, [])
        if cur.description is None:
            return pd.DataFrame()
        rows = cur.fetchall()
        return pd.DataFrame(
            [dict(row) for row in rows], columns=[col[0] for col in cur.description]
        )

    if timeout_s is None:
        return _execute()
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), _PROGRESS_INTERVAL)
    try:
        return _execute()
    except sqlite3.OperationalError as exc:
        if time.monotonic() > deadline and "interrupted" in str(exc):
            raise StatementTimeout(timeout_s) from exc
        raise
    finally:
        conn.set_progress_handler(None, 0)


def _sanitize_sql_for_dialect(sql: str, dialect: str) -> str:
    if (dialect or "").lower() == "sqlite":
        return re.sub(r"\bPUBLIC\.", "", sql, flags=re.IGNORECASE)
    return sql


def _deduplicate_result_columns(df: Any) -> Any:
    columns = list(df.columns)
    reserved = set(columns)
    used: set[Any] = set()
    occurrences: dict[Any, int] = {}
    normalized: list[Any] = []
    for column in columns:
        occurrences[column] = occurrences.get(column, 0) + 1
        if column not in used:
            normalized.append(column)
            used.add(column)
            continue
        suffix = occurrences[column]
        candidate = f"{column}__{suffix}"
        while candidate in reserved or candidate in used:
            suffix += 1
            candidate = f"{column}__{suffix}"
        normalized.append(candidate)
        used.add(candidate)
    if normalized != columns:
        df = df.copy()
        df.columns = normalized
    return df


def _cell(value: Any) -> str:
    text = "NULL" if value is None else str(value)
    return text if len(text) <= _MAX_CELL_CHARS else text[: _MAX_CELL_CHARS - 1] + "…"


def render_rows(frame: Any) -> str:
    total = len(frame)
    if total == 0:
        return (
            "0 rows. If rows were expected, check the filter literals against the "
            "stored values (SELECT DISTINCT <column> ...)."
        )
    shown = frame.head(config.max_result_rows())
    header = " | ".join(str(c) for c in shown.columns)
    lines = [header] + [
        " | ".join(_cell(v) for v in row) for row in shown.itertuples(index=False)
    ]
    summary = f"{total} rows" + (f", first {len(shown)} shown" if total > len(shown) else "")
    return summary + "\n" + "\n".join(lines)


def _clip(text: str) -> str:
    limit = config.max_observation_chars()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def run_sql(ctx: Episode, sql: str = "") -> str:
    sql = (sql or "").strip().rstrip(";")
    if not sql:
        return "Error: sql is empty."
    if ctx.sql_runs >= config.max_sql_runs():
        return "Error: no run_sql calls left in this episode. Submit your best query."
    check = check_query(ctx, sql)
    if check.problems:
        return "Not run. Fix these first:\n- " + "\n- ".join(check.problems)
    ctx.sql_runs += 1
    try:
        frame = execute_sqlite(
            ctx.sqlite_path,
            _sanitize_sql_for_dialect(sql, DIALECT),
            config.sql_query_timeout_s(),
        )
    except Exception as error:  # noqa: BLE001 — the model must see the failure
        return _clip(f"Error from the database: {' '.join(str(error).split())}")
    frame = _deduplicate_result_columns(frame)
    return _clip(render_rows(frame))


@dataclass
class Submission:
    sql: str
    response: str
    assumptions: str


def submit(
    ctx: Episode,
    sql: str = "",
    response: str = "",
    assumptions: str = "",
    resubmit: str = "submit this version",
) -> tuple[str, Submission | None]:
    """react/loop.py ``submit`` for a SQL-only episode."""
    sql = (sql or "").strip().rstrip(";")
    if not sql:
        return "Error: sql is empty.", None
    check = check_query(ctx, sql)
    if check.problems:
        return "Not accepted. Fix these first:\n- " + "\n- ".join(check.problems), None
    # agents/sql_execution.py _run_sql
    try:
        df = execute_sqlite(
            ctx.sqlite_path,
            _sanitize_sql_for_dialect(sql, DIALECT),
            config.sql_query_timeout_s(),
        )
        df = _deduplicate_result_columns(df)
        if len(df):
            df.to_json(orient="records", date_format="iso", default_handler=str)
    except Exception as error:  # noqa: BLE001
        return f"Not accepted. The database returned an error: {error}", None
    return "Accepted.", Submission(sql, (response or "").strip(), assumptions)
