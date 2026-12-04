# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted for ao_lite from auto_ontology/retrieval/text_to_sql/react/config.py and
# react/mode.py (Auto Ontology, Apache-2.0). Only the knobs the SQL-mode ReAct
# episode reads are kept, with the same environment variables and defaults.

"""Knobs for the ReAct text-to-SQL agent (same env vars and defaults as Auto Ontology)."""

from __future__ import annotations

import os
from enum import StrEnum

_TRUTHY = {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except (TypeError, ValueError):
        return default


def max_tool_calls() -> int:
    return _int_env("TEXT_TO_SQL_REACT_MAX_TOOL_CALLS", 24)


def max_sql_runs() -> int:
    return _int_env("TEXT_TO_SQL_REACT_MAX_SQL_RUNS", 10)


def max_observation_chars() -> int:
    return _int_env("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", 8000)


def max_result_rows() -> int:
    return _int_env("TEXT_TO_SQL_REACT_MAX_RESULT_ROWS", 100)


def max_tables_per_retrieve() -> int:
    return _int_env("TEXT_TO_SQL_REACT_MAX_TABLES_PER_RETRIEVE", 6)


def siblings_enabled() -> bool:
    value = os.environ.get("TEXT_TO_SQL_REACT_SIBLINGS", "").strip().lower()
    return value in _TRUTHY or not value


def max_sibling_counts() -> int:
    return _int_env("TEXT_TO_SQL_REACT_MAX_SIBLING_COUNTS", 4)


def submit_tool_enabled() -> bool:
    # ao_lite only implements the default (submit tool on).
    return True


def grep_enabled() -> bool:
    # ao_lite only implements the default (grep off).
    return False


def max_columns_per_table() -> int:
    return _int_env("TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE", 25)


def sql_query_timeout_s() -> float:
    """Agent SQL statement cap (Auto Ontology's SQL Query Timeout, 30s by default)."""
    return float(os.environ.get("AO_LITE_SQL_TIMEOUT_S", "30") or 30)


class ToolName(StrEnum):
    RETRIEVE = "retrieve"
    RUN_SQL = "run_sql"
    SUBMIT = "submit"
    PREDICT = "predict"
    GREP = "grep"


ANSWERING_TOOLS = frozenset({ToolName.SUBMIT, ToolName.PREDICT})


class EpisodeMode(StrEnum):
    SQL = "sql"
    PREDICT = "predict"
    AUTO = "auto"


#: What the model may narrow a search to (react/catalog.py KIND_LABELS).
KIND_LABELS: dict[str, list[str]] = {
    "term": ["Term"],
    "attribute": ["ColumnAttribute"],
    "definition": ["SqlAttribute"],
    "analysis": ["CustomAnalysis"],
}
