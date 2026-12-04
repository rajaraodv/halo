# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Ported for ao_lite from auto_ontology/retrieval/text_to_sql/react/loop.py
# (Auto Ontology @ b0f7fbb, Apache-2.0): one SQL-mode ReAct episode, as the
# auto_ontology_sql resources server ran it on BIRD (submit tool on, grep off,
# information/conversation answers off, shorten_answer on, no exemplars or
# value anchors). The LangChain chat model is replaced by a plain OpenAI client.

"""One ReAct episode: the model calls retrieve / run_sql / submit until it submits."""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ao_lite import config, prompts
from ao_lite.catalog_store import load_catalog
from ao_lite.config import EpisodeMode, ToolName
from ao_lite.retrieve import Episode, retrieve
from ao_lite.sql_tools import Submission, run_sql, submit

logger = logging.getLogger(__name__)

_MAX_CONSECUTIVE_NUDGES = 2
MODE = EpisodeMode.SQL
DIALECT = "sqlite"


def system_prompt(dialect: str = DIALECT, shorten_answer: bool = True) -> str:
    """``run_episode``'s system prompt for a SQL episode."""
    text = prompts.system_prompt_for(MODE, dialect)
    rules = prompts.format_dialect_rules(dialect).strip()
    if rules:
        text = f"{text}\n\n{rules}"
    if shorten_answer:
        text = f"{text}\n\n{prompts.SHORT_ANSWER_RULES}"
    return text


def user_message(question: str, evidence: str | None) -> str:
    return prompts.user_message(question, evidence or None)


def tools(last_turn: bool = False) -> list[dict]:
    return json.loads(json.dumps(prompts.tools_for(MODE, last_turn=last_turn)))


def _call_key(name: str, args: dict) -> str:
    return f"{name}:{json.dumps(args, sort_keys=True, default=str)}"


def _retrieve(ctx: Episode, query: str, kinds: list[str] | None, purpose: str) -> str:
    if purpose != "sql":
        return f"Error: purpose {purpose!r} is not available here. Use sql instead."
    return retrieve(ctx, query, kinds)


def _dispatch(
    ctx: Episode, name: str, args: dict, offered: list[str]
) -> tuple[str, Submission | None]:
    """loop.py ``_dispatch`` (same lambdas, so a TypeError reads the same)."""
    first_purpose = "sql"
    handlers: dict[str, Callable[..., str]] = {
        ToolName.RETRIEVE: lambda query="", kinds=None, purpose=first_purpose: (
            _retrieve(ctx, query, kinds, purpose)
        ),
        ToolName.RUN_SQL: lambda sql="": run_sql(ctx, sql),
        ToolName.GREP: lambda page=0, pattern="", offset=0: "grep is not offered",
    }
    try:
        if name not in offered:
            return f"Unknown tool {name!r}. Use {', '.join(offered)}.", None
        if name == ToolName.SUBMIT:
            return submit(ctx, **args)
        if name == ToolName.PREDICT:
            return "predict is not offered", None
        return handlers[name](**args), None
    except TypeError as error:
        return f"Wrong arguments for {name}: {error}", None
    except Exception as error:  # noqa: BLE001
        logger.warning("ReAct tool %s raised", name, exc_info=True)
        return f"{name} failed: {error}", None


@dataclass
class ToolSession:
    """The loop's per-episode bookkeeping around the tools: budget, repeats, draft."""

    ctx: Episode
    budget: int = field(default_factory=config.max_tool_calls)
    calls: int = 0
    made: set[str] = field(default_factory=set)
    draft: str | None = None

    def handle_reply(
        self, tool_calls: list[tuple[str, dict]], offered: list[str]
    ) -> list[tuple[str, Submission | None]]:
        """Observations for one reply's tool calls, stopping at an accepted submission."""
        out: list[tuple[str, Submission | None]] = []
        answered_over_budget = False
        for name, args in tool_calls:
            if name in (ToolName.RUN_SQL, ToolName.SUBMIT) and str(args.get("sql") or "").strip():
                self.draft = args["sql"]
            key = _call_key(name, args)
            answers = name in config.ANSWERING_TOOLS
            if self.calls >= self.budget and (not answers or answered_over_budget):
                observation, answer = prompts.out_of_calls_for(MODE), None
            elif key in self.made and not answers:
                self.calls += 1
                observation, answer = (
                    "You already made this exact call; its result is above.",
                    None,
                )
            else:
                if self.calls >= self.budget:
                    answered_over_budget = True
                self.made.add(key)
                self.calls += 1
                observation, answer = _dispatch(self.ctx, name, args, offered)
            out.append((observation, answer))
            if answer is not None:
                break
        return out


def new_episode(db_id: str, embed: Callable, sqlite_root: Path) -> Episode:
    ctx = Episode(catalog=load_catalog(db_id), embed=embed, database_name=db_id)
    ctx.sqlite_path = str(sqlite_root / db_id / f"{db_id}.sqlite")
    return ctx


def _parse_tool_calls(message: Any) -> tuple[list[dict], list[tuple[str, dict, str]]]:
    """(raw tool_calls to echo back, [(name, args, id)]) -- invalid JSON args dropped,
    as LangChain moves them to ``invalid_tool_calls``."""
    raw, parsed = [], []
    for tc in getattr(message, "tool_calls", None) or []:
        fn = tc.function
        try:
            args = json.loads(fn.arguments) if fn.arguments else {}
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(args, dict):
            continue
        raw.append(
            {
                "type": "function",
                "id": tc.id,
                "function": {"name": fn.name, "arguments": fn.arguments},
            }
        )
        parsed.append((fn.name or "", args, tc.id or fn.name))
    return raw, parsed


@dataclass
class ModelSettings:
    model: str
    max_tokens: int = 8192
    temperature: float = 0.6
    top_p: float = 0.95
    seed: int | None = None
    enable_thinking: bool | None = True
    retries: int = 6
    timeout_s: float = 900.0


def _chat(client: Any, settings: ModelSettings, messages: list[dict], tool_defs: list[dict]) -> Any:
    kwargs: dict[str, Any] = dict(
        model=settings.model,
        messages=messages,
        tools=tool_defs,
        max_tokens=settings.max_tokens,
        temperature=settings.temperature,
        top_p=settings.top_p,
        timeout=settings.timeout_s,
    )
    if settings.seed is not None:
        kwargs["seed"] = settings.seed
    if settings.enable_thinking is not None:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": settings.enable_thinking}}
    last: Exception | None = None
    for attempt in range(1, settings.retries + 1):
        try:
            response = client.chat.completions.create(**kwargs)
            if not getattr(response, "choices", None):
                raise RuntimeError(f"no choices in model response: {str(response)[:300]}")
            return response
        except Exception as error:  # noqa: BLE001
            last = error
            if attempt == settings.retries:
                break
            time.sleep(2**attempt + random.uniform(0, 1))
    raise last  # type: ignore[misc]


def run_episode(
    client: Any,
    settings: ModelSettings,
    db_id: str,
    question: str,
    evidence: str | None,
    embed: Callable,
    sqlite_root: Path,
) -> dict[str, Any]:
    """``loop.run_episode`` for one BIRD question; returns the submission and stats."""
    ctx = new_episode(db_id, embed, sqlite_root)
    session = ToolSession(ctx)
    messages: list[dict] = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": user_message(question, evidence)},
    ]
    tool_defs = tools()
    offered = [t["function"]["name"] for t in tool_defs]
    nudges = 0
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "model_calls": 0}
    trace: list[dict] = []
    tool_counts: dict[str, int] = {}

    def result(submission: Submission | None, reason: str) -> dict[str, Any]:
        return {
            "sql": submission.sql if submission else None,
            "reason": reason,
            "tool_calls": session.calls,
            "tool_counts": tool_counts,
            "usage": usage,
            "trace": trace,
        }

    while True:
        last_turn = session.calls >= session.budget
        if last_turn:
            last_call = prompts.last_call_for(MODE)
            messages.append({"role": "user", "content": last_call})
            trace.append({"role": "user", "content": last_call})
            tool_defs = tools(last_turn=True)
            offered = [t["function"]["name"] for t in tool_defs]
        try:
            response = _chat(client, settings, messages, tool_defs)
        except Exception as error:  # noqa: BLE001
            trace.append({"role": "error", "content": str(error)})
            return result(None, "model_error")
        usage["model_calls"] += 1
        if response.usage:
            usage["prompt_tokens"] += response.usage.prompt_tokens or 0
            usage["completion_tokens"] += response.usage.completion_tokens or 0
        message = response.choices[0].message
        raw_calls, calls = _parse_tool_calls(message)
        content = message.content
        assistant: dict[str, Any] = {"role": "assistant", "content": content if (content or raw_calls) else ""}
        if raw_calls:
            assistant["tool_calls"] = raw_calls
        messages.append(assistant)
        trace.append(
            {
                "role": "assistant",
                "content": (content or "")[:2000],
                "tool_calls": [{"name": n, "args": a} for n, a, _ in calls],
                "finish_reason": response.choices[0].finish_reason,
            }
        )

        if not calls:
            nudges += 1
            if last_turn or nudges > _MAX_CONSECUTIVE_NUDGES:
                return result(None, "no_submission")
            nudge = prompts.nudge_for(MODE)
            messages.append({"role": "user", "content": nudge})
            trace.append({"role": "user", "content": nudge})
            continue
        nudges = 0

        observations = session.handle_reply([(n, a) for n, a, _ in calls], offered)
        for (name, _args, call_id), (observation, answer) in zip(calls, observations):
            tool_counts[name] = tool_counts.get(name, 0) + 1
            messages.append({"role": "tool", "content": observation, "tool_call_id": call_id})
            trace.append({"role": "tool", "name": name, "content": observation})
            if answer is not None:
                return result(answer, "submitted")
        if last_turn:
            return result(None, "budget_exhausted")
