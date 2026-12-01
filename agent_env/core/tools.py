#!/usr/bin/env python3
"""Acquisition tools: PROBE / RETRIEVE / ASK.

Design rules taken from the task contract:

* PROBE reuses ``core.db`` -- the ``Executor`` seam and the ``_read_only_query``
  guard.  No other database code is added here; the guard is applied here as well
  as inside MySQLExecutor so the SQLite path is guarded too.
* RETRIEVE is a deterministic lexical search (Okapi BM25) implemented in pure
  Python -- no embeddings, no network, no third-party dependency (``rank_bm25``
  is not in requirements.txt).  Ties break on ``cid`` so the top-3 is stable.
* ASK selects only from pre-authored endpoints.  A cached matcher can return
  zero, one, or multiple endpoint matches; only exactly one returns an answer.
  An endpoint may declare ``covers``: several requirement ids of one decision
  answered by one authored sentence (``meta.covered_pids``).
* Every tool output is cached by ``(tool, input)`` so a whole episode replays
  deterministically (EA&B reproduction package requirement, §4).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from core import settings as C
from core.settings import NEUTRAL_ASK_REPLY

# one line per offending file, not one per item
_warned_neutral: set[str] = set()


def canonical_neutral_reply(file_value: str | None, source: str = "endpoint file") -> str:
    """Always the config string; the endpoint file's own value only warns.

    A per-workload refusal sentence would make "ASK returned nothing" a
    different stimulus in each workload, which is not something the design can
    absorb.  The endpoint JSON keeps its own ``neutral_refusal`` for provenance
    and is never rewritten."""
    if file_value and file_value != NEUTRAL_ASK_REPLY:
        if source not in _warned_neutral:
            _warned_neutral.add(source)
            print(
                f"[warn] {source} declares neutral_refusal {file_value!r}; "
                f"the harness uses the canonical {NEUTRAL_ASK_REPLY!r} "
                f"(core.settings.NEUTRAL_ASK_REPLY)",
                file=sys.stderr,
                flush=True,
            )
    return NEUTRAL_ASK_REPLY


# --------------------------------------------------------------------- results


@dataclass
class ToolResult:
    """What one tool invocation returns to the episode loop."""

    output: str | None
    output_sha: str | None = None
    error: str | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.output_sha is None and self.output is not None:
            self.output_sha = sha(self.output)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ----------------------------------------------------------------- tool cache


class ToolCache:
    """(tool, input) -> {output, error, meta} on disk; concurrent-safe write.

    Mirrors ``core.llm.call_llm``'s cache discipline (merge latest + atomic
    replace, pid/thread-scoped tmp name)."""

    def __init__(self, path: str | os.PathLike | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()

    @staticmethod
    def key(tool: str, tool_input: str) -> str:
        return hashlib.sha256(f"{tool}|{tool_input}".encode()).hexdigest()[:24]

    def _read(self) -> dict:
        if not self.path or not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text())
        except json.JSONDecodeError:
            return {}

    def get(self, tool: str, tool_input: str) -> ToolResult | None:
        rec = self._read().get(self.key(tool, tool_input))
        if rec is None:
            return None
        return ToolResult(
            output=rec.get("output"),
            output_sha=rec.get("output_sha"),
            error=rec.get("error"),
            meta=dict(rec.get("meta") or {}, cache="hit", tool_cache_hit=True),
        )

    def put(self, tool: str, tool_input: str, result: ToolResult) -> None:
        if not self.path:
            return
        with self._lock:
            latest = self._read()
            latest[self.key(tool, tool_input)] = {
                "tool": tool,
                "input": tool_input,
                "output": result.output,
                "output_sha": result.output_sha,
                "error": result.error,
                "meta": {
                    k: v for k, v in result.meta.items() if k not in {"cache", "tool_cache_hit", "tool_latency_ms"}
                },
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(latest, indent=1, ensure_ascii=False))
            tmp.replace(self.path)


# ------------------------------------------------------------------- tool base


class Tool(ABC):
    """One acquisition channel.  ``budget`` is the per-episode call cap (§3)."""

    name: str = "tool"

    def __init__(self, budget: int, cache: ToolCache | None = None):
        self.budget = int(budget)
        self.cache = cache or ToolCache(None)
        self.capture_raw = False

    def cache_input(self, tool_input: str) -> str:
        """Cache-key material.  Overridden where a tool's answer depends on more
        than the input string (ASK depends on the item's endpoints)."""
        return tool_input

    def invoke(self, tool_input: str) -> ToolResult:
        started = time.monotonic()
        cache_input = self.cache_input(tool_input)
        if self.capture_raw:
            cache_input = "raw-v2|" + str(getattr(self, "cache_revision", "")) + "|" + cache_input
        cached = self.cache.get(self.name, cache_input)
        if cached is not None:
            cached.meta["tool_latency_ms"] = round((time.monotonic() - started) * 1000, 3)
            return cached
        result = self._invoke(tool_input)
        # ``cache_hit`` is reserved for a backend-native cache (e.g.,
        # BigQuery).  ``tool_cache_hit`` reports the harness replay cache.
        result.meta.setdefault("tool_cache_hit", False)
        result.meta["tool_latency_ms"] = round((time.monotonic() - started) * 1000, 3)
        if "cache_hit" in result.meta:
            result.meta.setdefault("backend_cache_hit", result.meta["cache_hit"])
        if result.error is None:
            # never cache a failure -- a dead connection or a transient backend
            # error must not be replayed as if it were an observation (the
            # core.scoring gold-cache discipline)
            self.cache.put(self.name, cache_input, result)
        return result

    @abstractmethod
    def _invoke(self, tool_input: str) -> ToolResult:
        raise NotImplementedError


# ------------------------------------------------------------------------ probe


class NullExecutor:
    """``Executor``-shaped stand-in used when no database is connected."""

    def __init__(self, error: str = "no db connection"):
        self.error = error

    def execute(self, sql: str) -> tuple[list | None, str | None]:
        return None, self.error


def render_rows(rows: list, max_rows: int = 20, max_chars: int = 2000) -> str:
    """Deterministic rendering with the protocol's caps and truncation notice.

    ``rows`` may be a capped fetch of ``max_rows + 1`` rows (``execute_capped``),
    in which case ``len(rows)`` is NOT the size of the result set -- it is only
    evidence that more rows exist.  Reporting it as the total told the model
    "21 rows returned" for a table with a million rows, which is a false fact
    about the database, not a display detail.
    """
    total = len(rows)
    shown = rows[:max_rows]
    lines = [" | ".join("NULL" if v is None else str(v) for v in row) for row in shown]
    body = "\n".join(lines) if lines else "(0 rows)"
    if total > len(shown):
        note = f"(more than {len(shown)} rows; first {len(shown)} shown)"
    else:
        note = f"({total} row(s) returned)"
    text = body + "\n" + note
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... [truncated to {max_chars} characters]"
    return text


_SQL_FENCE = re.compile(
    r"```(?:[ \t]*(?:sqlite|googlesql|bigquery|mysql|sql)(?=\s))?[ \t]*\n?(.*?)\s*```", re.DOTALL | re.IGNORECASE
)


def strip_sql_fence(text):
    """Remove one Markdown code fence (```, ```sql, ...) that encloses the WHOLE payload.

    Anything else -- an unterminated fence, text outside the fence, single
    BigQuery identifier backticks -- is returned unchanged, so the read-only
    guard still sees exactly what would be executed.
    """
    if not isinstance(text, str):
        return text
    stripped = text.strip()
    if not stripped.startswith("```"):
        return text
    match = _SQL_FENCE.fullmatch(stripped)
    if not match or not match.group(1).strip():
        return text
    return match.group(1).strip()


class ProbeTool(Tool):
    """``PROBE <sql>`` -- one read-only query through a ``core.db`` Executor."""

    name = "probe"

    def __init__(
        self,
        executor,
        budget: int,
        cache: ToolCache | None = None,
        max_rows: int = 20,
        max_chars: int = 2000,
        feedback_only: bool = False,
        cache_scope: str = "",
    ):
        super().__init__(budget, cache)
        self.executor = executor or NullExecutor()
        self.max_rows = max_rows
        self.max_chars = max_chars
        self.feedback_only = feedback_only
        self.cache_scope = cache_scope

    def cache_input(self, tool_input: str) -> str:
        return f"{self.cache_scope}|" f"{'feedback-only' if self.feedback_only else 'rows'}|{tool_input}"

    def _invoke(self, tool_input: str) -> ToolResult:
        from core.db import _read_only_query

        # A fenced payload (```sql ... ```) is the model's formatting, not SQL.
        tool_input = strip_sql_fence(tool_input)
        try:
            safe, reason = _read_only_query(tool_input)
        except Exception as exc:  # unparsable SQL
            return ToolResult(
                output=None, error=f"read-only guard: {type(exc).__name__}: {exc}"[:200], meta={"guard": "parse_error"}
            )
        if not safe:
            return ToolResult(output=None, error=reason, meta={"guard": "rejected"})
        capped = hasattr(self.executor, "execute_capped")
        db_started = time.monotonic()
        if capped:
            rows, err = self.executor.execute_capped(tool_input, self.max_rows)
        else:
            rows, err = self.executor.execute(tool_input)
        executor_meta = dict(getattr(self.executor, "last_meta", {}) or {})
        if self.capture_raw:
            executor_meta.update(
                {
                    "db_latency_ms": round((time.monotonic() - db_started) * 1000, 3),
                    "raw_payload": json.loads(json.dumps({"rows": rows, "error": err}, default=str)),
                    "raw_payload_scope": "executor_return_not_full_database_result",
                    "fetch_row_cap": self.max_rows + 1 if capped else None,
                    "raw_result_complete": err is None and not (capped and len(rows or []) > self.max_rows),
                    "render_max_rows": self.max_rows,
                    "render_max_chars": self.max_chars,
                }
            )
        if err is not None:
            return ToolResult(output=None, error=str(err)[:200], meta={"guard": "passed", **executor_meta})
        if self.feedback_only:
            return ToolResult(
                output="Query executed successfully.", meta={"guard": "passed", "feedback_only": True, **executor_meta}
            )
        text = render_rows(rows or [], self.max_rows, self.max_chars)
        if self.capture_raw:
            executor_meta["characters_truncated"] = f"[truncated to {self.max_chars} characters]" in text
        n_fetched = len(rows or [])
        # ``n_rows`` is the size of the result set; a capped fetch that came
        # back full only proves there are more, so it is recorded as unknown
        # rather than as max_rows + 1.
        truncated = capped and n_fetched > self.max_rows
        return ToolResult(
            output=text,
            meta={
                "guard": "passed",
                "n_rows": None if truncated else n_fetched,
                "n_rows_fetched": n_fetched,
                "rows_truncated": truncated,
                **executor_meta,
            },
        )


# ---------------------------------------------------------------------- inspect

INSPECT_ACTIONS = ("VALUES", "ROWS")
INSPECT_TEMPLATE_VERSION = "inspect-v1"
INSPECT_BACKENDS = ("sqlite", "mysql", "bigquery")
# one identifier part: "..", `..`, [..] (no newline, no backtick inside) or a bare run
_IDENT_PART = re.compile(r'"([^"\n`]+)"|`([^`\n]+)`|\[([^\]\n`]+)\]|([A-Za-z0-9_$*\-]+)')
_BARE = {
    "sqlite": re.compile(r"[A-Za-z_][A-Za-z0-9_$]*"),
    "mysql": re.compile(r"[A-Za-z_][A-Za-z0-9_$]*"),
    "bigquery": re.compile(r"[A-Za-z0-9_\-]+\*?"),
}
_ROWS_SPLIT = re.compile(r"^(?P<table>.+?)\s+WHERE\s+(?P<cond>.+)\s+SHOW\s+(?P<cols>.+?)$", re.DOTALL | re.IGNORECASE)


def _ident_parts(text: str, backend: str) -> list[str]:
    """Split a dotted identifier into its unquoted parts; ValueError if it is not one.

    A quoted BigQuery part may itself be dotted (`project.dataset.table`)."""
    text, parts, pos = text.strip(), [], 0
    while True:
        m = _IDENT_PART.match(text, pos)
        if not m:
            raise ValueError(f"invalid identifier: {text[:80]!r}")
        quoted = next((g for g in m.groups()[:3] if g is not None), None)
        if quoted is None:
            if not _BARE[backend].fullmatch(m.group(4)):
                raise ValueError(f"invalid identifier: {text[:80]!r}")
            parts.append(m.group(4))
        else:
            parts.extend(quoted.split(".") if backend == "bigquery" else [quoted])
        pos = m.end()
        if pos == len(text):
            break
        if text[pos] != ".":
            raise ValueError(f"invalid identifier: {text[:80]!r}")
        pos += 1
    if any(not p.strip() for p in parts):
        raise ValueError(f"invalid identifier: {text[:80]!r}")
    return parts


def _q(name: str) -> str:
    """Backtick quoting: an identifier (never a string literal) on SQLite, MySQL and BigQuery."""
    return "`" + name + "`"


class InspectTool(Tool):
    """``VALUES <table>.<column>`` and ``ROWS <table> WHERE <condition> SHOW <columns>``.

    Purpose-specific inspection actions (--probe-tools sql+inspect) rendered as
    fixed SQL templates and executed through the same Executor and read-only
    guard as PROBE.  The table must lie in the item's permitted scope: a table of
    the schema catalog (SQLite/MySQL, matched case-insensitively and rendered with
    its catalog spelling) or a ``project.dataset.table`` under one of the item's
    ``allowed_table_prefixes`` (BigQuery, whose executor keeps its own scope and
    cost gate).  Invoked with the action text including its verb."""

    name = "inspect"

    def __init__(
        self,
        executor,
        backend: str,
        budget: int,
        cache: ToolCache | None = None,
        max_rows: int = 20,
        max_chars: int = 2000,
        cache_scope: str = "",
        table_names=None,
        allowed_table_prefixes=(),
    ):
        super().__init__(budget, cache)
        if backend not in INSPECT_BACKENDS:
            raise ValueError(f"unknown inspect backend {backend!r}")
        self.executor = executor or NullExecutor()
        self.backend = backend
        self.max_rows, self.max_chars = max_rows, max_chars
        self.cache_scope = cache_scope
        self.tables = {str(t).lower(): str(t) for t in (table_names or ())}
        self.allowed_table_prefixes = tuple(p.rstrip(".") + "." for p in allowed_table_prefixes or ())

    def cache_input(self, tool_input: str) -> str:
        return f"{self.cache_scope}|{INSPECT_TEMPLATE_VERSION}|{tool_input}"

    # ----------------------------------------------------------- identifiers
    def table_sql(self, parts: list[str]) -> str:
        if self.backend == "bigquery":
            if len(parts) != 3 or "*" in parts[0] + parts[1] or "*" in parts[2][:-1]:
                raise ValueError("a BigQuery table must be project.dataset.table")
            name = ".".join(parts)
            if not self.allowed_table_prefixes or not any(name.startswith(p) for p in self.allowed_table_prefixes):
                raise ValueError(f"table {name!r} is outside the item's table scope")
            return _q(name)
        if len(parts) != 1 or "*" in parts[0] or parts[0].lower() not in self.tables:
            raise ValueError(f"unknown table {'.'.join(parts)!r}")
        return _q(self.tables[parts[0].lower()])

    def column_sql(self, parts: list[str]) -> str:
        if not parts or any("*" in p for p in parts):
            raise ValueError("invalid column")
        if self.backend != "bigquery" and len(parts) > 2:
            raise ValueError("invalid column")
        return ".".join(_q(p) for p in parts)

    def split_table_column(self, text: str) -> tuple[str, str]:
        parts = _ident_parts(text, self.backend)
        n = 3 if self.backend == "bigquery" else 1
        if len(parts) < n + 1 or (self.backend != "bigquery" and len(parts) != 2):
            raise ValueError("VALUES needs table.column")
        return self.table_sql(parts[:n]), self.column_sql(parts[n:])

    @staticmethod
    def check_condition(cond: str) -> str:
        import sqlparse
        from sqlparse import tokens as T

        cond = cond.strip()
        if not cond:
            raise ValueError("empty condition")
        depth = 0
        for tok in (t for s in sqlparse.parse(cond) for t in s.flatten()):
            if tok.ttype in T.Comment:
                raise ValueError("comments are not allowed in a ROWS condition")
            if tok.ttype in T.Punctuation and tok.value == ";":
                raise ValueError("a ROWS condition must be one expression (no ';')")
            if tok.ttype in T.Punctuation and tok.value in "()":
                depth += 1 if tok.value == "(" else -1
                if depth < 0:
                    raise ValueError("unbalanced parentheses in ROWS condition")
        if depth:
            raise ValueError("unbalanced parentheses in ROWS condition")
        return cond

    def split_columns(self, text: str) -> list[str]:
        cols, buf, quote = [], "", None
        closing = {'"': '"', "`": "`", "[": "]"}
        for ch in text:
            if quote:
                buf += ch
                if ch == closing[quote]:
                    quote = None
            elif ch in closing:
                quote = ch
                buf += ch
            elif ch == ",":
                cols.append(buf)
                buf = ""
            else:
                buf += ch
        cols.append(buf)
        out = []
        for col in cols:
            col = col.strip()
            if col == "*" and len(cols) == 1:
                out.append("*")
                continue
            out.append(self.column_sql(_ident_parts(col, self.backend)))
        return out

    def statements(self, tool_input: str) -> tuple[str, list[str]]:
        """(action, generated SQL statements); ValueError for an invalid action."""
        verb, _, payload = tool_input.strip().partition(" ")
        payload = strip_sql_fence(payload.strip()).strip()
        if verb not in INSPECT_ACTIONS or not payload:
            raise ValueError("expected VALUES table.column or ROWS table WHERE condition SHOW columns")
        limit = self.max_rows + 1
        if verb == "VALUES":
            table, col = self.split_table_column(payload)
            return verb, [
                f"SELECT {col}, COUNT(*) FROM {table} WHERE {col} IS NOT NULL "
                f"GROUP BY {col} ORDER BY 2 DESC, 1 LIMIT {limit}",
                f"SELECT COUNT(*) FROM {table} WHERE {col} IS NULL",
            ]
        m = _ROWS_SPLIT.match(payload)
        if not m:
            raise ValueError("ROWS needs: table WHERE condition SHOW col1, col2, ...")
        table = self.table_sql(_ident_parts(m.group("table"), self.backend))
        cond = self.check_condition(m.group("cond"))
        cols = self.split_columns(m.group("cols"))
        return verb, [f"SELECT {', '.join(cols)} FROM {table} WHERE ({cond}) LIMIT {limit}"]

    # -------------------------------------------------------------- execution
    def _invoke(self, tool_input: str) -> ToolResult:
        from core.db import _read_only_query

        try:
            verb, sqls = self.statements(tool_input)
        except ValueError as exc:
            return ToolResult(
                output=None,
                error=f"{tool_input.split(' ', 1)[0]}: {exc}"[:200],
                meta={"guard": "rejected", "internal_statements": 0, "executed_sql": []},
            )
        executed, raw, stmt_meta = [], [], []
        results = []
        for sql in sqls:
            try:
                safe, reason = _read_only_query(sql)
            except Exception as exc:
                safe, reason = False, f"read-only guard: {type(exc).__name__}: {exc}"
            if not safe:
                return ToolResult(
                    output=None,
                    error=str(reason)[:200],
                    meta={
                        "guard": "rejected",
                        "action": verb,
                        "executed_sql": executed,
                        "internal_statements": len(executed),
                    },
                )
            started = time.monotonic()
            if hasattr(self.executor, "execute_capped"):
                rows, err = self.executor.execute_capped(sql, self.max_rows)
            else:
                rows, err = self.executor.execute(sql)
            executed.append(sql)
            stmt_meta.append(
                {
                    **dict(getattr(self.executor, "last_meta", {}) or {}),
                    "db_latency_ms": round((time.monotonic() - started) * 1000, 3),
                }
            )
            raw.append(json.loads(json.dumps({"sql": sql, "rows": rows, "error": err}, default=str)))
            if err is not None:
                break
            results.append(rows or [])
        meta = {
            "guard": "passed",
            "action": verb,
            "template_version": INSPECT_TEMPLATE_VERSION,
            "executed_sql": executed,
            "internal_statements": len(executed),
            "statement_meta": stmt_meta,
        }
        if self.capture_raw:
            meta.update(
                raw_payload={"statements": raw},
                raw_payload_scope="executor_return_not_full_database_result",
                fetch_row_cap=self.max_rows + 1,
                render_max_rows=self.max_rows,
                render_max_chars=self.max_chars,
            )
        err = raw[-1]["error"] if raw else None
        if err is not None:
            return ToolResult(output=None, error=str(err)[:200], meta=meta)
        rows = results[0]
        body = render_rows(rows, self.max_rows, 10**9)
        if verb == "VALUES":
            nulls = results[1][0][0] if results[1] and results[1][0] else 0
            body += f"\nNULL: {nulls}"
            meta["null_count"] = nulls
        text = body
        if len(text) > self.max_chars:
            text = text[: self.max_chars] + f"\n... [truncated to {self.max_chars} characters]"
        truncated = len(rows) > self.max_rows
        meta.update(
            n_rows=None if truncated else len(rows),
            n_rows_fetched=len(rows),
            rows_truncated=truncated,
            characters_truncated=len(body) > self.max_chars,
        )
        return ToolResult(output=text, meta=meta)


# -------------------------------------------------------------------------- ask


ON_TOPIC_SYSTEM = "You judge whether a question is about a stated point. Answer YES or NO."

# Constant judge prompt (auditable, byte-stable across campaigns).
ON_TOPIC_PROMPT = """\
A user asked a data team this question:

USER QUESTION:
{question}

There is exactly one point of clarification the user is prepared to answer. In
the analyst's own words that point is:

POINT:
{point}

The analyst has now asked the user:

ANALYST QUESTION:
{asked}

Is the ANALYST QUESTION asking about the POINT (even loosely or partially)?

Answer with one word: YES or NO.
"""


class AskTool(Tool):
    """``ASK <question>`` -- the simulated user, gated by a cached judge (§5).

    ``judge`` is ``(question, point, asked) -> bool``.  In dry-run the harness
    passes a constant-true gate, so no LLM is involved."""

    name = "ask"

    def __init__(
        self,
        endpoints: list[dict],
        budget: int,
        cache: ToolCache | None = None,
        judge=None,
        neutral_refusal: str | None = None,
        question: str = "",
        item: str = "",
        gate_model: str = "constant-true",
        neutral_refusal_source: str = "endpoint file",
    ):
        super().__init__(budget, cache)
        self.endpoints = list(endpoints)
        self.item = item
        self.judge = judge or (lambda question, point, asked: True)
        self.neutral_refusal = canonical_neutral_reply(neutral_refusal, neutral_refusal_source)
        self.question = question
        # Which model decided "is this ASK on topic".  A verdict is only
        # comparable to another verdict from the same gate, so it is part of
        # the cache key (the cache file name carries it too).
        self.gate_model = gate_model

    def cache_input(self, tool_input: str) -> str:
        # the same question text asked on two different items must NOT share a
        # cached answer.  Endpoint identity is also included so a reviewed
        # simulator cannot replay an answer from an older draft, and the gate
        # model so two gates never share a verdict.  ``matcher-v3`` retires
        # every v2 entry, which was keyed without the gate model.
        endpoint_identity = json.dumps(
            [
                {
                    "pid": ep.get("pid"),
                    "point": ep.get("point") or ep.get("topic"),
                    "answer_sha": sha(ep.get("answer") or ""),
                    # only for an endpoint that DECLARES covers, so every key written
                    # before this field existed stays byte-identical
                    **({"covers": [str(c) for c in ep["covers"]]} if len(ep.get("covers") or []) > 1 else {}),
                }
                for ep in self.endpoints
            ],
            sort_keys=True,
            ensure_ascii=False,
        )
        return f"{self.item}|matcher-v3|gate={self.gate_model}|" f"{sha(endpoint_identity)}|{tool_input}"

    def _invoke(self, tool_input: str) -> ToolResult:
        matches = []
        mapper_calls = []

        def finish(result):
            if self.capture_raw:
                result.meta["raw_payload"] = {
                    "output": result.output,
                    "error": result.error,
                    "mapper_calls": mapper_calls,
                }
                result.meta["mapper_accounting"] = "environment implementation, separate from agent generation budget"
            return result

        for ep in self.endpoints:
            point = ep.get("point") or ep.get("topic") or ""
            try:
                on_topic = bool(self.judge(self.question, point, tool_input))
            except Exception as exc:
                if self.capture_raw and getattr(self.judge, "last_call", None):
                    mapper_calls.append(dict(self.judge.last_call))
                return finish(
                    ToolResult(
                        output=None, error=f"ask gate failed: {type(exc).__name__}: {exc}"[:200], meta={"gate": "error"}
                    )
                )
            if self.capture_raw and getattr(self.judge, "last_call", None):
                mapper_calls.append(dict(self.judge.last_call))
            if on_topic:
                matches.append(ep)
        if len(matches) == 1:
            ep = matches[0]
            if not ep.get("answer"):
                return finish(
                    ToolResult(
                        output=None,
                        error="matched endpoint has no frozen answer",
                        meta={"gate": "invalid_endpoint", "pid": ep.get("pid")},
                    )
                )
            # ``covered_pids`` is what downstream credits: one authored answer
            # may resolve several requirement ids of the same decision.  ``pid``
            # stays the endpoint's own primary id so every existing consumer and
            # every stored trace keeps its meaning.
            covered = C.endpoint_covers(ep)
            return finish(
                ToolResult(
                    output=ep["answer"],
                    meta={
                        "gate": "matched",
                        "matched": True,
                        "pid": ep.get("pid"),
                        "endpoint_item": ep.get("item"),
                        "covered_pids": covered,
                        "candidate_pids": [ep.get("pid")],
                        "match_rule": "exactly_one_endpoint",
                    },
                )
            )
        gate = "unmatched" if not matches else "ambiguous"
        return finish(
            ToolResult(
                output=self.neutral_refusal,
                meta={
                    "gate": gate,
                    "matched": False,
                    "pid": None,
                    "candidate_pids": [ep.get("pid") for ep in matches],
                    "match_rule": "exactly_one_endpoint",
                    "unnecessary_ask": True,
                },
            )
        )


# ------------------------------------------------------------- adapter slot §9
