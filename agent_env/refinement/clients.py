"""Model access for the refinement harness: one client interface, a deterministic mock, a gated real client, and a
thread-safe cost ledger with a hard USD cap.

Client interface (what review_loop.run_review calls):  client(prompt, *, max_output_tokens, turn_index) -> str
    attributes: model, last_usage (dict with prompt_tokens / completion_tokens), last_cache_hit (bool)
The mock reports usage through ``last_usage`` like a real client, so token accounting is exercised as in a live run.

The real client can only be built when BOTH an explicit ``live=True`` (CLI --live) is passed AND the environment variable
REFINEMENT_ALLOW_LIVE == "1".  Otherwise ``LiveRefused`` is raised before any provider module is imported.

Answerer interface (EDQ question turns):  answerer(question, statements, neutral) -> (text, usage, cache_hit)

Cost cap semantics (CapLedger): ``cap_usd = X`` means the recorded spend never exceeds X.  Before every call (agent model
or answerer) the worst case of that call (prompt chars / 3 tokens + the requested output cap, at the price table) is
RESERVED under a lock; the call is refused (stop exception) when spent + reserved by other in-flight calls + this worst
case would exceed X.  After the call the reservation is replaced by the real cost.  A call that fails without usage is
charged its worst case.  There is no multiplier.  The guarantee holds as long as a prompt has at most chars / 3 tokens
and the price table is right; the table is a placeholder (settings.PRICES_STATUS).
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time

import settings as CFG  # also puts agent_env/ on sys.path for core.*
import prompt_blocks as PB
from core.base_loop import StudyLLM
from core.prompts import AGENT_SYSTEM
from core.tools import ToolResult

LIVE_ENV_VAR = "REFINEMENT_ALLOW_LIVE"


class LiveRefused(RuntimeError):
    """Raised when a real model client is requested without live permission."""
    pass


def live_allowed(live: bool) -> bool:
    """Return True only when live is requested and the live environment variable is set to 1."""
    return bool(live) and os.environ.get(LIVE_ENV_VAR) == "1"


def require_live(live: bool, what: str):
    """Raise LiveRefused unless live model calls are allowed."""
    if not live_allowed(live):
        raise LiveRefused(
            f"refusing to build a real {what}: needs --live AND {LIVE_ENV_VAR}=1 "
            f"(live={bool(live)}, {LIVE_ENV_VAR}={os.environ.get(LIVE_ENV_VAR)!r})"
        )


def mock_tokens(text: str) -> int:
    """Return a rough token count for text (about four characters per token)."""
    return int(math.ceil(len(text or "") / 4.0))


class MockClient:
    """Deterministic scripted client.  Responses are returned in order; when the script is exhausted the last response
    is repeated.  Usage: prompt_tokens = ceil(len(prompt)/4), completion_tokens = ceil(len(response)/4)."""

    def __init__(self, script, model="mock-model"):
        if not script:
            raise ValueError("empty mock script")
        self.script, self.model, self.i = list(script), model, 0
        self.last_usage, self.last_cache_hit = None, False
        self.calls = []

    def __call__(self, prompt, *, max_output_tokens, turn_index):
        text = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        self.last_usage = {
            "prompt_tokens": mock_tokens(prompt),
            "completion_tokens": mock_tokens(text),
            "reasoning_tokens": 0,
            "simulated": True,
        }
        self.last_cache_hit = False
        self.calls.append({"turn_index": turn_index, "max_output_tokens": max_output_tokens})
        return text


# ----------------------------------------------------------------------------- cost ledger with a hard cap


class CapLedger:
    """Thread-safe ledger.  See the module docstring for the cap semantics.  ``stop`` = exception class raised on refusal
    (the runner passes review_loop.BudgetStop, which the review loop lets propagate)."""

    def __init__(self, path, cap_usd, prices=None, stop=RuntimeError):
        if cap_usd is None or float(cap_usd) <= 0:
            raise ValueError("the cost cap must be a positive number of USD")
        self.path = None if path is None else CFG.assert_inside(path)
        self.cap, self.prices, self.stop = float(cap_usd), dict(prices or CFG.PRICES), stop
        self.lock = threading.RLock()
        self.spent, self.reserved = 0.0, 0.0
        self.by_model, self.refused, self.calls_without_usage = {}, 0, 0
        if self.path is not None and self.path.exists():  # resume: carry the earlier spend
            d = json.loads(self.path.read_text())
            self.spent, self.by_model = float(d.get("spent_usd", 0.0)), d.get("by_model", {})
        self._save()

    def price(self, model):
        p = self.prices.get(model)
        if p is None:
            raise ValueError(f"no price for {model}; refusing a call without a ledger price")
        return p

    def worst_case(self, model, prompt_chars, max_output_tokens):
        p = self.price(model)
        return (prompt_chars / 3.0) * p["prompt"] / 1e6 + max_output_tokens * p["completion"] / 1e6

    def reserve(self, model, prompt_chars, max_output_tokens):
        worst = self.worst_case(model, prompt_chars, max_output_tokens)
        with self.lock:
            if self.spent + self.reserved + worst > self.cap:
                self.refused += 1
                self._save()
                raise self.stop(
                    f"cost cap ${self.cap:.2f}: spent ${self.spent:.4f} + in flight ${self.reserved:.4f} "
                    f"+ worst case of the next call ${worst:.4f} would exceed it"
                )
            self.reserved += worst
        return worst

    def settle(self, worst, model, usage, cache_hit=False):
        """Replace a reservation by the real cost.  Cache hit -> 0.  No usage and no cache hit -> the worst case."""
        p = self.price(model)
        with self.lock:
            self.reserved = max(0.0, self.reserved - worst)
            m = self.by_model.setdefault(
                model,
                {
                    "calls": 0,
                    "cache_hits": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "usd": 0.0,
                    "price_usd_per_mtok": p,
                },
            )
            if cache_hit:
                m["cache_hits"] += 1
                cost = 0.0
            elif usage and isinstance(usage.get("prompt_tokens"), int):
                pt, ct = usage["prompt_tokens"], usage.get("completion_tokens") or 0
                cost = pt * p["prompt"] / 1e6 + ct * p["completion"] / 1e6
                m["calls"] += 1
                m["prompt_tokens"] += pt
                m["completion_tokens"] += ct
            else:
                cost = worst
                m["calls"] += 1
                self.calls_without_usage += 1
            m["usd"] = round(m["usd"] + cost, 6)
            self.spent += cost
            self._save()
        return cost

    def _save(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "cap_usd": self.cap,
                    "spent_usd": round(self.spent, 6),
                    "reserved_usd": round(self.reserved, 6),
                    "refused_calls": self.refused,
                    "calls_without_usage": self.calls_without_usage,
                    "by_model": self.by_model,
                    "prices_status": CFG.PRICES_STATUS,
                },
                indent=1,
            )
        )
        tmp.replace(self.path)


class GuardedClient:
    """Any client behind the ledger: reserve -> call (bounded retries) -> settle.  Same call signature as the inner one."""

    NO_RETRY = ("BudgetStop", "LiveRefused", "CacheMiss")

    def __init__(self, inner, ledger, retries=0, backoff_s=2.0):
        self.inner, self.ledger, self.retries, self.backoff_s = inner, ledger, int(retries), backoff_s
        self.model = inner.model
        self.last_usage, self.last_cache_hit, self.attempts = None, False, 0

    def __call__(self, prompt, *, max_output_tokens, turn_index):
        last = None
        for attempt in range(self.retries + 1):
            worst = self.ledger.reserve(self.model, len(prompt), max_output_tokens)  # raises the stop exception
            self.inner.last_usage, self.inner.last_cache_hit = None, False
            self.attempts += 1
            try:
                text = self.inner(prompt, max_output_tokens=max_output_tokens, turn_index=turn_index)
            except Exception as exc:  # noqa: BLE001
                self.ledger.settle(worst, self.model, None, False)  # charged at the worst case
                if type(exc).__name__ in self.NO_RETRY or attempt == self.retries:
                    raise
                last = exc
                time.sleep(self.backoff_s * (attempt + 1))
                continue
            self.last_usage, self.last_cache_hit = self.inner.last_usage, bool(self.inner.last_cache_hit)
            self.ledger.settle(worst, self.model, self.last_usage, self.last_cache_hit)
            return text
        raise last  # pragma: no cover


def apply_request_timeout(seconds=CFG.REQUEST_TIMEOUT_S):
    """Live only: default per-request timeout on both provider SDK clients (core.llm builds its clients inside
    _generate).  Never called in mock mode."""
    import anthropic
    import openai

    for mod, name in ((anthropic, "Anthropic"), (openai, "OpenAI")):
        orig = getattr(mod, name)
        if getattr(orig, "_refinement_timeout_set", False):
            continue

        def with_timeout(*a, _orig=orig, **kw):
            kw.setdefault("timeout", seconds)
            return _orig(*a, **kw)

        with_timeout._refinement_timeout_set = True
        setattr(mod, name, with_timeout)


def make_real_client(cp, *, live, cache_path, scope, ledger, retries=CFG.REQUEST_RETRIES):
    """core.base_loop.StudyLLM (system prompt AGENT_SYSTEM, as in the agent runs) behind the ledger.  Gated."""
    require_live(live, "model client")
    if ledger is None:
        raise LiveRefused("a live client needs a cost ledger (--cost-cap-usd)")
    CFG.assert_inside(cache_path)
    inner = StudyLLM(cp["model"], cache_path, True, scope, 0, system=AGENT_SYSTEM)
    return GuardedClient(inner, ledger, retries=retries)


def make_ledger(path, cap_usd, *, live, stop=RuntimeError):
    """Ledger of a live run.  A live run without a positive cap is refused."""
    require_live(live, "cost ledger")
    if not cap_usd or float(cap_usd) <= 0:
        raise LiveRefused("a live run needs a positive --cost-cap-usd")
    return CapLedger(path, cap_usd, stop=stop)


# ----------------------------------------------------------------------------- answerers


def mock_answerer(question, statements, neutral):
    """Mock answerer: the first numbered statement sharing a word (>4 letters) with the question, else neutral."""
    qw = {w.lower().strip(".,?;:()") for w in question.split() if len(w.strip(".,?;:()")) > 4}
    for line in (statements or "").splitlines():
        if line.strip()[:1].isdigit() and qw & {w.lower().strip(".,?;:()") for w in line.split()}:
            return (
                line.strip(),
                {
                    "prompt_tokens": mock_tokens(question + (statements or "")),
                    "completion_tokens": mock_tokens(line),
                    "simulated": True,
                },
                False,
            )
    return (
        neutral,
        {
            "prompt_tokens": mock_tokens(question + (statements or "")),
            "completion_tokens": mock_tokens(neutral),
            "simulated": True,
        },
        False,
    )


def answerer_from_client(client):
    """An answerer built on any client (real, or a mock behind the ledger): ANSWERER_PROMPT."""

    def answer(question, statements, neutral):
        prompt = PB.ANSWERER_PROMPT.format(question=question, statements=statements, neutral=neutral)
        text = client(prompt, max_output_tokens=PB.ANSWERER_MAX_OUTPUT_TOKENS, turn_index=0)
        return (text or "").strip(), client.last_usage, bool(client.last_cache_hit)

    return answer


def make_real_answerer(cp, *, live, cache_path, scope, ledger, model=CFG.ANSWERER_MODEL, retries=CFG.REQUEST_RETRIES):
    """gpt-5-mini through StudyLLM with ANSWERER_SYSTEM / ANSWERER_PROMPT, behind the same ledger (its calls are counted
    separately from the agent's and included in the cost).  Gated."""
    require_live(live, "answerer")
    if ledger is None:
        raise LiveRefused("a live answerer needs a cost ledger (--cost-cap-usd)")
    CFG.assert_inside(cache_path)
    llm = StudyLLM(model, cache_path, True, scope + ":answerer", system=PB.ANSWERER_SYSTEM)
    return answerer_from_client(GuardedClient(llm, ledger, retries=retries))


LEAK_RX = re.compile(
    r"gold_result_rows|contrast_sql|acceptable_choices|decision_id|"
    r"(?:beaver|spider2|bird):[\w]+:(?:d\d+|new\d+|auto_i\d+_\d+|rev\d+_i\d+_\d+)"
)  # annotation field names and decision ids must never reach the model


class AnswerTool:
    """EDQ: an answerer sees only the question and the knowledge statements."""

    kind = "answerer"

    def __init__(self, answerer, statements, neutral, leak_rx=LEAK_RX):
        self.answerer, self.statements, self.neutral, self.leak_rx = answerer, statements, neutral, leak_rx
        self.log = []

    def invoke(self, question):
        try:
            text, usage, hit = self.answerer(question, self.statements, self.neutral)
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ in ("BudgetStop", "LiveRefused", "CacheMiss"):
                raise
            self.log.append(
                {
                    "question": question,
                    "answer": None,
                    "gate": "error",
                    "usage": None,
                    "error": f"{type(exc).__name__}: {exc}"[:200],
                }
            )
            return ToolResult(
                output=None, error=f"answerer failed: {type(exc).__name__}: {exc}"[:200], meta={"gate": "error"}
            )
        gate, out = "answered", text
        if not text or self.neutral in text:
            gate, out = "neutral", self.neutral
        elif self.leak_rx is not None and self.leak_rx.search(text):
            gate, out = "leak_filtered", self.neutral
        rec = {
            "question": question,
            "answer": out,
            "gate": gate,
            "answerer_raw_text": text,
            "usage": usage,
            "cache_hit": hit,
        }
        self.log.append(rec)
        return ToolResult(
            output=out,
            meta={
                "gate": gate,
                "matched": gate == "answered",
                "pid": None,
                "candidate_pids": [],
                "match_rule": "answerer",
                "raw_payload": {
                    "output": out,
                    "error": None,
                    "mapper_calls": [{"model": "answerer", "usage": usage, "cache_hit": hit, "response_text": text}],
                    "answerer_raw_text": text,
                },
            },
        )


class PlaceboTool:
    """EDN: every question gets the neutral reply; no answerer call."""

    kind = "placebo"

    def __init__(self, neutral):
        self.neutral = neutral
        self.log = []

    def invoke(self, question):
        self.log.append({"question": question, "answer": self.neutral, "gate": "placebo_neutral", "usage": None})
        return ToolResult(
            output=self.neutral,
            meta={
                "gate": "placebo_neutral",
                "matched": False,
                "pid": None,
                "candidate_pids": [],
                "match_rule": "placebo_no_matcher",
                "raw_payload": {"output": self.neutral, "error": None, "mapper_calls": []},
            },
        )
