"""Simulated user behind ASK.

One endpoint per decision of each question that has a Specified input:
  point  = the decision question (what the matcher compares the agent's ASK against)
  answer = the decision's ask_answer in data/ask_answers.jsonl.gz (null: nothing a user could say)
Questions without a Specified input have no endpoint, so every ASK on them gets the neutral reply.
Alternatives, target choices and gold SQL are never read into an endpoint.

The mapper call is that of core.tools.AskTool (same prompt, one YES/NO per decision of the
question, always over all decisions). SpecifiedAskTool decides the reply from the YES set; see its
docstring.
"""

from __future__ import annotations

import hashlib
import json
import re

from core.tools import AskTool, ToolResult

DEFAULT_FILE_LABEL = "ask-answers-v1"
FAMILIES = {
    "Answer Specification": ("Entity", "Scope", "Calculation", "Output"),
    "Data Grounding": ("Column", "Value", "Format", "Linkage"),
}
SCOPES = ("all", "answer-spec", "has-text")
REPLY_KINDS = (
    "answered",
    "answered_two",
    "no_text_available",
    "out_of_scope_storage",
    "too_broad",
    "no_match",
    "mapper_error",
)
# Fixed texts, distinct from each other and from the neutral "I'm not sure" reply.
STORAGE_REPLY = "I don't know how the data is stored. Please check the database for that."
TOO_BROAD_REPLY = "That covers several points. Please ask about one specific point."
SCOPE_RULES = {
    "all": (
        "pool = YES Answer Specification decisions plus other YES decisions with text; |pool|=1 -> answered "
        "(no_text_available if its ask_answer is null); |pool|>=2 -> too_broad; "
        "|pool|=0 and some YES -> out_of_scope_storage; no YES -> no_match"
    ),
    "answer-spec": (
        "pool = YES Answer Specification decisions; |pool|=1 -> answered, or no_text_available if its "
        "ask_answer is null (Data Grounding YES are "
        "ignored, nothing appended); |pool|>=2 -> too_broad; |pool|=0 and some Data Grounding YES -> "
        "out_of_scope_storage; no YES -> no_match"
    ),
    # 2026-11-12, for ask-answers-v2 (reviewed business-rule answers on Data Grounding decisions). The pool
    # is the same as under 'all'; the separate name marks runs whose answer file has such text.
    "has-text": (
        "pool = YES Answer Specification decisions (with or without text) plus YES decisions of any "
        "other family whose ask_answer is non-null; |pool|=1 -> answered (no_text_available if its "
        "ask_answer is null); |pool|>=2 -> too_broad; |pool|=0 and some YES (Data Grounding without "
        "text) -> out_of_scope_storage; no YES -> no_match"
    ),
}
CAP_RULE = "at most one ask_answer per ASK; never several statements, never an arbitrary pick"
# Matching options (2026-11-12 comparison). The first value of each is the current behaviour.
MIXED_RULES = ("statement", "storage_first")
MATCHERS = ("loose", "strict", "split")  # split: loose for Data Grounding, strict for Answer Specification
MATCHER_INPUTS = ("question", "question+answer")
MIXED_RULE_TEXT = {
    "statement": "a YES outside the pool (e.g. Data Grounding) is ignored when the pool has one decision",
    "storage_first": "any YES outside the pool (e.g. Data Grounding) -> storage reply, before the pool is used",
}
ANSWER_LINE = "\nWhat the user would say about this point: {answer}"
STRICT_SYSTEM = "You judge whether answering a question requires exactly one stated point. Answer YES or NO."
STRICT_PROMPT = """\
A user asked a data team this question:

USER QUESTION:
{question}

The user can clarify one specific point about this request:

POINT:
{point}

The analyst has now asked the user:

ANALYST QUESTION:
{asked}

Answer YES only if what the user would say about this POINT directly answers the ANALYST QUESTION,
i.e. the analyst is asking for exactly this point. Answer NO if the analyst asks about something
else, asks about where or how data is stored when the point is not about that, asks a much broader
question, or the point is merely related.

Answer with one word: YES or NO.
"""


# Reply rules (2026-11-12 redesign). 'pool' = the per-decision rule above (default, unchanged).
RULES = ("pool", "select", "select_two", "single_call")
RULE_TEXT = {
    "pool": "per-decision YES/NO; exactly one pool YES -> answer; >=2 -> too_broad",
    "select": "per-decision YES/NO; if >=2 pool YES, one selector call over those points: ONE -> answer, "
    "MULTIPLE -> too_broad, NONE -> no_match",
    "select_two": "as select, but MULTIPLE naming exactly two pool points -> both answers (answered_two)",
    "single_call": "one selector call over ALL decisions of the item (family not shown): ONE -> scope rule on "
    "that decision (Answer Specification with text -> answer, no text -> no_text_available, "
    "Data Grounding -> storage reply); MULTIPLE -> storage reply if all named are Data Grounding, "
    "else too_broad; NONE -> no_match",
}
SELECT_SYSTEM = "You decide which listed point a clarification question is about. Follow the reply format exactly."
SELECT_PROMPT = """\
A user asked a data team this question:

USER QUESTION:
{question}

The analyst has now asked the user:

ANALYST QUESTION:
{asked}

The user can clarify these points:
{points}

Which ONE of these points is the analyst asking about? Reply with exactly one line:
ONE: <number>
MULTIPLE: <numbers separated by commas>   (only if the analyst genuinely asks about several of them)
NONE   (if the analyst asks about none of them)
"""


def parse_selection(text, n):
    """('one', [i]) | ('multiple', [i, ...]) | ('none', []) with 0-based indexes; unparsable -> none."""
    t = (text or "").strip().upper()
    m = re.search(r"\bONE\s*:?\s*(\d+)", t)
    if m and 1 <= int(m.group(1)) <= n:
        return "one", [int(m.group(1)) - 1]
    m = re.search(r"\bMULTIPLE\s*:?\s*([\d,\s]+)", t)
    if m:
        idx = sorted({int(x) - 1 for x in re.findall(r"\d+", m.group(1)) if 1 <= int(x) <= n})
        if len(idx) == 1:
            return "one", idx
        if idx:
            return "multiple", idx
    return "none", []


def make_selector(model, cache_path, allow_api, config_sha):
    """Selector call for rules select / select_two / single_call (cached StudyLLM, gpt-5-mini by default)."""
    import time
    from core import base_loop as study_v2

    llm = study_v2.StudyLLM(model, cache_path, allow_api, config_sha + ":clarification-selector", system=SELECT_SYSTEM)

    def select(prompt):
        start = time.monotonic()
        select.last_call = {
            "model": model,
            "role": "selector",
            "prompt": prompt,
            "prompt_sha256": study_v2.digest(prompt),
            "requested_max_output_tokens": 2048,
            "sdk_max_retries": 0,
        }
        try:
            text = llm(prompt, max_output_tokens=2048, turn_index=0)
            select.last_call.update(response_text=text, usage=llm.last_usage, cache_hit=llm.last_cache_hit)
            return text
        except Exception as exc:
            select.last_call.update(error=f"{type(exc).__name__}: {str(exc)[:300]}", usage=None)
            raise
        finally:
            select.last_call["latency_ms"] = round((time.monotonic() - start) * 1000, 3)

    select.last_call = None
    return select


def matcher_prompt(matcher):
    """(system, template) of a matcher setting; loose is core.tools.ON_TOPIC_PROMPT unchanged."""
    from core.tools import ON_TOPIC_PROMPT, ON_TOPIC_SYSTEM

    if matcher == "split":
        loose, strict = matcher_prompt("loose"), matcher_prompt("strict")
        return loose[0] + "\n" + strict[0], loose[1] + "\n" + strict[1]
    if matcher == "loose":
        return ON_TOPIC_SYSTEM, ON_TOPIC_PROMPT
    if matcher == "strict":
        return STRICT_SYSTEM, STRICT_PROMPT
    raise ValueError("unknown matcher: " + repr(matcher))


def make_judge(matcher, model, cache_path, allow_api, config_sha):
    """Mapper for a matcher setting. loose = study_v2.make_study_judge (identical calls and cache key)."""
    from core import base_loop as study_v2

    if matcher == "split":
        return split_judge(
            make_judge("loose", model, cache_path, allow_api, config_sha),
            make_judge("strict", model, cache_path, allow_api, config_sha),
        )
    if matcher == "loose":
        return study_v2.make_study_judge(model, cache_path, allow_api, config_sha)
    system, template = matcher_prompt(matcher)
    llm = study_v2.StudyLLM(
        model, cache_path, allow_api, config_sha + ":clarification-mapper:" + matcher, system=system
    )

    def judge(question, point, asked):
        import time

        prompt = template.format(question=question, point=point, asked=asked)
        start = time.monotonic()
        judge.last_call = {
            "model": model,
            "matcher": matcher,
            "prompt": prompt,
            "prompt_sha256": study_v2.digest(prompt),
            "requested_max_output_tokens": 2048,
            "sdk_max_retries": 0,
        }
        try:
            answer = llm(prompt, max_output_tokens=2048, turn_index=0)
            judge.last_call.update(response_text=answer, usage=llm.last_usage, cache_hit=llm.last_cache_hit)
            return (answer or "").strip().upper().startswith("YES")
        except Exception as exc:
            judge.last_call.update(error=f"{type(exc).__name__}: {str(exc)[:300]}", usage=None)
            raise
        finally:
            judge.last_call["latency_ms"] = round((time.monotonic() - start) * 1000, 3)

    judge.last_call = None
    return judge


def split_judge(loose, strict):
    """Family-dispatching mapper: Data Grounding decisions are judged with the loose prompt (a storage
    question is recognised generously), Answer Specification decisions with the strict one."""

    def judge(question, point, asked, family="Answer Specification"):
        j = loose if family == "Data Grounding" else strict
        try:
            return j(question, point, asked)
        finally:
            judge.last_call = j.last_call

    judge.last_call = None
    judge.by_family = True
    return judge


def matching_info(mixed, matcher, matcher_input):
    """Config block for the matching options (recorded only with --ask-answers specified)."""
    system, template = matcher_prompt(matcher)
    if mixed not in MIXED_RULES or matcher_input not in MATCHER_INPUTS:
        raise ValueError("unknown matching option")
    return {
        "mixed_rule": mixed,
        "mixed_rule_text": MIXED_RULE_TEXT[mixed],
        "matcher": matcher,
        "matcher_prompt_sha256": hashlib.sha256((system + "\n" + template).encode()).hexdigest(),
        "matcher_input": matcher_input,
        "matcher_input_text": (
            "decision question"
            if matcher_input == "question"
            else "decision question + ask_answer (matcher only; none for a null ask_answer)"
        ),
    }


def build_endpoints(dataset):
    """item -> [endpoint] for every question that has a Specified input; the points are its decisions in
    annotation order, each answered with its ``ask_answer`` (null: the user has nothing to say on it).
    Questions without a Specified input get no endpoint, so every ASK on them gets the neutral reply."""
    from runner import inputs as IN

    decisions, answers = IN.decisions(dataset), IN.ask_answers()
    endpoints = {}
    for item in IN.specified_prompts(dataset):
        eps = []
        for d in decisions[item]["decisions"]:
            if d["family"] not in FAMILIES or d["type"] not in FAMILIES[d["family"]]:
                raise ValueError("Unknown decision family/type: " + d["decision_id"])
            row = answers.get(d["decision_id"])
            if row is None:
                raise ValueError("ask_answers.jsonl.gz has no row for " + d["decision_id"])
            eps.append(
                {
                    "item": item,
                    "pid": d["decision_id"],
                    "point": d["question"],
                    "answer": row["ask_answer"],
                    "family": d["family"],
                    "type": d["type"],
                    "answer_source": "ask_answers.jsonl.gz",
                    "answer_status": None,
                }
            )
        endpoints[item] = eps
    return endpoints


def scope_info(scope):
    """Config block for --ask-scope (recorded only with --ask-answers specified)."""
    if scope not in SCOPES:
        raise ValueError("unknown ask scope: " + repr(scope))
    families = {
        "all": ["Answer Specification", "Data Grounding"],
        "answer-spec": ["Answer Specification"],
        "has-text": ["Answer Specification", "Data Grounding (only with a non-null ask_answer)"],
    }
    return {
        "scope": scope,
        "answerable_families": families[scope],
        "storage_reply": STORAGE_REPLY,
        "too_broad_reply": TOO_BROAD_REPLY,
        "rule": SCOPE_RULES[scope],
    }


class SpecifiedAskTool(AskTool):
    """AskTool over the specified answer set, with reply_kind and the --ask-scope filter.

    The mapper is called exactly as in AskTool: one YES/NO verdict per decision of the item, always
    over ALL decisions (Data Grounding included, so a storage question is recognised as one).
    Then, with pool = the YES decisions that may be answered (answer-spec: Answer Specification
    decisions, with or without text; all: also any other decision that has text):

      |pool| = 1                        -> that ask_answer               reply_kind answered
      |pool| = 1 but ask_answer null    -> neutral reply                 reply_kind no_text_available
      |pool| >= 2                       -> TOO_BROAD_REPLY               reply_kind too_broad
      |pool| = 0, some other YES        -> STORAGE_REPLY                 reply_kind out_of_scope_storage
      no YES (or no endpoint at all)    -> neutral "I'm not sure" reply  reply_kind no_match

    YES decisions outside the pool never add text to an answered reply. Options (first = default):
    mixed         statement | storage_first (any YES outside the pool -> storage reply first)
    matcher       loose (tools.ON_TOPIC_PROMPT) | strict (STRICT_PROMPT) | split (loose for Data Grounding,
                  strict for Answer Specification); the judge is built by make_judge
    matcher_input question | question+answer (POINT also shows the ask_answer; mapper only)
    """

    def __init__(
        self,
        endpoints,
        budget,
        cache=None,
        judge=None,
        neutral_refusal=None,
        question="",
        item="",
        gate_model="constant-true",
        scope="answer-spec",
        label=DEFAULT_FILE_LABEL,
        mixed="statement",
        matcher="loose",
        matcher_input="question",
        rule="pool",
        selector=None,
    ):
        super().__init__(
            endpoints,
            budget,
            cache,
            judge=judge,
            neutral_refusal=neutral_refusal,
            question=question,
            item=item,
            gate_model=gate_model,
        )
        if (
            scope not in SCOPES
            or mixed not in MIXED_RULES
            or matcher not in MATCHERS
            or matcher_input not in MATCHER_INPUTS
        ):
            raise ValueError("unknown ask scope or matching option")
        self.scope, self.label = scope, label
        self.mixed, self.matcher, self.matcher_input = mixed, matcher, matcher_input
        if rule not in RULES or (rule != "pool" and selector is None):
            raise ValueError("unknown ask rule, or a selector is missing for rule " + repr(rule))
        self.rule, self.selector = rule, selector

    def selection_prompt(self, tool_input, eps):
        points = "\n".join(f"{i}. " + self.point_text(ep).replace("\n", " ") for i, ep in enumerate(eps, 1))
        return SELECT_PROMPT.format(question=self.question, asked=tool_input, points=points)

    def point_text(self, ep):
        """What the mapper sees as POINT. The agent never sees it."""
        if self.matcher_input == "question+answer" and ep["answer"] is not None:
            return ep["point"] + ANSWER_LINE.format(answer=ep["answer"])
        return ep["point"]

    def answerable(self, ep):
        """In the pool: every Answer Specification decision (with or without text) and, under scope
        all or has-text, any other decision that has text."""
        if ep["family"] == "Answer Specification":
            return True
        return self.scope in ("all", "has-text") and ep["answer"] is not None

    def cache_input(self, tool_input):
        identity = json.dumps(
            [
                {"pid": ep["pid"], "point": ep["point"], "answer": ep["answer"], "family": ep["family"]}
                for ep in self.endpoints
            ],
            sort_keys=True,
            ensure_ascii=False,
        )
        return (
            f"{self.item}|{self.label}|scope={self.scope}|mixed={self.mixed}|matcher={self.matcher}|"
            f"input={self.matcher_input}|rule={self.rule}|gate={self.gate_model}|"
            f"{hashlib.sha256(identity.encode()).hexdigest()[:16]}|{tool_input}"
        )

    def _invoke(self, tool_input):
        mapper_calls, matches = [], []

        def finish(output, kind, meta, error=None):
            meta = dict(
                meta,
                reply_kind=kind,
                ask_answers=self.label,
                ask_scope=self.scope,
                match_rule=SCOPE_RULES[self.scope],
                mixed_rule=self.mixed,
                matcher=self.matcher,
                matcher_input=self.matcher_input,
                ask_rule=self.rule,
            )
            result = ToolResult(output=output, error=error, meta=meta)
            if self.capture_raw:
                result.meta["raw_payload"] = {"output": output, "error": error, "mapper_calls": mapper_calls}
                result.meta["mapper_accounting"] = "environment implementation, separate from agent generation budget"
            return result

        def answer_one(ep, base, extra=None):
            meta = dict(base, **(extra or {}))
            if ep["answer"] is None:
                return finish(
                    self.neutral_refusal,
                    "no_text_available",
                    dict(
                        meta,
                        gate="no_text",
                        matched=True,
                        pid=ep["pid"],
                        decision_type=ep["type"],
                        decision_family=ep["family"],
                        answer_source=ep["answer_source"],
                        answer_status=ep.get("answer_status"),
                    ),
                )
            return finish(
                ep["answer"],
                "answered",
                dict(
                    meta,
                    gate="matched",
                    matched=True,
                    pid=ep["pid"],
                    endpoint_item=ep["item"],
                    covered_pids=[ep["pid"]],
                    decision_type=ep["type"],
                    decision_family=ep["family"],
                    answer_source=ep["answer_source"],
                ),
            )

        def selection(eps):
            text = self.selector(self.selection_prompt(tool_input, eps))
            if self.capture_raw and getattr(self.selector, "last_call", None):
                mapper_calls.append(dict(self.selector.last_call))
            verdict, idx = parse_selection(text, len(eps))
            return verdict, [eps[i] for i in idx]

        if self.rule == "single_call":
            if not self.endpoints:
                return finish(
                    self.neutral_refusal,
                    "no_match",
                    {"gate": "unmatched", "matched": False, "pid": None, "candidate_pids": [], "unnecessary_ask": True},
                )
            try:
                verdict, chosen = selection(self.endpoints)
            except Exception as exc:
                return finish(
                    None,
                    "mapper_error",
                    {"gate": "error"},
                    error=f"ask selector failed: {type(exc).__name__}: {exc}"[:200],
                )
            base = {
                "candidate_pids": [ep["pid"] for ep in chosen],
                "selector_verdict": verdict,
                "storage_pids": [ep["pid"] for ep in chosen if ep["family"] == "Data Grounding"],
            }
            if verdict == "one":
                ep = chosen[0]
                if self.answerable(ep):
                    return answer_one(ep, base)
                return finish(
                    STORAGE_REPLY, "out_of_scope_storage", dict(base, gate="out_of_scope", matched=False, pid=None)
                )
            if verdict == "multiple":
                if not any(self.answerable(ep) for ep in chosen):
                    return finish(
                        STORAGE_REPLY, "out_of_scope_storage", dict(base, gate="out_of_scope", matched=False, pid=None)
                    )
                return finish(TOO_BROAD_REPLY, "too_broad", dict(base, gate="too_broad", matched=False, pid=None))
            return finish(
                self.neutral_refusal,
                "no_match",
                dict(base, gate="unmatched", matched=False, pid=None, unnecessary_ask=True),
            )
        for ep in self.endpoints:
            try:
                if getattr(self.judge, "by_family", False):
                    on_topic = bool(self.judge(self.question, self.point_text(ep), tool_input, family=ep["family"]))
                else:
                    on_topic = bool(self.judge(self.question, self.point_text(ep), tool_input))
            except Exception as exc:
                if self.capture_raw and getattr(self.judge, "last_call", None):
                    mapper_calls.append(dict(self.judge.last_call))
                return finish(
                    None, "mapper_error", {"gate": "error"}, error=f"ask gate failed: {type(exc).__name__}: {exc}"[:200]
                )
            if self.capture_raw and getattr(self.judge, "last_call", None):
                mapper_calls.append(dict(self.judge.last_call))
            if on_topic:
                matches.append(ep)
        pool = [ep for ep in matches if self.answerable(ep)]
        base = {
            "candidate_pids": [ep["pid"] for ep in matches],
            "storage_pids": [ep["pid"] for ep in matches if ep["family"] == "Data Grounding"],
            "pool_pids": [ep["pid"] for ep in pool],
        }
        if self.mixed == "storage_first" and len(pool) < len(matches):
            return finish(
                STORAGE_REPLY, "out_of_scope_storage", dict(base, gate="out_of_scope", matched=False, pid=None)
            )
        if len(pool) == 1 and pool[0]["answer"] is None:
            ep = pool[0]
            return finish(
                self.neutral_refusal,
                "no_text_available",
                dict(
                    base,
                    gate="no_text",
                    matched=True,
                    pid=ep["pid"],
                    decision_type=ep["type"],
                    decision_family=ep["family"],
                    answer_source=ep["answer_source"],
                    answer_status=ep.get("answer_status"),
                ),
            )
        if len(pool) == 1:
            ep = pool[0]
            return finish(
                ep["answer"],
                "answered",
                dict(
                    base,
                    gate="matched",
                    matched=True,
                    pid=ep["pid"],
                    endpoint_item=ep["item"],
                    covered_pids=[ep["pid"]],
                    decision_type=ep["type"],
                    decision_family=ep["family"],
                    answer_source=ep["answer_source"],
                ),
            )
        if len(pool) >= 2 and self.rule in ("select", "select_two"):
            try:
                verdict, chosen = selection(pool)
            except Exception as exc:
                return finish(
                    None,
                    "mapper_error",
                    {"gate": "error"},
                    error=f"ask selector failed: {type(exc).__name__}: {exc}"[:200],
                )
            sel = {"selector_verdict": verdict, "selected_pids": [ep["pid"] for ep in chosen]}
            if verdict == "one":
                return answer_one(chosen[0], base, sel)
            if verdict == "multiple" and self.rule == "select_two" and len(chosen) == 2:
                texts = [ep for ep in chosen if ep["answer"] is not None]
                if len(texts) == 2:
                    return finish(
                        texts[0]["answer"] + "\n" + texts[1]["answer"],
                        "answered_two",
                        dict(
                            base,
                            **sel,
                            gate="matched_two",
                            matched=True,
                            pid=None,
                            answered_pids=[ep["pid"] for ep in texts],
                        ),
                    )
                if len(texts) == 1:
                    return answer_one(texts[0], base, sel)
                return answer_one(chosen[0], base, sel)
            if verdict == "none":
                return finish(
                    self.neutral_refusal,
                    "no_match",
                    dict(base, **sel, gate="unmatched", matched=False, pid=None, unnecessary_ask=True),
                )
            return finish(TOO_BROAD_REPLY, "too_broad", dict(base, **sel, gate="too_broad", matched=False, pid=None))
        if len(pool) >= 2:
            return finish(TOO_BROAD_REPLY, "too_broad", dict(base, gate="too_broad", matched=False, pid=None))
        if matches:
            return finish(
                STORAGE_REPLY, "out_of_scope_storage", dict(base, gate="out_of_scope", matched=False, pid=None)
            )
        return finish(
            self.neutral_refusal,
            "no_match",
            dict(base, gate="unmatched", matched=False, pid=None, unnecessary_ask=True),
        )
