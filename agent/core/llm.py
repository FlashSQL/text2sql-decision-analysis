#!/usr/bin/env python3
"""Cached, concurrent-safe LLM calls.

The cache key is ``sha256(f"{model}|{prompt}")[:24]`` -- identical to the
original monolith, so the existing ``cache/run_lever_cache.json`` replays at $0
and byte-for-byte prompt stability is preserved.

$0 discipline: pass ``allow_api=False`` to guarantee no network call is ever
made -- a cache miss then raises :class:`CacheMiss` instead of spending money.
This is how dry runs are kept free of API calls.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

_cache_lock = threading.Lock()  # serialize same-process cache writes (threads)

DEFAULT_SYSTEM = "You are an expert SQL writer. Return only SQL."


class CacheMiss(Exception):
    """Raised when a prompt is not cached and API calls are disallowed."""

    def __init__(self, key: str, model: str):
        self.key = key
        self.model = model
        super().__init__(f"prompt not in cache (key={key}, model={model}) and allow_api=False")


def cache_key(prompt: str, model: str) -> str:
    """Return the response-cache key for a prompt and model."""
    return hashlib.sha256(f"{model}|{prompt}".encode()).hexdigest()[:24]


# --------------------------------------------------------------- tool calling
#
# A second, strictly separate seam: the same (system, user) prompt, but the
# actions are handed over as provider function schemas instead of being
# described in the prompt text.  Everything here is additive -- ``call_llm``,
# ``cache_key`` and the on-disk cache format of the text path are untouched.
#
# Cache discipline: ``tools_cache_key`` folds a "tools/v1" tag, the digest of
# the tool schemas and the tool_choice into the key, so a tool-mode entry can
# never be confused with (or replay from) a text-mode entry for the same
# (model, prompt), and a run with a different schema or a different forcing
# rule misses rather than silently inheriting the previous one.

TOOLS_CACHE_NAMESPACE = "tools/v1"


def tools_sha(tools: list[dict]) -> str:
    """16-hex digest of a provider-neutral tool schema list."""
    return hashlib.sha256(
        json.dumps(tools, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()[:16]


def tools_cache_key(prompt: str, model: str, tools: list[dict], tool_choice: str) -> str:
    """Return the response-cache key for a tool-calling request."""
    return hashlib.sha256(
        f"{model}|{TOOLS_CACHE_NAMESPACE}|{tools_sha(tools)}|{tool_choice}|" f"{prompt}".encode()
    ).hexdigest()[:24]


def openai_tools(tools: list[dict]) -> list[dict]:
    """Provider-neutral schema list -> OpenAI ``tools=`` payload."""
    return [
        {
            "type": "function",
            "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]},
        }
        for t in tools
    ]


def anthropic_tools(tools: list[dict]) -> list[dict]:
    """Provider-neutral schema list -> Anthropic ``tools=`` payload."""
    return [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]


def openai_tool_choice(tool_choice: str) -> str | dict:
    """``"required"`` (any tool) or a function name (exactly that one)."""
    if tool_choice == "required":
        return "required"
    return {"type": "function", "function": {"name": tool_choice}}


def anthropic_tool_choice(tool_choice: str) -> dict:
    """Map a tool-choice name to the Anthropic API form, with parallel tool use disabled."""
    if tool_choice == "required":
        return {"type": "any", "disable_parallel_tool_use": True}
    return {"type": "tool", "name": tool_choice, "disable_parallel_tool_use": True}


#: Model-id prefixes whose endpoint REJECTS a forcing ``tool_choice``.
#:
#: DeepSeek's V4 line is in thinking mode by default with no documented way to
#: turn it off, and answers both ``tool_choice="required"`` and a named
#: ``{"type": "function", ...}`` with
#: ``400 invalid_request_error: Thinking mode does not support this tool_choice``
#: (measured 2026-09-18 against ``deepseek-v4-pro``; omitting the parameter and
#: ``"auto"`` both succeed and both returned the tool call).  The whole
#: ``deepseek-`` family is listed rather than the one id that was measured: the
#: thinking config is injected provider-wide there, so a guard pinned to a
#: single id silently stops protecting the next model name.
NO_FORCING_TOOL_CHOICE = ("deepseek-",)


def supports_forcing_tool_choice(model: str) -> bool:
    """False when ``model``'s endpoint 400s on a forcing ``tool_choice``."""
    return not model.startswith(NO_FORCING_TOOL_CHOICE)


def _empty_tool_reply(text: str = "") -> dict:
    return {"tool_name": None, "arguments": None, "text": text, "tool_calls": [], "n_tool_calls": 0, "raw": None}


def _tool_reply(calls: list[dict], text: str) -> dict:
    """The structured result every provider is normalised to.

    ``tool_name`` / ``arguments`` are the FIRST call; ``n_tool_calls`` lets the
    caller see that the provider emitted none or several, which the agent loop
    treats as a parse failure exactly like an unparsable text reply.
    """
    if not calls:
        return _empty_tool_reply(text)
    return {
        "tool_name": calls[0]["name"],
        "arguments": calls[0]["arguments"],
        "text": text,
        "tool_calls": calls,
        "n_tool_calls": len(calls),
        "raw": calls[0],
    }


def _usage_raw(u):
    """Best-effort JSON-able copy of a provider usage object; never raises."""
    if u is None:
        return None
    for attempt in (lambda: u.model_dump(), lambda: dict(u), lambda: vars(u)):
        try:
            return json.loads(json.dumps(attempt(), default=str))
        except Exception:
            continue
    return None


def _usage_anthropic(resp) -> dict:
    """Normalised usage for an Anthropic Messages response.

    Anthropic bills extended-thinking tokens inside ``output_tokens`` and does
    not report them separately, so ``reasoning_tokens`` is None here rather
    than 0 -- absent, not measured as zero.
    """
    u = getattr(resp, "usage", None)
    raw = _usage_raw(u)
    return {
        "provider": "anthropic",
        "returned_model": getattr(resp, "model", None),
        "response_id": getattr(resp, "id", None),
        "stop_reason": getattr(resp, "stop_reason", None),
        "prompt_tokens": getattr(u, "input_tokens", None),
        "completion_tokens": getattr(u, "output_tokens", None),
        "reasoning_tokens": None,
        "reasoning_tokens_note": "counted inside completion_tokens; the "
        "Anthropic API does not report them separately",
        "cached_prompt_tokens": getattr(u, "cache_read_input_tokens", None),
        "raw": raw,
    }


def _usage_openai(resp) -> dict:
    """Normalised usage for an OpenAI-shaped chat.completions response.

    Covers the OpenAI, DeepSeek and Gemini clients, which all speak this shape;
    fields a given provider omits come back None.
    """
    u = getattr(resp, "usage", None)
    raw = _usage_raw(u)
    details = getattr(u, "completion_tokens_details", None)
    prompt_details = getattr(u, "prompt_tokens_details", None)
    return {
        "provider": "openai_compatible",
        "returned_model": getattr(resp, "model", None),
        "response_id": getattr(resp, "id", None),
        "stop_reason": (resp.choices[0].finish_reason if getattr(resp, "choices", None) else None),
        "prompt_tokens": getattr(u, "prompt_tokens", None),
        "completion_tokens": getattr(u, "completion_tokens", None),
        "reasoning_tokens": getattr(details, "reasoning_tokens", None),
        "cached_prompt_tokens": (
            getattr(prompt_details, "cached_tokens", None)
            if prompt_details is not None
            else getattr(u, "prompt_cache_hit_tokens", None)
        ),
        "raw": raw,
    }


def _generate(
    prompt: str,
    model: str,
    system: str,
    return_usage: bool = False,
    max_output_tokens: int | None = None,
    max_retries: int | None = None,
):
    """Route one uncached generation to the right provider by model prefix.

    Cache key, cache file format and the (system, user) message shape are the
    same for every provider, so a cache written by one backend replays through
    ``call_llm`` untouched.

    ``return_usage=True`` returns ``(text, usage_dict)`` instead of ``text``.
    It changes nothing about the request that is sent -- same model, same
    kwargs, same messages -- so a run that asks for usage is byte-identical on
    the wire to one that does not.  Default False keeps every existing caller's
    return type unchanged.
    """
    if max_output_tokens is not None and max_output_tokens <= 0:
        raise ValueError("max_output_tokens must be positive")
    if model.startswith("claude-"):
        # official SDK, not an OpenAI-compat shim.  No temperature (claude-5
        # family rejects non-default sampling params) and no explicit thinking
        # config (adaptive is the default); thinking blocks have type
        # "thinking", which the text-join below skips.
        import anthropic

        client_options = {} if max_retries is None else {"max_retries": max_retries}
        resp = anthropic.Anthropic(**client_options).messages.create(
            model=model,
            max_tokens=max_output_tokens or 16000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        if resp.stop_reason == "refusal":
            # caller treats an empty completion as a failure
            out = ""
        else:
            out = "".join(b.text for b in resp.content if b.type == "text")
        return (out, _usage_anthropic(resp)) if return_usage else out

    from openai import OpenAI

    if model.startswith("deepseek-"):
        client = OpenAI(
            base_url="https://api.deepseek.com", api_key=os.environ["DEEPSEEK_API_KEY"], timeout=180.0, max_retries=0
        )
        # deepseek-reasoner rejects temperature; every other deepseek model
        # takes temperature=0.  DeepSeek ignores unsupported sampling params
        # silently, so this stays correct as the model line-up changes.
        kw = {} if model == "deepseek-reasoner" else {"temperature": 0}
    elif model.startswith("gemini-"):
        client = OpenAI(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=os.environ["GEMINI_API_KEY"]
        )
        kw = {"temperature": 0}
    else:
        client = OpenAI()
        # gpt-5 family rejects temperature != 1
        kw = {} if model.startswith("gpt-5") else {"temperature": 0}
    if max_output_tokens is not None:
        # First-party completion limits include reasoning tokens. Existing
        # callers retain their original request when no cap is supplied.
        cap_name = "max_tokens" if model.startswith(("deepseek-", "gemini-")) else "max_completion_tokens"
        kw[cap_name] = max_output_tokens
    if max_retries is not None:
        client = client.with_options(max_retries=max_retries)
    resp = client.chat.completions.create(
        model=model, **kw, messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    )
    # deepseek-reasoner puts the chain of thought in a separate
    # ``reasoning_content`` field; ``content`` is the answer alone.
    out = resp.choices[0].message.content
    return (out, _usage_openai(resp)) if return_usage else out


def _generate_tools(
    prompt: str, model: str, system: str, tools: list[dict], tool_choice: str, return_usage: bool = False
):
    """One uncached tool-calling generation, routed exactly like ``_generate``.

    Same client construction, same temperature rules, same (system, user)
    message shape as the text path -- the only additions are ``tools=`` and the
    forcing rule.  Returns the normalised dict of :func:`_tool_reply`.
    """
    if model.startswith("claude-"):
        import anthropic

        resp = anthropic.Anthropic().messages.create(
            model=model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            tools=anthropic_tools(tools),
            tool_choice=anthropic_tool_choice(tool_choice),
        )
        if resp.stop_reason == "refusal":
            out = _empty_tool_reply()
        else:
            calls = [{"name": b.name, "arguments": dict(b.input or {})} for b in resp.content if b.type == "tool_use"]
            text = "".join(b.text for b in resp.content if b.type == "text")
            out = _tool_reply(calls, text)
        return (out, _usage_anthropic(resp)) if return_usage else out

    from openai import OpenAI

    if model.startswith("deepseek-"):
        client = OpenAI(
            base_url="https://api.deepseek.com", api_key=os.environ["DEEPSEEK_API_KEY"], timeout=180.0, max_retries=0
        )
        kw = {} if model == "deepseek-reasoner" else {"temperature": 0}
    elif model.startswith("gemini-"):
        client = OpenAI(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=os.environ["GEMINI_API_KEY"]
        )
        kw = {"temperature": 0}
    else:
        client = OpenAI()
        kw = {} if model.startswith("gpt-5") else {"temperature": 0}
        # Only the first-party endpoint is known to accept this flag; the
        # OpenAI-compatible shims reject unknown top-level kwargs, and
        # tool_choice already asks for exactly one call.
        kw["parallel_tool_calls"] = False
    # Provider deviation, DeepSeek only: its thinking-mode endpoint 400s on any
    # forcing tool_choice, so the key is left off the request entirely (see
    # NO_FORCING_TOOL_CHOICE).  Every other provider keeps the byte-identical
    # payload -- same kwargs, same order, same values -- it had before.
    choice_kw = {"tool_choice": openai_tool_choice(tool_choice)} if supports_forcing_tool_choice(model) else {}
    resp = client.chat.completions.create(
        model=model,
        **kw,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        tools=openai_tools(tools),
        **choice_kw,
    )
    msg = resp.choices[0].message
    calls = []
    for tc in getattr(msg, "tool_calls", None) or []:
        raw_args = tc.function.arguments or "{}"
        try:
            args = json.loads(raw_args)
        except (json.JSONDecodeError, TypeError):
            # malformed arguments are not a valid call; keep the raw string so
            # the caller can record what came back, and let it count as a
            # parse failure through ``arguments`` being unusable.
            args = None
        calls.append({"name": tc.function.name, "arguments": args, "arguments_raw": raw_args})
    out = _tool_reply(calls, msg.content or "")
    return (out, _usage_openai(resp)) if return_usage else out


def call_llm_tools(
    prompt: str,
    model: str,
    cache_path: str | os.PathLike,
    tools: list[dict],
    tool_choice: str = "required",
    allow_api: bool = True,
    system: str = DEFAULT_SYSTEM,
    return_usage: bool = False,
):
    """``call_llm`` for the tool-calling protocol.

    Returns ``{"tool_name", "arguments", "text", "tool_calls", "n_tool_calls",
    "raw"}``, cached by ``tools_cache_key`` -- i.e. by (model, tool schema
    digest, tool_choice, prompt).  A text-mode cache entry for the same
    (model, prompt) is therefore never reused here, and vice versa.

    The concurrent-safe merge-and-replace write is the same one ``call_llm``
    uses; the two may share a cache file without either seeing the other's keys.
    """
    cache_path = Path(cache_path)
    try:
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    except json.JSONDecodeError:
        cache = {}
    key = tools_cache_key(prompt, model, tools, tool_choice)
    if key in cache:
        return (cache[key], None) if return_usage else cache[key]
    if not allow_api:
        raise CacheMiss(key, model)
    result = _generate_tools(prompt, model, system, tools, tool_choice, return_usage=return_usage)
    out, usage = result if return_usage else (result, None)
    with _cache_lock:
        try:
            latest = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        except Exception:
            latest = {}
        latest.update(cache)
        latest[key] = out
        tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(latest, indent=1))
        tmp.replace(cache_path)
    return (out, usage) if return_usage else out


def call_llm(
    prompt: str,
    model: str,
    cache_path: str | os.PathLike,
    allow_api: bool = True,
    system: str = DEFAULT_SYSTEM,
    return_usage: bool = False,
):
    """Return the model completion for ``prompt``, cached by (model, prompt).

    Concurrent-safe write: merge with the latest on-disk cache and replace
    atomically, so simultaneous writers can only lose each other's newest entry
    (re-spent pennies), never corrupt the file.  This is the verbatim pattern
    from the original harness.

    ``return_usage=True`` returns ``(text, usage_or_None)``; usage is None when
    the completion came from the cache, because the cache stores completions
    only.  The default is False, which returns the bare string exactly as
    before -- no existing caller changes behaviour, and the cache file format
    is untouched either way.
    """
    cache_path = Path(cache_path)
    try:
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    except json.JSONDecodeError:
        cache = {}  # torn read during a concurrent replace -- miss, re-spend
    key = cache_key(prompt, model)
    if key in cache:
        return (cache[key], None) if return_usage else cache[key]
    if not allow_api:
        raise CacheMiss(key, model)
    result = _generate(prompt, model, system, return_usage=return_usage)
    out, usage = result if return_usage else (result, None)
    # concurrent-safe write (parallel per-idx agents AND in-process threads):
    # merge with the latest on-disk cache and replace atomically, so
    # simultaneous writers can only lose each other's newest entry (re-spent
    # pennies), never corrupt the file.  The tmp name carries the thread id --
    # a PID-only name lets 16 ThreadPoolExecutor workers interleave writes into
    # ONE tmp file and replace the cache with garbage (2026-08-05 incident).
    with _cache_lock:
        try:
            latest = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        except Exception:
            latest = {}
        latest.update(cache)
        latest[key] = out
        tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(latest, indent=1))
        tmp.replace(cache_path)
    return (out, usage) if return_usage else out


def is_cached(prompt: str, model: str, cache_path: str | os.PathLike) -> bool:
    """Return True if the response cache file already holds an entry for this prompt and model."""
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return False
    cache = json.loads(cache_path.read_text())
    return cache_key(prompt, model) in cache
