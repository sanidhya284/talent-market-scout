"""One thin wrapper around the chat model, so retries, the fallback model and test doubles live in one place."""
from __future__ import annotations

import json
import re
import sys
import time
from typing import TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from scout import config

T = TypeVar("T", bound=BaseModel)

_sleep = time.sleep                  # indirection so tests do not really wait
MAX_RATE_LIMIT_WAITS = 4             # how many times one call may wait out a rate limit before giving up
MAX_WAIT_SECONDS = 30


def _rate_limit_wait(text: str) -> float | None:
    """If the error is a rate limit (HTTP 429), return how many seconds to wait, else None.
    Providers say it like 'Please try again in 6.2s' or 'in 1m3.5s'; if they do not, wait a safe default."""
    low = text.lower()
    if "429" not in low and "rate limit" not in low:
        return None
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", low)
    if not m:
        return 5.0
    return int(m.group(1) or 0) * 60 + float(m.group(2)) + 0.5          # NOT capped: the caller decides whether to wait


def _parse_json_reply(text: str, schema: type[BaseModel]):
    """Last-resort parser: pull the JSON object out of a plain-text reply (it may be wrapped in code fences)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    return schema.model_validate(json.loads(text[start:end + 1]))


class LLMRequestTooLarge(RuntimeError):
    """The provider refused the request because it is bigger than the model's limit (HTTP 413).
    Retrying the same request cannot work; the caller should send less."""


class LLMQuotaExceeded(RuntimeError):
    """The model's quota (for example a daily token limit) is used up and the reset is too far away to wait for."""


class LLMOutputError(RuntimeError):
    """The model kept returning output that does not fit the schema (after retries and the fallback model)."""


class LLMClient:
    def __init__(self, model: str, fallback: str | None = None):
        if not model:
            raise ValueError("LLM_MODEL is not set (see .env.example)")
        self.model_name = model
        self.fallback_name = fallback or None
        self._cache: dict[str, object] = {}

    def _model(self, name: str):
        if name not in self._cache:
            self._cache[name] = init_chat_model(name, temperature=0)
        return self._cache[name]

    def structured(self, schema: type[T], messages: list[BaseMessage], retries: int = 2) -> T:
        """Ask for output that fits a Pydantic schema.
        Per model: (1) the provider's structured-output mode, retrying with the error fed back; (2) as a last resort,
        a plain request for JSON that we parse ourselves (works even when a provider's tool/JSON mode misbehaves).
        Rate limits (429) are waited out, not counted as failures. Then the fallback model. Raises LLMOutputError
        if everything fails, and LLMRequestTooLarge at once if the request itself is over the limit (HTTP 413)."""
        names = [self.model_name] + ([self.fallback_name] if self.fallback_name else [])
        last_error: Exception | None = None
        waits = 0
        quota_hit = False
        for name in names:
            out_of_quota = False
            runnable = self._model(name).with_structured_output(schema)
            msgs = list(messages)
            attempt = 0
            while attempt <= retries:
                try:
                    result = runnable.invoke(msgs)
                    if isinstance(result, dict):
                        result = schema.model_validate(result)
                    if result is None:
                        raise ValueError("model returned no structured output")
                    return result
                except Exception as exc:  # validation errors, parse errors, transient provider errors
                    text = str(exc)
                    if config.LLM_DEBUG:
                        print(f"[llm] {name} structured attempt failed: {text[:1500]}", file=sys.stderr)
                    if "413" in text or "request too large" in text.lower():
                        raise LLMRequestTooLarge(text[:300]) from exc
                    wait = _rate_limit_wait(text)
                    if wait is not None and wait > MAX_WAIT_SECONDS:
                        last_error, quota_hit, out_of_quota = exc, True, True      # e.g. daily limit: do not sit and wait
                        break
                    if wait is not None and waits < MAX_RATE_LIMIT_WAITS:
                        waits += 1
                        _sleep(wait)
                        last_error = exc
                        continue                       # a rate limit is not the model's fault: do not use up an attempt
                    last_error = exc
                    attempt += 1
                    msgs = msgs + [HumanMessage(
                        content=f"Your previous answer was rejected: {text[:300]}. "
                                "Return a corrected answer that matches the schema exactly.")]
            if out_of_quota:
                continue                               # this model's quota is gone: go straight to the fallback model
            try:                                       # last resort for this model: plain JSON, parsed by us
                plain = list(messages) + [HumanMessage(content=(
                    "Reply with ONLY a JSON object (no prose, no code fences) that matches this JSON schema:\n"
                    + json.dumps(schema.model_json_schema())))]
                reply = self._model(name).invoke(plain)
                return _parse_json_reply(str(getattr(reply, "content", reply)), schema)
            except Exception as exc:
                if config.LLM_DEBUG:
                    print(f"[llm] {name} plain-JSON attempt failed: {str(exc)[:1500]}", file=sys.stderr)
                last_error = exc
        if quota_hit:
            raise LLMQuotaExceeded(_quota_message(last_error))
        raise LLMOutputError(f"structured output failed after retries and fallback: {last_error}")

    def chat_with_tools(self, tools: list, messages: list[BaseMessage]) -> AIMessage:
        """One model turn with tools bound. The model decides whether to call a tool.
        Short rate limits are waited out; a long one (daily quota) switches to the fallback model, or fails clearly."""
        names = [self.model_name] + ([self.fallback_name] if self.fallback_name else [])
        last_error: Exception | None = None
        for name in names:
            for _ in range(MAX_RATE_LIMIT_WAITS + 1):
                try:
                    return self._model(name).bind_tools(tools).invoke(messages)
                except Exception as exc:
                    wait = _rate_limit_wait(str(exc))
                    if wait is None:
                        raise                                          # not a rate limit: a real error, show it
                    last_error = exc
                    if config.LLM_DEBUG:
                        print(f"[llm] {name} rate limited (wait {wait:.0f}s): {str(exc)[:300]}", file=sys.stderr)
                    if wait > MAX_WAIT_SECONDS:
                        break                                          # try the next model
                    _sleep(wait)
        raise LLMQuotaExceeded(_quota_message(last_error))


def _quota_message(exc: Exception | None) -> str:
    wait = _rate_limit_wait(str(exc)) if exc else None
    when = f" It resets in about {wait / 60:.0f} minute(s)." if wait else ""
    return ("The LLM's rate or daily token limit is used up." + when +
            " Wait, or switch LLM_MODEL / LLM_FALLBACK_MODEL in .env to another model (limits are per model).")


_client: LLMClient | None = None


def get_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient(config.LLM_MODEL, config.LLM_FALLBACK_MODEL)
    return _client


def set_client(client: LLMClient | None) -> None:
    """Swap the client (used by tests to inject a scripted fake)."""
    global _client
    _client = client
