import pytest
from pydantic import BaseModel, ValidationError

from langchain_core.messages import AIMessage

from scout import llm
from scout.llm import LLMClient, LLMOutputError, LLMQuotaExceeded, LLMRequestTooLarge


class Out(BaseModel):
    x: int


class FlakyModel:
    """Fails `fail_times` times, then returns a valid Out."""
    def __init__(self, fail_times, always_fail=False):
        self.fail_times, self.always_fail, self.calls = fail_times, always_fail, 0

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.calls += 1
        if self.always_fail or self.calls <= self.fail_times:
            Out.model_validate({"x": "not a number"})        # raises ValidationError, like malformed output
        return Out(x=1)


def client_with(models):
    c = LLMClient("a:primary", fallback=("a:fallback" if "fallback" in models else None))
    c._cache = {f"a:{k}": v for k, v in models.items()}
    return c


def test_retries_then_succeeds():
    m = FlakyModel(fail_times=2)
    assert client_with({"primary": m}).structured(Out, []) == Out(x=1) and m.calls == 3


def test_falls_back_to_second_model():
    primary, fallback = FlakyModel(0, always_fail=True), FlakyModel(0)
    assert client_with({"primary": primary, "fallback": fallback}).structured(Out, []) == Out(x=1)
    assert primary.calls == 4 and fallback.calls == 1      # 3 structured attempts + 1 plain-JSON last resort


def test_raises_clear_error_when_everything_fails():
    with pytest.raises(LLMOutputError):
        client_with({"primary": FlakyModel(0, always_fail=True)}).structured(Out, [])


class ScriptedModel:
    """structured mode raises the scripted errors in order; plain invoke returns the scripted reply."""
    def __init__(self, errors, plain_reply=None):
        self.errors, self.plain_reply, self.structured_calls, self.plain_calls = list(errors), plain_reply, 0, 0

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        if self.plain_reply is not None and any("ONLY a JSON object" in str(getattr(m, "content", "")) for m in messages[-1:]):
            self.plain_calls += 1
            return AIMessage(content=self.plain_reply)
        self.structured_calls += 1
        if self.errors:
            raise RuntimeError(self.errors.pop(0))
        return Out(x=7)


def test_rate_limit_is_waited_out_and_not_counted_as_a_failure(monkeypatch):
    slept = []
    monkeypatch.setattr(llm, "_sleep", slept.append)
    m = ScriptedModel(["Error code: 429 - Rate limit reached. Please try again in 6.2s."] * 3)
    assert client_with({"primary": m}).structured(Out, [], retries=0) == Out(x=7)       # zero normal retries needed
    assert len(slept) == 3 and all(abs(s - 6.7) < 0.01 for s in slept)


def test_endless_rate_limit_gives_up_with_a_clear_error(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda s: None)
    m = ScriptedModel(["429 rate limit"] * 50)
    with pytest.raises(LLMOutputError):
        client_with({"primary": m}).structured(Out, [])


def test_provider_400_errors_fall_back_to_plain_json():
    m = ScriptedModel(["Error code: 400 - Tool call validation failed"] * 10, plain_reply='Sure:\n```json\n{"x": 2}\n```')
    assert client_with({"primary": m}).structured(Out, []) == Out(x=2) and m.plain_calls == 1


def test_too_large_fails_fast_without_retries():
    m = ScriptedModel(["Error code: 413 - Request too large for model"] * 10)
    with pytest.raises(LLMRequestTooLarge):
        client_with({"primary": m}).structured(Out, [])
    assert m.structured_calls == 1


def test_wait_time_parser():
    assert llm._rate_limit_wait("429 Please try again in 1m3.5s") == 64.0         # raw seconds, not capped
    assert llm._rate_limit_wait("try again in 2.5s. 429") == 3.0
    assert llm._rate_limit_wait("HTTP 400 bad request") is None


DAILY = "Error code: 429 - Rate limit reached ... tokens per day (TPD) ... Please try again in 6m45.2s."


def test_daily_quota_skips_waiting_and_uses_the_fallback_model(monkeypatch):
    slept = []
    monkeypatch.setattr(llm, "_sleep", slept.append)
    primary, fallback = ScriptedModel([DAILY] * 10), ScriptedModel([])
    assert client_with({"primary": primary, "fallback": fallback}).structured(Out, []) == Out(x=7)
    assert slept == [] and primary.structured_calls == 1                      # no waiting, no repeated hammering


def test_daily_quota_on_every_model_gives_a_clear_error(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda s: None)
    with pytest.raises(LLMQuotaExceeded, match="resets in about 7 minute"):
        client_with({"primary": ScriptedModel([DAILY] * 10)}).structured(Out, [])


class ToolModel:
    def __init__(self, errors):
        self.errors, self.calls = list(errors), 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        if self.errors:
            raise RuntimeError(self.errors.pop(0))
        return AIMessage(content="ok")


def test_tool_turn_waits_out_a_short_limit(monkeypatch):
    slept = []
    monkeypatch.setattr(llm, "_sleep", slept.append)
    m = ToolModel(["429 rate limit. try again in 2s"])
    assert client_with({"primary": m}).chat_with_tools([], []).content == "ok" and slept == [2.5]


def test_tool_turn_with_daily_quota_uses_fallback_or_fails_clearly(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda s: None)
    got = client_with({"primary": ToolModel([DAILY]), "fallback": ToolModel([])}).chat_with_tools([], [])
    assert got.content == "ok"
    with pytest.raises(LLMQuotaExceeded):
        client_with({"primary": ToolModel([DAILY])}).chat_with_tools([], [])


def test_tool_turn_real_errors_are_not_swallowed():
    with pytest.raises(RuntimeError, match="boom"):
        client_with({"primary": ToolModel(["boom"])}).chat_with_tools([], [])
