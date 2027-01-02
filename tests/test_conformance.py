"""SDK spans checked against the Gateway-SDK parity spec (tests/conformance/spec_v1.json).

Each scenario (plain, streamed, tool call, denied, provider error, cached tokens) runs through the
SDK's own wrappers for OpenAI, Anthropic and Gemini, with the providers' HTTP mocked, and every
span the SDK exports is checked against the rules that apply. traccia-gateway and traccia-node
check the same rules; each repo lists its own known gaps.

A known gap is listed in the spec file's expected_failures with its bug and story: it is a strict
xfail, so the fix makes this suite fail until the entry is removed.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest.mock
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Tuple

import pytest

import traccia
from traccia import runtime_config, stop_tracing
from traccia.auto import start_tracing
from traccia.governance import pep
from traccia.instrumentation import anthropic as anthropic_instrumentation
from traccia.instrumentation import gemini as gemini_instrumentation
from traccia.instrumentation import openai as openai_instrumentation
from traccia.tracer.span import SpanStatus

openai = pytest.importorskip("openai")
anthropic = pytest.importorskip("anthropic")
try:  # newer provider SDKs use the httpx2 fork
    import httpx2 as httpx  # noqa: E402
except ImportError:
    import httpx  # noqa: E402

SPEC = json.loads((Path(__file__).parent / "conformance" / "spec_v1.json").read_text(encoding="utf-8"))
AGENT_ID = "conformance-bot"
VENDOR = {"openai": "openai", "anthropic": "anthropic", "google": "google_gemini"}
REQUESTED = {"openai": "gpt-4o-mini", "anthropic": "claude-haiku-4-5", "google": "gemini-2.5-flash"}
RAN_MODEL = {"openai": "gpt-4o-mini-2024-07-18", "anthropic": "claude-haiku-4-5-20251001", "google": "gemini-2.5-flash-001"}
TOOL = {"name": "get_weather", "args": {"city": "Paris"}, "result": "sunny"}
ERROR_MESSAGE = "Rate limit reached"
PROVIDERS = ("openai", "anthropic", "google")
SCENARIOS = ("plain", "streamed", "tool_call", "denied", "provider_error", "cached")
SUCCESS = {"plain", "streamed", "tool_call", "cached"}
MESSAGES = [{"role": "user", "content": "hi"}]


def _sse(data: Any, event: str | None = None) -> bytes:
    head = f"event: {event}\n".encode() if event else b""
    return head + b"data: " + (data if isinstance(data, bytes) else json.dumps(data).encode()) + b"\n\n"


# Usage every provider reports: 12 in and 2 out; cached: 100 in, 80 of them cache reads (and for
# Anthropic, which counts them apart, 20 uncached, 80 read and 10 written). Same as the gateway's.


def _openai_answer(scenario: str) -> Tuple[int, Any]:
    usage: Dict[str, Any] = {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}
    message: Dict[str, Any] = {"role": "assistant", "content": "Hello"}
    if scenario == "cached":
        usage = {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102,
                 "prompt_tokens_details": {"cached_tokens": 80}}
    if scenario == "tool_call":
        message = {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": TOOL["name"], "arguments": json.dumps(TOOL["args"])}}]}
    if scenario == "provider_error":
        return 429, {"error": {"message": ERROR_MESSAGE, "type": "rate_limit_exceeded"}}
    if scenario == "streamed":
        chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": RAN_MODEL["openai"]}
        return 200, [
            _sse({**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}]}),
            _sse({**chunk, "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]}),
            _sse({**chunk, "choices": [], "usage": usage}),
            _sse(b"[DONE]"),
        ]
    return 200, {"id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": RAN_MODEL["openai"],
                 "choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": usage}


def _anthropic_answer(scenario: str) -> Tuple[int, Any]:
    usage: Dict[str, int] = {"input_tokens": 12, "output_tokens": 2}
    content: List[Dict[str, Any]] = [{"type": "text", "text": "Hello"}]
    if scenario == "cached":
        usage = {"input_tokens": 20, "output_tokens": 2, "cache_read_input_tokens": 80,
                 "cache_creation_input_tokens": 10}
    if scenario == "tool_call":
        content = [{"type": "tool_use", "id": "toolu_1", "name": TOOL["name"], "input": TOOL["args"]}]
    if scenario == "provider_error":
        return 429, {"type": "error", "error": {"type": "rate_limit_error", "message": ERROR_MESSAGE}}
    if scenario == "streamed":
        message = {"id": "msg_1", "type": "message", "role": "assistant", "model": RAN_MODEL["anthropic"],
                   "content": [], "stop_reason": None, "stop_sequence": None,
                   "usage": {"input_tokens": 12, "output_tokens": 1}}
        return 200, [
            _sse({"type": "message_start", "message": message}, "message_start"),
            _sse({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                 "content_block_start"),
            _sse({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
                 "content_block_delta"),
            _sse({"type": "content_block_stop", "index": 0}, "content_block_stop"),
            _sse({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                  "usage": {"output_tokens": 2}}, "message_delta"),
            _sse({"type": "message_stop"}, "message_stop"),
        ]
    return 200, {"id": "msg_1", "type": "message", "role": "assistant", "model": RAN_MODEL["anthropic"],
                 "content": content, "stop_reason": "end_turn", "stop_sequence": None, "usage": usage}


class _GeminiRateLimit(Exception):
    """What google-genai raises for a 429: an API error carrying the provider's message."""

    code = 429


def _gemini_answer(scenario: str) -> Any:
    """A google-genai Interaction, the object the SDK's Gemini wrapper reads."""
    usage = SimpleNamespace(total_input_tokens=12, total_output_tokens=2, total_thought_tokens=None,
                            total_cached_tokens=None, total_tool_use_tokens=None, total_tokens=14)
    outputs: List[Any] = []
    text = "Hello"
    if scenario == "cached":
        usage = SimpleNamespace(total_input_tokens=100, total_output_tokens=2, total_thought_tokens=None,
                                total_cached_tokens=80, total_tool_use_tokens=None, total_tokens=102)
    if scenario == "tool_call":
        text = None
        outputs = [SimpleNamespace(type="function_call", id="fc_1", name=TOOL["name"], arguments=TOOL["args"])]
    if scenario == "provider_error":
        raise _GeminiRateLimit(ERROR_MESSAGE)
    interaction = SimpleNamespace(id="interaction-1", model=RAN_MODEL["google"], status="completed",
                                  output_text=text, outputs=outputs, usage=usage, agent=None)
    if scenario == "streamed":
        return iter([SimpleNamespace(event_type="interaction.complete", interaction=interaction)])
    return interaction


class _Capture:
    def __init__(self) -> None:
        self.spans: List[Any] = []

    def export(self, spans: Any) -> bool:
        self.spans.extend(spans)
        return True

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:  # noqa: ARG002
        return True


@traccia.observe(name=TOOL["name"], as_type="tool")
def get_weather(city: str) -> str:  # noqa: ARG001
    return TOOL["result"]


def _http_client(answer: Tuple[int, Any]) -> httpx.Client:
    status, body = answer

    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(body, list):
            return httpx.Response(status, headers={"content-type": "text/event-stream"}, content=b"".join(body))
        return httpx.Response(status, json=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


def _call_openai(scenario: str) -> Any:
    client = openai.OpenAI(api_key="fixture-key", max_retries=0, http_client=_http_client(_openai_answer(scenario)))
    kwargs: Dict[str, Any] = {"model": REQUESTED["openai"], "messages": MESSAGES}
    if scenario == "streamed":
        kwargs.update(stream=True, stream_options={"include_usage": True})
        return list(client.chat.completions.create(**kwargs))
    return client.chat.completions.create(**kwargs)


def _call_anthropic(scenario: str) -> Any:
    client = anthropic.Anthropic(api_key="fixture-key", max_retries=0,
                                 http_client=_http_client(_anthropic_answer(scenario)))
    kwargs: Dict[str, Any] = {"model": REQUESTED["anthropic"], "max_tokens": 64, "messages": MESSAGES}
    if scenario == "streamed":
        return list(client.messages.create(stream=True, **kwargs))
    return client.messages.create(**kwargs)


class _Interactions:
    """Stands in for google-genai's Interactions resource; its create is wrapped below."""

    def __init__(self, scenario: str) -> None:
        self.scenario = scenario

    def create(self, **kwargs: Any) -> Any:  # noqa: ARG002
        return _gemini_answer(self.scenario)


_Interactions.create = gemini_instrumentation._build_sync_wrapper(_Interactions.create)


def _call_google(scenario: str) -> Any:
    kwargs: Dict[str, Any] = {"model": REQUESTED["google"], "input": "hi"}
    if scenario == "streamed":
        return list(_Interactions(scenario).create(stream=True, **kwargs))
    return _Interactions(scenario).create(**kwargs)


CALLS: Dict[str, Callable[[str], Any]] = {"openai": _call_openai, "anthropic": _call_anthropic, "google": _call_google}


def _deny(*args: Any, **kwargs: Any) -> Any:
    """The policy check's answer to a hard deny, raised as check_policy raises it."""
    decision = {"id": "dec-1", "effect": "deny", "would_have": False, "reasons": ["over budget"], "policy_ids": ["p1"]}
    raise pep._enrich_blocked(pep._blocked_error(decision), decision)


def run_scenario(provider: str, scenario: str) -> List[Any]:
    """Make one call through the SDK, as an app would, and return every span it exported."""
    from anthropic.resources.messages import AsyncMessages, Messages
    from openai.resources.chat.completions import AsyncCompletions, Completions
    from openai.resources.responses import AsyncResponses, Responses

    capture = _Capture()
    with tempfile.TemporaryDirectory() as home, unittest.mock.patch.dict(
        os.environ, {"HOME": home, "USERPROFILE": home}, clear=False
    ), pytest.MonkeyPatch.context() as mp:
        for key in [k for k in os.environ if k.startswith(("TRACCIA_", "AGENT_DASHBOARD_"))]:
            mp.delenv(key)
        # Every method patch_openai / patch_anthropic wraps is put back afterwards.
        for cls in (Completions, AsyncCompletions, Responses, AsyncResponses, Messages, AsyncMessages):
            mp.setattr(cls, "create", cls.create)
        mp.setattr(openai_instrumentation, "_patched", False)
        mp.setattr(openai_instrumentation, "_responses_patched", False)
        mp.setattr(anthropic_instrumentation, "_patched", False)
        start_tracing(exporter=capture, enable_patching=False, enable_metrics=False, load_env=False,
                      agent_id=AGENT_ID)
        try:
            assert openai_instrumentation.patch_openai() and anthropic_instrumentation.patch_anthropic()
            if scenario == "denied":
                mp.setattr(runtime_config, "pep_enabled", lambda: True)
                mp.setattr(pep, "check_policy", _deny)
            try:
                result = CALLS[provider](scenario)
            except pep.AgentBlockedError:
                assert scenario == "denied", "blocked without a deny"
            except (openai.APIStatusError, anthropic.APIStatusError, _GeminiRateLimit):
                assert scenario == "provider_error", "provider error outside its scenario"
            else:
                assert scenario not in ("denied", "provider_error"), f"{scenario} call succeeded: {result!r}"
                if scenario == "tool_call":
                    get_weather(**TOOL["args"])
        finally:
            stop_tracing()  # exports what is queued
    return capture.spans


def attrs(span: Any) -> Dict[str, Any]:
    return dict(span.attributes or {})


def llm_span(spans: List[Any]) -> Any:
    found = [s for s in spans if "llm.vendor" in attrs(s)]
    assert found, f"no LLM span was exported: {[s.name for s in spans]}"
    return found[0]


# --- rules: each takes (provider, scenario, spans) and asserts ----------------------------------


def rule_span_type(provider, scenario, spans):
    assert attrs(llm_span(spans)).get("span.type") == "llm"


def rule_vendor(provider, scenario, spans):
    assert attrs(llm_span(spans)).get("llm.vendor") == VENDOR[provider]


def rule_model(provider, scenario, spans):
    a = attrs(llm_span(spans))
    assert a.get("llm.model") == RAN_MODEL[provider]
    assert a.get("llm.request.model") == REQUESTED[provider]


def rule_agent_id(provider, scenario, spans):
    assert attrs(llm_span(spans)).get("agent.id") == AGENT_ID


def rule_usage(provider, scenario, spans):
    a = attrs(llm_span(spans))
    for key in ("llm.usage.prompt_tokens", "llm.usage.completion_tokens", "llm.usage.total_tokens"):
        assert isinstance(a.get(key), int), key


def rule_total_tokens(provider, scenario, spans):
    a = attrs(llm_span(spans))
    parts = ("prompt_tokens", "completion_tokens", "cache_read_tokens", "cache_write_tokens")
    assert a.get("llm.usage.total_tokens") == sum(a.get(f"llm.usage.{p}", 0) for p in parts)


def rule_cache_tokens(provider, scenario, spans):
    a = attrs(llm_span(spans))
    assert a.get("llm.usage.prompt_tokens") == 20
    assert a.get("llm.usage.cache_read_tokens") == 80
    assert a.get("llm.usage.cache_write_tokens") == (10 if provider == "anthropic" else None)


def rule_error(provider, scenario, spans):
    span = llm_span(spans)
    a = attrs(span)
    assert span.status == SpanStatus.ERROR
    assert a.get("error.type")
    assert ERROR_MESSAGE in str(a.get("error.message"))


def rule_denied(provider, scenario, spans):
    span = llm_span(spans)
    assert span.status == SpanStatus.ERROR
    billed = {"llm.usage.prompt_tokens", "llm.usage.completion_tokens", "llm.usage.total_tokens"}
    assert not billed & attrs(span).keys()


def rule_tool(provider, scenario, spans):
    tools = [attrs(s) for s in spans if str(attrs(s).get("span.type")).lower() == "tool"]
    assert tools, "no tool span"
    tool = tools[0]
    assert tool.get("span.type") == "tool"
    assert tool.get("agent.tool.name") == TOOL["name"]
    assert json.loads(tool["agent.tool.input"]) == TOOL["args"]
    assert "agent.tool.output" in tool


def rule_one_name_per_fact(provider, scenario, spans):
    assert spans, "no span was exported"
    for span in spans:
        dupes = {"llm.response", "llm.messages", "cost_usd", "input_tokens", "output_tokens"} & attrs(span).keys()
        assert not dupes, dupes


ALL = set(SCENARIOS)
APPLIES = {
    "span_type": ALL, "vendor": ALL, "agent_id": ALL, "one_name_per_fact": ALL,
    "model": SUCCESS, "usage": SUCCESS, "total_tokens": SUCCESS,
    "cache_tokens": {"cached"}, "error": {"provider_error"}, "denied": {"denied"}, "tool": {"tool_call"},
}
RULES = {name: globals()[f"rule_{name}"] for name in APPLIES}


def _expected_failure(rule: str, provider: str, scenario: str) -> Dict[str, Any] | None:
    for gap in SPEC["expected_failures"]:
        if gap["rule"] == rule and {"*", provider} & set(gap["providers"]) and {"*", scenario} & set(gap["scenarios"]):
            return gap
    return None


def _cases():
    for rule, scenarios in APPLIES.items():
        for scenario in SCENARIOS:
            if scenario not in scenarios:
                continue
            for provider in PROVIDERS:
                gap = _expected_failure(rule, provider, scenario)
                marks = [pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"{gap['bug']}, tracked by {gap['story']}")] if gap else []
                yield pytest.param(rule, provider, scenario, marks=marks, id=f"{rule}-{provider}-{scenario}")


_SPANS: Dict[Tuple[str, str], List[Any]] = {}


def _spans(provider: str, scenario: str) -> List[Any]:
    key = (provider, scenario)
    if key not in _SPANS:
        _SPANS[key] = run_scenario(provider, scenario)
    return _SPANS[key]


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_scenario_runs_and_exports_an_llm_span(provider, scenario):
    # Never an expected failure, so a broken scenario cannot pass as a known gap.
    llm_span(_spans(provider, scenario))


@pytest.mark.parametrize("rule, provider, scenario", list(_cases()))
def test_span_meets_the_spec(rule, provider, scenario):
    RULES[rule](provider, scenario, _spans(provider, scenario))


def test_the_spec_file_and_the_checks_agree():
    assert SPEC["version"].count(".") == 2
    assert set(SPEC["rules"]) == set(RULES)
    for gap in SPEC["expected_failures"]:
        assert gap["rule"] in RULES and gap["bug"] and gap["story"]
        assert set(gap["scenarios"]) <= ALL | {"*"} and set(gap["providers"]) <= set(PROVIDERS) | {"*"}
