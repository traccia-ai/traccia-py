"""Anthropic Messages spans record the reply text as llm.completion.

OpenAI, Groq and Gemini spans record llm.completion; the Anthropic patch recorded
usage and llm.stop_reason but never the reply, so guardrail detection (which reads
llm.completion) and completion token estimation saw no output for Claude calls.
"""

import asyncio
import sys
import types
from types import SimpleNamespace

import pytest

import instrumentation.anthropic as anthropic_mod
from instrumentation.anthropic import patch_anthropic
from tests.test_anthropic_patch import FakeTracer


def _message(content, stop_reason="end_turn"):
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=11, output_tokens=7),
    )


def _block(**kw):
    return SimpleNamespace(**kw)


@pytest.fixture
def sdk(monkeypatch):
    holder = {}

    class Messages:
        def create(self, **kwargs):
            return holder["response"]

    class AsyncMessages:
        async def create(self, **kwargs):
            return holder["response"]

    anthropic_pkg = types.ModuleType("anthropic")
    resources = types.ModuleType("anthropic.resources")
    messages_mod = types.ModuleType("anthropic.resources.messages")
    messages_mod.Messages = Messages
    messages_mod.AsyncMessages = AsyncMessages
    monkeypatch.setitem(sys.modules, "anthropic", anthropic_pkg)
    monkeypatch.setitem(sys.modules, "anthropic.resources", resources)
    monkeypatch.setitem(sys.modules, "anthropic.resources.messages", messages_mod)
    monkeypatch.setattr(anthropic_mod, "_patched", False)
    return SimpleNamespace(Messages=Messages, AsyncMessages=AsyncMessages, holder=holder)


@pytest.fixture
def tracer(monkeypatch):
    tracer = FakeTracer()
    monkeypatch.setattr(anthropic_mod, "_get_tracer", lambda name: tracer)
    return tracer


def test_sync_records_text_blocks_as_completion(sdk, tracer):
    sdk.holder["response"] = _message([_block(type="text", text="Hello "), _block(type="text", text="world")])
    patch_anthropic()
    sdk.Messages().create(model="claude-x", max_tokens=5, messages=[])
    (span,) = tracer.spans
    assert span.attributes["llm.completion"] == "Hello world"
    assert span.attributes["llm.stop_reason"] == "end_turn"


def test_tool_use_blocks_are_left_out_of_completion(sdk, tracer):
    sdk.holder["response"] = _message(
        [
            _block(type="text", text="Let me check."),
            _block(type="tool_use", id="toolu_1", name="lookup", input={"q": "x"}),
        ],
        stop_reason="tool_use",
    )
    patch_anthropic()
    sdk.Messages().create(model="claude-x", max_tokens=5, messages=[])
    assert tracer.spans[0].attributes["llm.completion"] == "Let me check."


def test_dict_response_records_completion(sdk, tracer):
    sdk.holder["response"] = {
        "content": [{"type": "text", "text": "from dict"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }
    patch_anthropic()
    sdk.Messages().create(model="claude-x", messages=[])
    assert tracer.spans[0].attributes["llm.completion"] == "from dict"


def test_async_records_completion(sdk, tracer):
    sdk.holder["response"] = _message([_block(type="text", text="async reply")])
    patch_anthropic()
    asyncio.run(sdk.AsyncMessages().create(model="claude-x", max_tokens=5, messages=[]))
    assert tracer.spans[0].attributes["llm.completion"] == "async reply"


def test_tool_only_reply_sets_no_completion(sdk, tracer):
    sdk.holder["response"] = _message(
        [_block(type="tool_use", id="toolu_1", name="lookup", input={})], stop_reason="tool_use"
    )
    patch_anthropic()
    sdk.Messages().create(model="claude-x", max_tokens=5, messages=[])
    assert "llm.completion" not in tracer.spans[0].attributes
def test_unreadable_content_property_returns_none_without_failing_call(sdk, tracer):
    import httpx

    class UnreadStreamResponse:
        @property
        def content(self):
            raise httpx.ResponseNotRead()

    resp = UnreadStreamResponse()
    sdk.holder["response"] = resp
    patch_anthropic()
    result = sdk.Messages().create(model="claude-x", max_tokens=5, messages=[], stream=True)
    assert result is resp
    assert "llm.completion" not in tracer.spans[0].attributes
