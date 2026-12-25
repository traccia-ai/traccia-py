"""AsyncOpenAI chat completions and sync OpenAI Responses calls are traced (#116)."""

import asyncio
import json
from typing import Any

import pytest
import traccia
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from traccia.instrumentation import openai as instrumentation
from traccia.tracer.provider import TracerProvider

openai = pytest.importorskip("openai")
try:
    import httpx2 as httpx
except ImportError:
    import httpx

CHAT = {
    "id": "chatcmpl-fixture",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
}
RESPONSE = {
    "id": "resp-fixture",
    "object": "response",
    "created_at": 0,
    "model": "gpt-4o-mini",
    "status": "completed",
    "output": [
        {
            "type": "message",
            "id": "msg-fixture",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "hi", "annotations": []}],
        }
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17},
}


def _respond(request: Any) -> Any:
    if request.url.path.endswith("/chat/completions"):
        return httpx.Response(200, json=CHAT)
    assert request.url.path.endswith("/responses")
    return httpx.Response(200, json=RESPONSE)


@pytest.fixture
def traced(monkeypatch: pytest.MonkeyPatch):
    """Patch every OpenAI client path onto a fresh provider; yield the exporter."""
    from openai.resources.chat.completions import AsyncCompletions, Completions
    from openai.resources.responses import AsyncResponses, Responses

    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(traccia, "_global_tracer_provider", provider)
    monkeypatch.setattr(instrumentation, "_patched", False)
    monkeypatch.setattr(instrumentation, "_responses_patched", False)
    for cls in (Completions, AsyncCompletions, Responses, AsyncResponses):
        monkeypatch.setattr(cls, "create", cls.create)
    assert instrumentation.patch_openai()
    try:
        yield exporter
    finally:
        provider.shutdown()


def _assert_one_span(exporter: InMemorySpanExporter, name: str) -> None:
    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == [name]
    attributes = spans[0].attributes
    assert attributes["llm.model"] == "gpt-4o-mini"
    assert attributes["llm.completion"] == "hi"
    assert attributes["llm.usage.prompt_tokens"] == 12
    assert attributes["llm.usage.completion_tokens"] == 5
    assert attributes["llm.usage.total_tokens"] == 17


def test_async_chat_completions_are_traced(traced: InMemorySpanExporter) -> None:
    async def go():
        async with openai.AsyncOpenAI(
            api_key="fixture-key",
            base_url="https://provider.invalid/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_respond)),
        ) as client:
            return await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "Fixture prompt"}],
            )

    result = asyncio.run(go())
    assert result.choices[0].message.content == "hi"
    _assert_one_span(traced, "llm.openai.chat.completions")
    assert traced.get_finished_spans()[0].attributes["llm.finish_reason"] == "stop"


def test_sync_responses_are_traced(traced: InMemorySpanExporter) -> None:
    with openai.OpenAI(
        api_key="fixture-key",
        base_url="https://provider.invalid/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(_respond)),
    ) as client:
        result = client.responses.create(model="gpt-4o-mini", input="Fixture prompt")
    assert result.output_text == "hi"
    _assert_one_span(traced, "llm.openai.responses")
    attributes = traced.get_finished_spans()[0].attributes
    assert attributes["llm.api"] == "responses"
    assert attributes["llm.prompt"] == "Fixture prompt"


def test_async_chat_error_marks_span_failed(traced: InMemorySpanExporter) -> None:
    def fail(request: Any) -> Any:
        return httpx.Response(
            400,
            json={"error": {"message": "bad request", "type": "invalid_request_error"}},
        )

    async def go():
        async with openai.AsyncOpenAI(
            api_key="fixture-key",
            base_url="https://provider.invalid/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(fail)),
        ) as client:
            await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "Fixture prompt"}],
            )

    with pytest.raises(openai.BadRequestError):
        asyncio.run(go())
    spans = traced.get_finished_spans()
    assert [s.name for s in spans] == ["llm.openai.chat.completions"]
    assert not spans[0].status.is_ok


TOOL_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "capital", "arguments": "{}"},
}


def _typed(message: Any) -> Any:
    from openai.types.chat import ChatCompletionMessage

    return ChatCompletionMessage(**message)


def _send_chat(messages: Any, use_async: bool) -> Any:
    """Send *messages* through the real client; return the messages in the request body."""
    bodies = []

    def respond(request: Any) -> Any:
        bodies.append(json.loads(request.content))
        return _respond(request)

    transport = httpx.MockTransport(respond)
    options = {"api_key": "fixture-key", "base_url": "https://provider.invalid/v1"}

    async def go() -> None:
        async with openai.AsyncOpenAI(
            http_client=httpx.AsyncClient(transport=transport), **options
        ) as client:
            await client.chat.completions.create(model="gpt-4o-mini", messages=messages)

    if use_async:
        asyncio.run(go())
    else:
        with openai.OpenAI(
            http_client=httpx.Client(transport=transport), **options
        ) as client:
            client.chat.completions.create(model="gpt-4o-mini", messages=messages)
    assert len(bodies) == 1
    return bodies[0]["messages"]


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("typed", [False, True], ids=["dict", "typed"])
@pytest.mark.parametrize(
    "history,prompt",
    [
        pytest.param(
            [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "Paris"},
                {"role": "user", "content": "Q2"},
            ],
            "user: Q1\nassistant: Paris\nuser: Q2",
            id="mixed",
        ),
        pytest.param(
            [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]},
                {"role": "tool", "content": "Paris", "tool_call_id": "call_1"},
            ],
            "user: Q1\ntool: Paris",
            id="tool-loop",
        ),
        pytest.param(
            [{"role": "assistant", "content": "Paris"}],
            "assistant: Paris",
            id="assistant-only",
        ),
        pytest.param(
            [{"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]}],
            None,
            id="tool-call-only",
        ),
    ],
)
def test_chat_history_is_recorded_for_dict_and_sdk_messages(
    traced: InMemorySpanExporter,
    history: Any,
    prompt: Any,
    typed: bool,
    use_async: bool,
) -> None:
    """An assistant turn appended as the SDK's own message is recorded like its dict form."""
    messages = [_typed(m) if typed and m["role"] == "assistant" else m for m in history]

    sent = _send_chat(messages, use_async)

    assert [(m["role"], m.get("content")) for m in sent] == [
        (m["role"], m["content"]) for m in history
    ]
    _assert_one_span(traced, "llm.openai.chat.completions")
    attributes = traced.get_finished_spans()[0].attributes
    assert attributes.get("llm.prompt") == prompt
    assert json.loads(attributes["llm.openai.messages"]) == [
        {"role": m["role"], "content": m["content"]} for m in history
    ]


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_chat_messages_from_a_generator_still_reach_openai(
    traced: InMemorySpanExporter, use_async: bool
) -> None:
    """Tracing does not read a one-shot iterable, which would send an empty request."""
    history = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "Paris"},
    ]

    sent = _send_chat(
        (_typed(m) if m["role"] == "assistant" else m for m in history), use_async
    )

    assert [(m["role"], m["content"]) for m in sent] == [
        ("user", "Q1"),
        ("assistant", "Paris"),
    ]
    _assert_one_span(traced, "llm.openai.chat.completions")
