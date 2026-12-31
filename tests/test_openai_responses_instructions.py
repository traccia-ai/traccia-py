from __future__ import annotations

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


def _run(use_async: bool, calls: list[dict[str, Any]]) -> list[Any]:
    import openai._base_client as base_client

    httpx = getattr(base_client, "httpx2", None) or base_client.httpx
    body = {
        "id": "resp_fixture",
        "object": "response",
        "created_at": 0,
        "model": "gpt-4o-mini",
        "status": "completed",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "output": [
            {
                "type": "reasoning",
                "id": "rs_fixture",
                "summary": [],
            },
            {
                "type": "message",
                "id": "msg_fixture",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Paris is the capital of France.",
                        "annotations": [],
                    }
                ],
            },
        ],
    }
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    previous_provider = traccia._global_tracer_provider
    previous_patched = instrumentation._responses_patched
    from openai.resources.responses import AsyncResponses, Responses

    sync_create, async_create = Responses.create, AsyncResponses.create

    def respond(request: Any) -> Any:
        return httpx.Response(200, json=body)

    def prepare(call: dict[str, Any], last: Any) -> dict[str, Any]:
        call = dict(call)
        if call.pop("append_previous", False):
            call["input"] = [call["input"][0], *last.output, *call["input"][1:]]
        return call

    async def go_async() -> None:
        async with openai.AsyncOpenAI(
            api_key="fixture-key",
            base_url="https://provider.invalid/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ) as client:
            last = None
            for call in calls:
                last = await client.responses.create(model="gpt-4o-mini", **prepare(call, last))

    try:
        traccia._global_tracer_provider = provider
        instrumentation._responses_patched = False
        assert instrumentation.patch_openai_responses()
        if use_async:
            asyncio.run(go_async())
        else:
            with openai.OpenAI(
                api_key="fixture-key",
                base_url="https://provider.invalid/v1",
                http_client=httpx.Client(transport=httpx.MockTransport(respond)),
            ) as client:
                last = None
                for call in calls:
                    last = client.responses.create(model="gpt-4o-mini", **prepare(call, last))
        return [dict(s.attributes or {}) for s in exporter.get_finished_spans()]
    finally:
        Responses.create, AsyncResponses.create = sync_create, async_create
        instrumentation._responses_patched = previous_patched
        traccia._global_tracer_provider = previous_provider
        provider.shutdown()


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "prompt,expected_prompt,expected_input",
    [
        (
            "What is the capital of France?",
            "system: Answer in French.\nuser: What is the capital of France?",
            [
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "What is the capital of France?"},
            ],
        ),
        (
            [{"role": "user", "content": [{"type": "input_text", "text": "Hello"}]}],
            "system: Answer in French.\nuser: Hello",
            [
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "Hello"},
            ],
        ),
    ],
    ids=["string", "list"],
)
def test_responses_instructions_are_recorded(
    use_async: bool, prompt: Any, expected_prompt: str, expected_input: list[dict[str, Any]]
) -> None:
    (attrs,) = _run(use_async, [{"input": prompt, "instructions": "Answer in French."}])
    assert attrs["llm.prompt"] == expected_prompt
    assert json.loads(attrs["llm.openai.input"]) == expected_input


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("extra", [{}, {"instructions": None}, {"instructions": ""}])
def test_responses_without_instructions_are_unchanged(use_async: bool, extra: dict[str, Any]) -> None:
    (attrs,) = _run(use_async, [{"input": "Hello", **extra}])
    assert attrs["llm.prompt"] == "Hello"
    assert json.loads(attrs["llm.openai.input"]) == [{"role": "user", "content": "Hello"}]


def test_responses_instructions_keep_trace_limits() -> None:
    (attrs,) = _run(False, [{"input": "Hello", "instructions": "x" * 3000}])
    assert len(attrs["llm.prompt"]) == 2000
    assert len(attrs["llm.openai.input"]) == 1000
