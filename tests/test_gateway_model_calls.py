"""Model calls sent through the Traccia gateway are recorded and checked once, by the gateway.

The SDK sends such a call unchanged except for trace context: no SDK span, no SDK
policy check, and a ``traceparent`` and ``baggage`` so the gateway's span joins the
caller's trace with the run's session, user and environment.
"""

import asyncio
import json
import logging
from typing import Any, List
from urllib.parse import unquote

import pytest
import traccia
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from traccia import runtime_config
from traccia.governance import pep
from traccia.instrumentation import anthropic as anthropic_instrumentation
from traccia.instrumentation import gateway
from traccia.instrumentation import openai as openai_instrumentation
from traccia.processors.guardrail_detector import GuardrailDetectorProcessor
from traccia.tracer.provider import TracerProvider

openai = pytest.importorskip("openai")
anthropic = pytest.importorskip("anthropic")
try:
    import httpx2 as httpx
except ImportError:
    import httpx

GATEWAY_OPENAI = "https://gateway.traccia.ai/openai/v1"
GATEWAY_ANTHROPIC = "https://gateway.traccia.ai/anthropic"

CHAT = {
    "id": "chatcmpl-fixture",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4o-mini",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
}
CHAT_STREAM = (
    b'data: {"id":"c","object":"chat.completion.chunk","created":0,"model":"gpt-4o-mini",'
    b'"choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}\n\n'
    b'data: {"id":"c","object":"chat.completion.chunk","created":0,"model":"gpt-4o-mini",'
    b'"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    b"data: [DONE]\n\n"
)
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
RESPONSE_STREAM = b"".join(
    b"event: " + kind.encode() + b"\ndata: " + json.dumps(event).encode() + b"\n\n"
    for kind, event in (
        ("response.created", {"type": "response.created", "sequence_number": 0,
                              "response": {**RESPONSE, "status": "in_progress", "output": [], "usage": None}}),
        ("response.output_text.delta", {"type": "response.output_text.delta", "sequence_number": 1,
                                        "item_id": "msg-fixture", "output_index": 0, "content_index": 0,
                                        "delta": "hi", "logprobs": []}),
        ("response.completed", {"type": "response.completed", "sequence_number": 2, "response": RESPONSE}),
    )
)
MESSAGE = {
    "id": "msg_fixture",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-5",
    "content": [{"type": "text", "text": "hi"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 12, "output_tokens": 5},
}
MESSAGES = [{"role": "user", "content": "Fixture prompt"}]


class Recorder:
    """Mock transport that keeps every request it answers."""

    def __init__(self, chat: Any = CHAT, message: Any = MESSAGE, status: int = 200) -> None:
        self.requests: List[Any] = []
        self.chat, self.message, self.status = chat, message, status

    def __call__(self, request: Any) -> Any:
        self.requests.append(request)
        path = request.url.path
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "fixture failure"}})
        if path.endswith("/chat/completions"):
            if b'"stream":true' in request.content.replace(b" ", b""):
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=CHAT_STREAM)
            return httpx.Response(200, json=self.chat)
        if path.endswith("/responses"):
            if b'"stream":true' in request.content.replace(b" ", b""):
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=RESPONSE_STREAM)
            return httpx.Response(200, json=RESPONSE)
        assert path.endswith("/v1/messages"), path
        return httpx.Response(200, json=self.message)

    @property
    def headers(self) -> Any:
        assert len(self.requests) == 1, f"expected one request, got {len(self.requests)}"
        return self.requests[0].headers


@pytest.fixture
def checks(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """Count the SDK's own policy checks and settlements on model calls."""
    calls: List[str] = []

    def enforce(*args: Any, **kwargs: Any) -> None:
        calls.append("enforce")
        return None

    async def enforce_off_loop(*args: Any, **kwargs: Any) -> Any:
        calls.append("enforce")
        return None, None

    def finish(*args: Any, **kwargs: Any) -> None:
        calls.append("finish")

    monkeypatch.setattr(pep, "enforce_llm_call", enforce)
    monkeypatch.setattr(pep, "enforce_llm_call_off_loop", enforce_off_loop)
    monkeypatch.setattr(pep, "finish_llm_call", finish)
    monkeypatch.setattr(pep, "finish_llm_call_in_background", finish)
    return calls


@pytest.fixture
def traced(monkeypatch: pytest.MonkeyPatch, checks: List[str]):
    """Patch the OpenAI and Anthropic clients onto a fresh provider; yield the exporter."""
    from anthropic.resources.messages import AsyncMessages, Messages
    from openai.resources.chat.completions import AsyncCompletions, Completions
    from openai.resources.responses import AsyncResponses, Responses

    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(traccia, "_global_tracer_provider", provider)
    monkeypatch.setattr(openai_instrumentation, "_patched", False)
    monkeypatch.setattr(openai_instrumentation, "_responses_patched", False)
    monkeypatch.setattr(anthropic_instrumentation, "_patched", False)
    for cls in (Completions, AsyncCompletions, Responses, AsyncResponses, Messages, AsyncMessages):
        monkeypatch.setattr(cls, "create", cls.create)
    monkeypatch.delenv(gateway.ENV_VAR, raising=False)
    monkeypatch.setitem(runtime_config._config, gateway.CONFIG_KEY, None)
    monkeypatch.setattr(gateway, "_logged", False)
    for key in ("session_id", "user_id", "env"):
        monkeypatch.setitem(runtime_config._config, key, None)
    assert openai_instrumentation.patch_openai()
    assert anthropic_instrumentation.patch_anthropic()
    try:
        yield exporter
    finally:
        provider.shutdown()


def _openai(base_url: str, recorder: Recorder, **kwargs: Any) -> Any:
    return openai.OpenAI(
        api_key="fixture-key",
        base_url=base_url,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(recorder)),
        **kwargs,
    )


def _anthropic(base_url: str, recorder: Recorder) -> Any:
    return anthropic.Anthropic(
        api_key="fixture-key",
        base_url=base_url,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(recorder)),
    )


def _baggage(headers: Any) -> dict:
    members = [m.strip() for m in headers.get("baggage", "").split(",") if m.strip()]
    out: dict = {}
    for member in members:
        key, _, value = member.partition("=")
        out.setdefault(key.strip(), unquote(value.strip()))
    return out


def _parent_trace_prefix(exporter: InMemorySpanExporter) -> str:
    [parent] = exporter.get_finished_spans()
    assert parent.name == "agent"
    return f"00-{parent.context.trace_id:032x}-{parent.context.span_id:016x}-"


def _assert_sent_once_by_gateway(exporter: InMemorySpanExporter, recorder: Recorder, checks: List[str]) -> None:
    assert [s.name for s in exporter.get_finished_spans()] == ["agent"], "the SDK must not record its own model span"
    assert checks == [], "the SDK must not check or settle the call itself"
    assert recorder.headers["traceparent"].startswith(_parent_trace_prefix(exporter))


def test_sync_openai_chat_through_the_gateway_is_left_to_the_gateway(traced, checks) -> None:
    runtime_config.set_session_id("session-1")
    runtime_config.set_user_id("józef")
    runtime_config.set_env("staging")
    recorder = Recorder()
    with _openai(GATEWAY_OPENAI, recorder) as client:
        with traccia.get_tracer("test").start_as_current_span("agent"):
            result = client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    assert result.choices[0].message.content == "hi"
    _assert_sent_once_by_gateway(traced, recorder, checks)
    assert _baggage(recorder.headers) == {
        "traccia_session_id": "session-1",
        "traccia_user_id": "józef",
        "traccia_environment": "staging",
    }


def test_streamed_openai_chat_through_the_gateway_is_left_to_the_gateway(traced, checks) -> None:
    recorder = Recorder()
    with _openai(GATEWAY_OPENAI, recorder) as client:
        with traccia.get_tracer("test").start_as_current_span("agent"):
            stream = client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES, stream=True)
            text = "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices)
    assert text == "hi"
    _assert_sent_once_by_gateway(traced, recorder, checks)


def test_async_openai_chat_through_the_gateway_is_left_to_the_gateway(traced, checks) -> None:
    recorder = Recorder()

    async def go() -> Any:
        async with openai.AsyncOpenAI(
            api_key="fixture-key",
            base_url=GATEWAY_OPENAI,
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder)),
        ) as client:
            with traccia.get_tracer("test").start_as_current_span("agent"):
                return await client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)

    assert asyncio.run(go()).choices[0].message.content == "hi"
    _assert_sent_once_by_gateway(traced, recorder, checks)


def test_sync_anthropic_through_the_gateway_is_left_to_the_gateway(traced, checks) -> None:
    runtime_config.set_session_id("session-1")
    recorder = Recorder()
    with _anthropic(GATEWAY_ANTHROPIC, recorder) as client:
        with traccia.get_tracer("test").start_as_current_span("agent"):
            result = client.messages.create(model="claude-sonnet-4-5", max_tokens=16, messages=MESSAGES)
    assert result.content[0].text == "hi"
    _assert_sent_once_by_gateway(traced, recorder, checks)
    assert _baggage(recorder.headers) == {"traccia_session_id": "session-1"}


def test_async_anthropic_through_the_gateway_is_left_to_the_gateway(traced, checks) -> None:
    recorder = Recorder()

    async def go() -> Any:
        async with anthropic.AsyncAnthropic(
            api_key="fixture-key",
            base_url=GATEWAY_ANTHROPIC,
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder)),
        ) as client:
            with traccia.get_tracer("test").start_as_current_span("agent"):
                return await client.messages.create(model="claude-sonnet-4-5", max_tokens=16, messages=MESSAGES)

    assert asyncio.run(go()).content[0].text == "hi"
    _assert_sent_once_by_gateway(traced, recorder, checks)


@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.openai.com/v1",
        "https://gateway.traccia.ai.example.com/v1",
        "https://example.com/gateway.traccia.ai/v1",
        "http://gateway.traccia.ai/openai/v1",
        "https://gateway.traccia.ai:8443/openai/v1",
    ],
)
def test_a_call_to_any_other_url_keeps_the_sdk_span_and_check(traced, checks, base_url: str) -> None:
    recorder = Recorder()
    with _openai(base_url, recorder) as client:
        client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    assert [s.name for s in traced.get_finished_spans()] == ["llm.openai.chat.completions"]
    assert checks == ["enforce", "finish"]
    assert "baggage" not in recorder.headers


def test_anthropic_to_its_own_api_keeps_the_sdk_span_and_check(traced, checks) -> None:
    recorder = Recorder()
    with _anthropic("https://api.anthropic.com", recorder) as client:
        client.messages.create(model="claude-sonnet-4-5", max_tokens=16, messages=MESSAGES)
    assert [s.name for s in traced.get_finished_spans()] == ["llm.anthropic.messages"]
    assert checks[0] == "enforce"


def test_sync_openai_responses_through_the_gateway_are_left_to_the_gateway(traced, checks) -> None:
    """The gateway proxies the Responses API too, so a Responses call is recorded and checked once, there."""
    runtime_config.set_session_id("session-1")
    recorder = Recorder()
    with _openai(GATEWAY_OPENAI, recorder) as client:
        with traccia.get_tracer("test").start_as_current_span("agent"):
            result = client.responses.create(model="gpt-4o-mini", input="Fixture prompt")
    assert result.output_text == "hi"
    assert recorder.requests[0].url.path == "/openai/v1/responses"
    _assert_sent_once_by_gateway(traced, recorder, checks)
    assert _baggage(recorder.headers) == {"traccia_session_id": "session-1"}


def test_streamed_openai_responses_through_the_gateway_are_left_to_the_gateway(traced, checks) -> None:
    recorder = Recorder()
    with _openai(GATEWAY_OPENAI, recorder) as client:
        with traccia.get_tracer("test").start_as_current_span("agent"):
            stream = client.responses.create(model="gpt-4o-mini", input="Fixture prompt", stream=True)
            text = "".join(e.delta for e in stream if e.type == "response.output_text.delta")
    assert text == "hi"
    _assert_sent_once_by_gateway(traced, recorder, checks)


def test_async_openai_responses_through_the_gateway_are_left_to_the_gateway(traced, checks) -> None:
    recorder = Recorder()

    async def go() -> Any:
        async with openai.AsyncOpenAI(
            api_key="fixture-key",
            base_url=GATEWAY_OPENAI,
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder)),
        ) as client:
            with traccia.get_tracer("test").start_as_current_span("agent"):
                return await client.responses.create(model="gpt-4o-mini", input="Fixture prompt")

    assert asyncio.run(go()).output_text == "hi"
    _assert_sent_once_by_gateway(traced, recorder, checks)


def test_responses_to_openai_itself_keep_the_sdk_span_and_check(traced, checks) -> None:
    recorder = Recorder()
    with _openai("https://api.openai.com/v1", recorder) as client:
        client.responses.create(model="gpt-4o-mini", input="Fixture prompt")
    assert [s.name for s in traced.get_finished_spans()] == ["llm.openai.responses"]
    assert checks[0] == "enforce"


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
def test_an_openai_responses_gateway_call_counts_towards_the_guardrail_summary(traced, guardrails, run_async) -> None:
    def call(direct: bool) -> None:
        base_url = "https://api.openai.com/v1" if direct else GATEWAY_OPENAI
        recorder = Recorder()
        if not run_async:
            with _openai(base_url, recorder) as client:
                client.responses.create(model="gpt-4o-mini", input="Fixture prompt")
            return

        async def go() -> None:
            async with openai.AsyncOpenAI(
                api_key="fixture-key",
                base_url=base_url,
                max_retries=0,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder)),
            ) as client:
                await client.responses.create(model="gpt-4o-mini", input="Fixture prompt")

        asyncio.run(go())

    direct, through_gateway = _direct_and_gateway(traced, call)
    assert "calls_llm" in direct["capabilities_observed"]
    assert direct["missing_categories"]
    assert through_gateway == direct


@pytest.mark.parametrize(
    ("configured", "base_url", "bypassed"),
    [
        ("http://localhost:8080", "http://localhost:8080/openai/v1", True),
        ("http://localhost:8080/", "http://LOCALHOST:8080/v1", True),
        ("https://llm.internal.example/traccia", "https://llm.internal.example/traccia/openai/v1", True),
        ("https://llm.internal.example/traccia", "https://llm.internal.example/traccia-other/v1", False),
        ("https://llm.internal.example/traccia", "https://llm.internal.example/v1", False),
        ("http://localhost:8080", "http://localhost:8081/v1", False),
        ("not a url", "http://localhost:8080/v1", False),
    ],
)
def test_a_configured_gateway_url_is_matched_by_origin_and_path(
    traced, checks, monkeypatch: pytest.MonkeyPatch, configured: str, base_url: str, bypassed: bool
) -> None:
    monkeypatch.setenv(gateway.ENV_VAR, configured)
    recorder = Recorder()
    with _openai(base_url, recorder) as client:
        client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    assert (checks == []) is bypassed
    assert (traced.get_finished_spans() == ()) is bypassed


def test_the_init_option_sets_the_gateway_url(traced, checks, monkeypatch: pytest.MonkeyPatch) -> None:
    from traccia import auto

    monkeypatch.setenv(gateway.ENV_VAR, "http://elsewhere.example")
    config = {"gateway_url": "http://localhost:8080"}
    auto._configure_governance(config, None)
    assert "gateway_url" not in config, "start_tracing() does not take it"
    recorder = Recorder()
    with _openai("http://localhost:8080/v1", recorder) as client:
        client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    assert checks == []


def test_existing_baggage_is_kept_and_the_callers_arguments_are_not_changed(traced, checks) -> None:
    runtime_config.set_session_id("session-1")
    recorder = Recorder()
    extra = {"Baggage": "team=search,traccia_user_id=from-caller", "X-Custom": "1"}
    with _openai(GATEWAY_OPENAI, recorder) as client:
        client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES, extra_headers=extra)
    assert extra == {"Baggage": "team=search,traccia_user_id=from-caller", "X-Custom": "1"}
    assert recorder.headers["x-custom"] == "1"
    assert _baggage(recorder.headers) == {
        "team": "search",
        "traccia_user_id": "from-caller",
        "traccia_session_id": "session-1",
    }


def test_baggage_in_the_clients_default_headers_is_kept(traced, checks) -> None:
    runtime_config.set_session_id("session-1")
    recorder = Recorder()
    with _openai(GATEWAY_OPENAI, recorder, default_headers={"baggage": "team=search"}) as client:
        client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    assert _baggage(recorder.headers) == {"team": "search", "traccia_session_id": "session-1"}


def test_a_traceparent_the_caller_sends_wins(traced, checks) -> None:
    recorder = Recorder()
    theirs = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    with _openai(GATEWAY_OPENAI, recorder) as client:
        with traccia.get_tracer("test").start_as_current_span("agent"):
            client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES, extra_headers={"TraceParent": theirs})
    assert recorder.headers["traceparent"] == theirs


def test_a_traceparent_in_the_clients_default_headers_wins(traced, checks) -> None:
    recorder = Recorder()
    theirs = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    with _openai(GATEWAY_OPENAI, recorder, default_headers={"traceparent": theirs}) as client:
        with traccia.get_tracer("test").start_as_current_span("agent"):
            client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    assert recorder.headers["traceparent"] == theirs


def test_a_value_that_cannot_be_encoded_is_left_out_and_the_call_still_goes(traced, checks) -> None:
    runtime_config.set_session_id("session-1")
    runtime_config.set_user_id("\ud800")
    recorder = Recorder()
    with _openai(GATEWAY_OPENAI, recorder) as client:
        result = client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    assert result.choices[0].message.content == "hi"
    assert _baggage(recorder.headers) == {"traccia_session_id": "session-1"}


def test_without_an_active_span_no_traceparent_is_sent_but_baggage_is(traced, checks) -> None:
    runtime_config.set_env("prod")
    recorder = Recorder()
    with _openai(GATEWAY_OPENAI, recorder) as client:
        client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    assert checks == []
    assert "traceparent" not in recorder.headers
    assert _baggage(recorder.headers) == {"traccia_environment": "prod"}


def test_without_context_no_baggage_header_is_added(traced, checks) -> None:
    recorder = Recorder()
    with _openai(GATEWAY_OPENAI, recorder) as client:
        client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    assert "baggage" not in recorder.headers


def test_the_handoff_is_logged_once_at_debug(traced, checks, caplog: pytest.LogCaptureFixture) -> None:
    recorder = Recorder()
    with caplog.at_level(logging.DEBUG, logger="traccia.instrumentation.gateway"):
        with _openai(GATEWAY_OPENAI, recorder) as client:
            client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
            client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    records = [r for r in caplog.records if r.name == "traccia.instrumentation.gateway"]
    assert len(records) == 1
    assert records[0].levelno == logging.DEBUG
    assert "fixture-key" not in records[0].getMessage()


def test_a_client_without_a_readable_base_url_is_not_the_gateway() -> None:
    class Resource:
        @property
        def _client(self) -> Any:
            raise RuntimeError("no client")

    assert gateway.is_gateway_call(object()) is False
    assert gateway.is_gateway_call(Resource()) is False


# --- The run's guardrail summary ------------------------------------------------------
# The gateway records and checks the call, but the run's guardrail summary is built by the
# SDK from the run's spans. A gateway call has no SDK span, so it must still count towards
# the summary as the SDK's own span would have.

CHAT_FILTERED = {**CHAT, "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "content_filter"}]}
MESSAGE_REFUSED = {**MESSAGE, "content": [], "stop_reason": "refusal"}


@pytest.fixture
def guardrails(traced):
    """Add the guardrail processor to the test provider; yield it."""
    processor = GuardrailDetectorProcessor()
    traccia._global_tracer_provider.add_span_processor(processor)
    return processor


def _openai_call(base_url: str, recorder: Recorder, run_async: bool, **kwargs: Any) -> None:
    if not run_async:
        with _openai(base_url, recorder) as client:
            client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES, **kwargs)
        return

    async def go() -> None:
        async with openai.AsyncOpenAI(
            api_key="fixture-key",
            base_url=base_url,
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder)),
        ) as client:
            await client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES, **kwargs)

    asyncio.run(go())


def _anthropic_call(base_url: str, recorder: Recorder, run_async: bool) -> None:
    if not run_async:
        with _anthropic(base_url, recorder) as client:
            client.messages.create(model="claude-sonnet-4-5", max_tokens=16, messages=MESSAGES)
        return

    async def go() -> None:
        async with anthropic.AsyncAnthropic(
            api_key="fixture-key",
            base_url=base_url,
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder)),
        ) as client:
            await client.messages.create(model="claude-sonnet-4-5", max_tokens=16, messages=MESSAGES)

    asyncio.run(go())


def _run_summary(exporter: InMemorySpanExporter, call: Any) -> dict:
    """The guardrail summary of one agent run that makes *call*, without evidence ids."""
    exporter.clear()
    with traccia.get_tracer("test").start_as_current_span("agent"):
        try:
            call()
        except (openai.APIStatusError, anthropic.APIStatusError):
            pass
    [root] = [s for s in exporter.get_finished_spans() if s.name == "agent"]
    summary = json.loads(root.attributes["guardrail.summary"])
    summary["missing_categories"] = sorted(m["category"] for m in summary["missing_categories"])
    return summary


def _direct_and_gateway(exporter, make_call) -> tuple:
    return (
        _run_summary(exporter, lambda: make_call(direct=True)),
        _run_summary(exporter, lambda: make_call(direct=False)),
    )


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["reply", "stream"])
def test_an_openai_gateway_call_counts_towards_the_guardrail_summary(traced, guardrails, run_async, stream) -> None:
    extra = {"stream": True} if stream else {}
    direct, through_gateway = _direct_and_gateway(
        traced,
        lambda direct: _openai_call(
            "https://api.openai.com/v1" if direct else GATEWAY_OPENAI, Recorder(), run_async, **extra
        ),
    )
    assert "calls_llm" in direct["capabilities_observed"]
    assert direct["missing_categories"], "the direct call must require guardrails, or the comparison proves nothing"
    assert through_gateway == direct


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
def test_an_anthropic_gateway_call_counts_towards_the_guardrail_summary(traced, guardrails, run_async) -> None:
    direct, through_gateway = _direct_and_gateway(
        traced,
        lambda direct: _anthropic_call(
            "https://api.anthropic.com" if direct else GATEWAY_ANTHROPIC, Recorder(), run_async
        ),
    )
    assert "calls_llm" in direct["capabilities_observed"]
    assert direct["missing_categories"]
    assert through_gateway == direct


def test_a_provider_content_filter_on_a_gateway_call_is_detected(traced, guardrails) -> None:
    direct, through_gateway = _direct_and_gateway(
        traced,
        lambda direct: _openai_call(
            "https://api.openai.com/v1" if direct else GATEWAY_OPENAI, Recorder(chat=CHAT_FILTERED), False
        ),
    )
    assert "moderation" in direct["detected_categories"]
    assert through_gateway == direct


def test_an_anthropic_refusal_on_a_gateway_call_is_detected(traced, guardrails) -> None:
    direct, through_gateway = _direct_and_gateway(
        traced,
        lambda direct: _anthropic_call(
            "https://api.anthropic.com" if direct else GATEWAY_ANTHROPIC, Recorder(message=MESSAGE_REFUSED), False
        ),
    )
    assert direct["detected_categories"]
    assert through_gateway == direct


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("vendor", ["openai", "anthropic"])
def test_a_failed_gateway_call_still_counts_as_a_model_call(traced, guardrails, run_async, vendor) -> None:
    def call(direct: bool) -> None:
        if vendor == "openai":
            _openai_call("https://api.openai.com/v1" if direct else GATEWAY_OPENAI, Recorder(status=500), run_async)
        else:
            _anthropic_call("https://api.anthropic.com" if direct else GATEWAY_ANTHROPIC, Recorder(status=500), run_async)

    direct, through_gateway = _direct_and_gateway(traced, call)
    assert "calls_llm" in direct["capabilities_observed"]
    assert through_gateway == direct


def test_a_gateway_call_outside_any_run_leaves_no_guardrail_state(traced, guardrails) -> None:
    recorder = Recorder()
    with _openai(GATEWAY_OPENAI, recorder) as client:
        result = client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    assert result.choices[0].message.content == "hi"
    assert guardrails._traces == {}
    assert traced.get_finished_spans() == ()


def test_a_failing_guardrail_processor_does_not_break_the_gateway_call(traced, guardrails, monkeypatch) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("fixture processor failure")

    monkeypatch.setattr(guardrails, "observe_model_call", broken, raising=False)
    recorder = Recorder()
    with _openai(GATEWAY_OPENAI, recorder) as client:
        with traccia.get_tracer("test").start_as_current_span("agent"):
            result = client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    assert result.choices[0].message.content == "hi"
    assert [s.name for s in traced.get_finished_spans()] == ["agent"]


def test_a_cancelled_gateway_call_still_counts_as_a_model_call(traced, guardrails) -> None:
    def cancel(request: Any) -> Any:
        raise asyncio.CancelledError()

    async def go(base_url: str) -> None:
        async with openai.AsyncOpenAI(
            api_key="fixture-key",
            base_url=base_url,
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(cancel)),
        ) as client:
            with pytest.raises(asyncio.CancelledError):
                await client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)

    direct, through_gateway = _direct_and_gateway(
        traced, lambda direct: asyncio.run(go("https://api.openai.com/v1" if direct else GATEWAY_OPENAI))
    )
    assert "calls_llm" in direct["capabilities_observed"]
    assert through_gateway == direct


def test_attributes_that_cannot_be_read_do_not_stop_the_gateway_call(traced, guardrails) -> None:
    def unreadable() -> dict:
        raise ValueError("fixture attributes failure")

    def create(**kwargs: Any) -> str:
        return "reply"

    with traccia.get_tracer("test").start_as_current_span("agent"):
        reply = gateway.send(_openai(GATEWAY_OPENAI, Recorder()).chat.completions, create, (), {}, unreadable, unreadable)
    assert reply == "reply"
