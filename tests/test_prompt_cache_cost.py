"""Prompt-cache tokens are recorded and priced at their cache rates (#82).

Anthropic reports cache reads and writes apart from ``input_tokens``. OpenAI counts cached
input inside ``prompt_tokens`` / ``input_tokens``. Either way the span records the uncached
input as ``llm.usage.prompt_tokens`` and the cached input as ``llm.usage.cache_read_tokens``,
and the cost (on the span and settled with governance) prices each at its own rate.
"""

import asyncio
import types
from typing import Any, List

import pytest
import traccia
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from traccia import cost_resolver
from traccia.governance import pep
from traccia.instrumentation import anthropic as anthropic_mod
from traccia.instrumentation import openai as openai_mod
from traccia.processors.cost_processor import CostAnnotatingProcessor
from traccia.tracer.provider import TracerProvider

# USD per 1K tokens.
TABLE = {
    "gpt-4o-mini": {
        "prompt": 0.00015,
        "completion": 0.0006,
        "cached_prompt": 0.000075,
        "_provider": "openai",
    },
    "claude-opus-4-1": {
        "prompt": 0.015,
        "completion": 0.075,
        "cached_prompt": 0.0015,
        "cache_write": 0.01875,
        "cache_write_1h": 0.03,
        "_provider": "anthropic",
    },
}

# 200 uncached + 800 cached prompt tokens, 100 completion tokens.
OPENAI_COST = 200 * 0.00015 / 1000 + 800 * 0.000075 / 1000 + 100 * 0.0006 / 1000


@pytest.fixture(autouse=True)
def pricing(monkeypatch):
    monkeypatch.setattr(
        cost_resolver, "get_resolver", lambda: types.SimpleNamespace(pricing_table=TABLE)
    )


@pytest.fixture
def settled(monkeypatch) -> List[dict]:
    """The governance calls the patches make, with no policy server: record what is settled."""
    calls: List[dict] = []

    async def check_off_loop(kwargs, vendor=None, api=None):
        return None, None

    monkeypatch.setattr(pep, "enforce_llm_call", lambda kwargs, vendor=None, api=None: None)
    monkeypatch.setattr(pep, "enforce_llm_call_off_loop", check_off_loop)
    monkeypatch.setattr(pep, "finish_llm_call", lambda decision, **kw: calls.append(kw))
    monkeypatch.setattr(
        pep, "finish_llm_call_in_background", lambda decision, **kw: calls.append(kw)
    )
    return calls


@pytest.fixture
def exporter(monkeypatch):
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(CostAnnotatingProcessor(pricing_table=TABLE))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(traccia, "_global_tracer_provider", provider)
    yield exporter
    provider.shutdown()


# -- Anthropic ----------------------------------------------------------------


class FakeSpan:
    def __init__(self):
        self.attributes = {}

    def set_attribute(self, key, value):
        self.attributes[key] = value


def _anthropic_response(**usage: Any):
    return types.SimpleNamespace(
        usage=types.SimpleNamespace(**usage), stop_reason="end_turn"
    )


def _record_anthropic(resp):
    span, settles = FakeSpan(), []
    anthropic_mod._record_response(
        span, resp, "claude-opus-4-1", 0.0, None, settle=lambda d, **kw: settles.append(kw)
    )
    return span, settles


def test_anthropic_cache_reads_and_writes_are_recorded_and_priced():
    span, settles = _record_anthropic(
        _anthropic_response(
            input_tokens=20,
            output_tokens=5,
            cache_read_input_tokens=50_000,
            cache_creation_input_tokens=1_000,
        )
    )

    assert span.attributes["llm.usage.prompt_tokens"] == 20
    assert span.attributes["llm.usage.cache_read_tokens"] == 50_000
    assert span.attributes["llm.usage.cache_write_tokens"] == 1_000
    expected = (
        20 * 0.015 / 1000
        + 5 * 0.075 / 1000
        + 50_000 * 0.0015 / 1000
        + 1_000 * 0.01875 / 1000
    )
    assert settles == [{"actual_usd": pytest.approx(expected)}]


@pytest.mark.parametrize("cache_read,cache_write", [(None, None), (0, 0)])
def test_anthropic_without_cache_tokens_is_unchanged(cache_read, cache_write):
    span, settles = _record_anthropic(
        _anthropic_response(
            input_tokens=20,
            output_tokens=5,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_write,
        )
    )

    assert "llm.usage.cache_read_tokens" not in span.attributes
    assert "llm.usage.cache_write_tokens" not in span.attributes
    assert settles == [{"actual_usd": pytest.approx(20 * 0.015 / 1000 + 5 * 0.075 / 1000)}]


def test_anthropic_one_hour_cache_writes_are_priced_at_their_own_rate():
    span, settles = _record_anthropic(
        _anthropic_response(
            input_tokens=20,
            output_tokens=5,
            cache_creation_input_tokens=1_000,
            cache_creation=types.SimpleNamespace(
                ephemeral_5m_input_tokens=600, ephemeral_1h_input_tokens=400
            ),
        )
    )

    assert span.attributes["llm.usage.cache_write_tokens"] == 1_000
    assert span.attributes["llm.usage.cache_write_1h_tokens"] == 400
    expected = (
        20 * 0.015 / 1000
        + 5 * 0.075 / 1000
        + 600 * 0.01875 / 1000
        + 400 * 0.03 / 1000
    )
    assert settles == [{"actual_usd": pytest.approx(expected)}]


def test_anthropic_one_hour_cache_writes_fall_back_to_twice_the_input_rate(monkeypatch):
    table = {
        "claude-opus-4-1": {
            k: v for k, v in TABLE["claude-opus-4-1"].items() if k != "cache_write_1h"
        }
    }
    monkeypatch.setattr(
        cost_resolver, "get_resolver", lambda: types.SimpleNamespace(pricing_table=table)
    )
    span, settles = _record_anthropic(
        _anthropic_response(
            input_tokens=20,
            output_tokens=5,
            cache_creation_input_tokens=1_000,
            cache_creation=types.SimpleNamespace(
                ephemeral_5m_input_tokens=600, ephemeral_1h_input_tokens=400
            ),
        )
    )

    expected = (
        20 * 0.015 / 1000
        + 5 * 0.075 / 1000
        + 600 * 0.01875 / 1000
        + 400 * 2 * 0.015 / 1000
    )
    assert settles == [{"actual_usd": pytest.approx(expected)}]


def test_anthropic_input_metric_counts_cached_tokens(monkeypatch):
    seen = {}
    monkeypatch.setattr(anthropic_mod, "_record_llm_metrics", lambda **kw: seen.update(kw))
    _record_anthropic(
        _anthropic_response(
            input_tokens=20,
            output_tokens=5,
            cache_read_input_tokens=50_000,
            cache_creation_input_tokens=1_000,
        )
    )

    assert seen["input_tokens"] == 51_020
    assert seen["output_tokens"] == 5


def test_cost_processor_prices_one_hour_cache_writes():
    span = FakeSpan()
    span.attributes.update(
        {
            "llm.model": "claude-opus-4-1",
            "llm.vendor": "anthropic",
            "llm.usage.prompt_tokens": 20,
            "llm.usage.completion_tokens": 5,
            "llm.usage.cache_write_tokens": 1_000,
            "llm.usage.cache_write_1h_tokens": 400,
        }
    )
    CostAnnotatingProcessor(pricing_table=TABLE).on_end(span)

    expected = (
        20 * 0.015 / 1000
        + 5 * 0.075 / 1000
        + 600 * 0.01875 / 1000
        + 400 * 0.03 / 1000
    )
    assert span.attributes["llm.cost.usd"] == pytest.approx(expected)


# -- OpenAI -------------------------------------------------------------------


def _httpx():
    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    return httpx


def _chat_body(usage):
    return {
        "id": "chatcmpl-fixture",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o-mini",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ],
        "usage": usage,
    }


@pytest.fixture
def chat_client(monkeypatch):
    openai = pytest.importorskip("openai")
    from openai.resources.chat.completions import Completions

    monkeypatch.setattr(openai_mod, "_patched", False)
    monkeypatch.setattr(openai_mod, "_responses_patched", True)  # not under test here
    monkeypatch.setattr(Completions, "create", Completions.create)
    assert openai_mod.patch_openai()
    httpx = _httpx()

    def make(usage):
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json=_chat_body(usage)))
        return openai.OpenAI(
            api_key="fixture-key",
            base_url="https://provider.invalid/v1",
            http_client=httpx.Client(transport=transport),
        )

    return make


def _chat(client):
    with client:
        client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}]
        )


def test_openai_chat_prices_cached_prompt_tokens_at_the_cached_rate(chat_client, exporter, settled):
    _chat(
        chat_client(
            {
                "prompt_tokens": 1000,
                "completion_tokens": 100,
                "total_tokens": 1100,
                "prompt_tokens_details": {"cached_tokens": 800},
            }
        )
    )

    (span,) = exporter.get_finished_spans()
    assert span.attributes["llm.usage.prompt_tokens"] == 200
    assert span.attributes["llm.usage.cache_read_tokens"] == 800
    assert span.attributes["llm.usage.completion_tokens"] == 100
    assert span.attributes["llm.usage.total_tokens"] == 1100
    assert span.attributes["llm.cost.usd"] == pytest.approx(OPENAI_COST)
    assert settled == [{"actual_usd": pytest.approx(OPENAI_COST)}]


@pytest.mark.parametrize("details", [None, {"cached_tokens": 0}, {"cached_tokens": None}])
def test_openai_chat_without_cached_tokens_is_unchanged(chat_client, exporter, settled, details):
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
    if details is not None:
        usage["prompt_tokens_details"] = details
    _chat(chat_client(usage))

    (span,) = exporter.get_finished_spans()
    assert span.attributes["llm.usage.prompt_tokens"] == 1000
    assert "llm.usage.cache_read_tokens" not in span.attributes
    full = 1000 * 0.00015 / 1000 + 100 * 0.0006 / 1000
    assert span.attributes["llm.cost.usd"] == pytest.approx(full)
    assert settled == [{"actual_usd": pytest.approx(full)}]


def test_cached_count_is_capped_at_the_prompt_count():
    usage = {"prompt_tokens_details": {"cached_tokens": 5000}}
    assert openai_mod._cached_prompt_tokens(usage, "prompt_tokens_details", 1000) == 1000
    assert openai_mod._cached_prompt_tokens(usage, "prompt_tokens_details", None) == 0
    bad = {"prompt_tokens_details": {"cached_tokens": True}}
    assert openai_mod._cached_prompt_tokens(bad, "prompt_tokens_details", 1000) == 0


def test_openai_responses_prices_cached_input_tokens_at_the_cached_rate(
    monkeypatch, exporter, settled
):
    openai = pytest.importorskip("openai")
    try:
        from openai.resources.responses import AsyncResponses
    except ImportError:
        pytest.skip("this openai version has no Responses API")

    monkeypatch.setattr(openai_mod, "_responses_patched", False)
    monkeypatch.setattr(AsyncResponses, "create", AsyncResponses.create)
    assert openai_mod.patch_openai_responses()
    httpx = _httpx()
    body = {
        "id": "resp-fixture",
        "object": "response",
        "created_at": 0,
        "model": "gpt-4o-mini",
        "status": "completed",
        "output": [],
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 100,
            "total_tokens": 1100,
            "input_tokens_details": {"cached_tokens": 800},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }

    async def run():
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
        async with openai.AsyncOpenAI(
            api_key="fixture-key",
            base_url="https://provider.invalid/v1",
            http_client=httpx.AsyncClient(transport=transport),
        ) as client:
            await client.responses.create(model="gpt-4o-mini", input="hi")

    asyncio.run(run())

    (span,) = exporter.get_finished_spans()
    assert span.attributes["llm.usage.prompt_tokens"] == 200
    assert span.attributes["llm.usage.input_tokens"] == 200
    assert span.attributes["llm.usage.cache_read_tokens"] == 800
    assert span.attributes["llm.cost.usd"] == pytest.approx(OPENAI_COST)
    assert len(settled) == 1
    assert settled[0]["actual_usd"] == pytest.approx(OPENAI_COST)
