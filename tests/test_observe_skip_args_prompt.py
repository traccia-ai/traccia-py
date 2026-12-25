"""skip_args also keeps an LLM call's messages/prompt out of llm.prompt."""

import asyncio

import pytest

from traccia import observe
from traccia.instrumentation import decorator
from traccia.tracer import TracerProvider

SECRET = "patient record 4711"


@pytest.fixture
def spans(monkeypatch):
    ended = []

    class Collect:
        def on_end(self, span):
            ended.append(dict(span.attributes))

        def shutdown(self):
            pass

        def force_flush(self, timeout=None):
            pass

    provider = TracerProvider()
    provider.add_span_processor(Collect())
    monkeypatch.setattr(decorator, "_get_tracer", provider.get_tracer)
    return ended


def _call(argument, value, is_async=False, **options):
    if argument == "messages":
        def chat(model, messages):
            return "ok"

        async def achat(model, messages):
            return "ok"
    else:
        def chat(model, prompt):
            return "ok"

        async def achat(model, prompt):
            return "ok"

    if is_async:
        asyncio.run(observe(as_type="llm", **options)(achat)("m1", value))
    else:
        observe(as_type="llm", **options)(chat)("m1", value)


ARGUMENTS = [("messages", [{"role": "user", "content": SECRET}]), ("prompt", SECRET)]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("argument, value", ARGUMENTS)
def test_skipped_argument_is_not_recorded_as_the_prompt(spans, argument, value, is_async):
    _call(argument, value, is_async, skip_args=[argument])

    (attributes,) = spans
    assert SECRET not in str(attributes)
    assert "llm.prompt" not in attributes
    assert attributes["llm.model"] == "m1"


@pytest.mark.parametrize("argument, value", ARGUMENTS)
def test_prompt_is_still_recorded_when_not_skipped(spans, argument, value):
    _call(argument, value, skip_args=["other"])

    (attributes,) = spans
    assert SECRET in str(attributes["llm.prompt"])
