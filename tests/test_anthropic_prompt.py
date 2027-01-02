"""Anthropic Messages spans record the request text as llm.prompt, as OpenAI and Groq spans do."""

import asyncio
from types import SimpleNamespace

import pytest

from instrumentation.anthropic import _span_attributes, patch_anthropic
from tests.test_anthropic_patch import fake_sdk, tracer  # noqa: F401 (fixtures)

MESSAGES = [
    {"role": "user", "content": "What is the weather in Paris?"},
    # An earlier reply sent back as history: the SDK's own block objects.
    {
        "role": "assistant",
        "content": [
            SimpleNamespace(type="thinking", thinking="The user wants..."),
            SimpleNamespace(type="text", text="Let me check."),
            SimpleNamespace(type="tool_use", id="toolu_1", name="weather", input={"city": "Paris"}),
        ],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18 C"}]},
    {
        "role": "user",
        "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0K"}},
            {"type": "text", "text": "And in the place on this photo?"},
        ],
    },
]
PROMPT = (
    "system: Be brief.\n"
    "user: What is the weather in Paris?\n"
    "assistant: Let me check.\n"
    "user: And in the place on this photo?"
)


@pytest.mark.parametrize("client", ["Messages", "AsyncMessages"])
@pytest.mark.parametrize("system", ["Be brief.", [{"type": "text", "text": "Be brief."}]])
def test_span_records_system_and_message_text(fake_sdk, tracer, client, system):  # noqa: F811
    patch_anthropic()
    reply = getattr(fake_sdk, client)().create(model="claude-x", max_tokens=5, system=system, messages=MESSAGES)
    if client == "AsyncMessages":
        asyncio.run(reply)
    (span,) = tracer.spans
    assert span.attributes["llm.prompt"] == PROMPT


def test_messages_given_as_an_iterator_are_left_for_the_request():
    messages = iter(MESSAGES)
    assert "llm.prompt" not in _span_attributes({"model": "claude-x", "messages": messages})
    assert list(messages) == MESSAGES


def test_request_without_text_records_no_prompt():
    messages = [{"role": "user", "content": [{"type": "image", "source": {}}]}]
    assert "llm.prompt" not in _span_attributes({"model": "claude-x", "messages": messages})


def test_streamed_request_records_no_prompt():
    """Its span has no usage, so a prompt would be priced as if it were the whole call."""
    assert "llm.prompt" not in _span_attributes({"model": "claude-x", "messages": MESSAGES, "stream": True})
