"""Token estimates for text that spells one of the tokenizer's special tokens."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from traccia.processors import token_counter
from traccia.processors.token_counter import (
    TokenCountingProcessor,
    estimate_openai_chat_prompt_tokens_with_source,
)

tiktoken = pytest.importorskip("tiktoken")

PROMPT = "What does <|endoftext|> do?"


@pytest.fixture(autouse=True)
def byte_encoding(monkeypatch):
    """A tiktoken encoding with one token per byte, so no vocabulary is downloaded."""
    encoding = tiktoken.Encoding(
        name="bytes",
        pat_str=r"[\s\S]",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={"<|endoftext|>": 256},
    )
    monkeypatch.setattr(token_counter, "_encoding_for_model", lambda model: encoding)


def test_special_token_in_prompt_and_completion_is_counted_as_text():
    attributes = {
        "llm.model": "gpt-4o",
        "llm.prompt": PROMPT,
        "llm.completion": "<|endoftext|>",
    }
    span = SimpleNamespace(attributes=attributes, set_attribute=attributes.__setitem__)

    TokenCountingProcessor().on_end(span)

    assert attributes["llm.usage.prompt_tokens"] == len(PROMPT)
    assert attributes["llm.usage.completion_tokens"] == len("<|endoftext|>")
    assert attributes["llm.usage.source"] == "estimated.tiktoken"


def test_special_token_in_a_chat_message_does_not_raise():
    messages = [{"role": "user", "content": PROMPT}]
    # 3 tokens per message and 3 for the reply on top of the text.
    expected = 3 + len("user") + len(PROMPT) + 3
    assert estimate_openai_chat_prompt_tokens_with_source(messages, "gpt-4o") == (
        expected,
        "estimated.tiktoken_chat",
    )
