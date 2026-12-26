"""Token estimates for calls whose response reported no usage."""

from __future__ import annotations

import pytest
import traccia.processors.token_counter as tc


@pytest.fixture(autouse=True)
def no_tokenizer(monkeypatch):
    """As for a Claude or Gemini model, which tiktoken does not know."""
    monkeypatch.setattr(tc, "_count_with_tiktoken", lambda text, model=None: None)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("今天天气很好", 6),
        ("今日はいい天気", 7),
        ("用 Python 写代码", 5),
        ("The weather is nice today.", 5),
        ("  one\ttwo\n\nthree ", 3),
        ("오늘 날씨가 좋네요", 3),
        ("", 0),
    ],
)
def test_estimate_without_tokenizer(text, expected):
    assert tc.estimate_tokens_from_text(text) == expected
    assert tc.estimate_tokens_from_text_with_source(text) == (expected, "estimated.heuristic")


def test_chat_estimate_without_tiktoken(monkeypatch):
    monkeypatch.setattr(tc, "tiktoken", None)
    messages = [{"role": "user", "content": "今天天气很好"}]
    assert tc.estimate_openai_chat_prompt_tokens_with_source(messages) == (7, "estimated.chat_heuristic")
