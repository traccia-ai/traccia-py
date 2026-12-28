"""Token estimates for calls whose response reported no usage."""

from __future__ import annotations

import pytest
import traccia.processors.token_counter as tc
from traccia.governance.pep import estimate_prompt_tokens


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
        ("오늘 날씨가 좋네요", 11),
        ("ภาษาไทย", 7),
        ("ພາສາລາວ", 10),
        ("ភាសាខ្មែរ", 10),
        ("မြန်မာစာ", 9),
        ("नमस्ते दुनिया", 11),
        ("ｶﾀｶﾅ𠀀𠀁", 6),
        ("SDKภาษาไทยOpenAI", 9),
        ("ภาษาไทย OpenAI SDK", 9),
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


def test_policy_estimate_uses_script_counts_and_keeps_character_floor():
    assert estimate_prompt_tokens({"messages": [{"role": "user", "content": "SDKภาษาไทย"}]}) == 8
    assert estimate_prompt_tokens({"messages": [{"role": "user", "content": "a" * 40}]}) == 10
