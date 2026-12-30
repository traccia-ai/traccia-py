"""A judge score span keeps usage counts the scorer reported as 0."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from traccia.eval.evaluate import _annotate_score_span


def _attrs(usage: dict) -> dict:
    span = MagicMock()
    _annotate_score_span(
        span,
        {
            "type": "llm_judge",
            "scorer_name": "Helpfulness",
            "passed": True,
            "model": "gpt-4o-mini",
            "usage": usage,
        },
    )
    return {c.args[0]: c.args[1] for c in span.set_attribute.call_args_list}


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": 0, "completion_tokens": 4},
        {"input_tokens": 0, "output_tokens": 4},
    ],
)
def test_zero_prompt_tokens_are_recorded(usage):
    attrs = _attrs(usage)
    assert attrs["llm.usage.prompt_tokens"] == 0
    assert attrs["gen_ai.usage.input_tokens"] == 0
    assert attrs["llm.usage.total_tokens"] == 4


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": 10, "completion_tokens": 0},
        {"input_tokens": 10, "output_tokens": 0},
    ],
)
def test_zero_completion_tokens_are_recorded(usage):
    attrs = _attrs(usage)
    assert attrs["llm.usage.completion_tokens"] == 0
    assert attrs["gen_ai.usage.output_tokens"] == 0
    assert attrs["llm.usage.total_tokens"] == 10


def test_nonzero_usage_is_unchanged():
    attrs = _attrs({"prompt_tokens": 10, "completion_tokens": 4})
    assert attrs["llm.usage.prompt_tokens"] == 10
    assert attrs["llm.usage.completion_tokens"] == 4
    assert attrs["llm.usage.total_tokens"] == 14


def test_missing_usage_records_no_token_counts():
    attrs = _attrs({})
    assert "llm.usage.prompt_tokens" not in attrs
    assert "llm.usage.completion_tokens" not in attrs
    assert "llm.usage.total_tokens" not in attrs
