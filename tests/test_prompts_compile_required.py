"""Regression tests for required variable validation in chat prompt compile_body."""

from __future__ import annotations

import pytest
from traccia.prompts.compile import CompileError, compile_body


def test_compile_body_chat_empty_messages_still_validates_declared_required():
    with pytest.raises(CompileError, match="topic"):
        compile_body(
            "chat",
            {"messages": []},
            {},
            declared=[{"name": "topic"}],
        )


def test_compile_body_chat_reports_missing_vars_across_all_messages():
    body = {
        "messages": [
            {"role": "system", "content": "Hello {{first}}"},
            {"role": "user", "content": "Topic: {{second}}"},
        ]
    }
    with pytest.raises(CompileError) as exc_info:
        compile_body("chat", body, {}, declared=[{"name": "first"}])
    msg = str(exc_info.value)
    assert "first" in msg
    assert "second" in msg
