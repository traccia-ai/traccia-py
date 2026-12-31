"""Regression tests for strict RFC 8259 validation in the json_valid builtin scorer."""

from __future__ import annotations

import pytest
from traccia.eval.builtins import run_builtin_scorer


@pytest.mark.parametrize(
    "raw",
    [
        '{"score": NaN}',
        '{"score": Infinity}',
        '{"score": -Infinity}',
        "[NaN]",
        "[Infinity, -Infinity]",
    ],
)
def test_json_valid_rejects_nonfinite_json_constants_in_strings(raw):
    res = run_builtin_scorer("json_valid", output=raw)
    assert res["passed"] is False
    assert res["reason"] == "parse_error"
    assert res["score"] == 0.0


@pytest.mark.parametrize(
    "value",
    [
        {"score": float("nan")},
        {"score": float("inf")},
        {"score": float("-inf")},
        [1, float("nan")],
        {"bad": object()},
    ],
)
def test_json_valid_rejects_non_json_serializable_dict_or_list(value):
    res = run_builtin_scorer("json_valid", output=value)
    assert res["passed"] is False
    assert res["reason"] == "not_json"
    assert res["score"] == 0.0


def test_json_valid_accepts_valid_strings_dicts_and_lists():
    assert run_builtin_scorer("json_valid", output='{"ok": true, "n": 1.5}')["passed"] is True
    assert run_builtin_scorer("json_valid", output='[1, "a", null]')["passed"] is True
    assert run_builtin_scorer("json_valid", output={"ok": True, "n": 1.5})["passed"] is True
    assert run_builtin_scorer("json_valid", output=[1, "a", None])["passed"] is True
