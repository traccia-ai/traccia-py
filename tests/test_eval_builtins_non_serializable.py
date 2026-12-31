"""Regression tests: exact_match and contains must not crash on non-JSON-serializable values."""

from __future__ import annotations

import datetime

import pytest
from traccia.eval.builtins import run_builtin_scorer


@pytest.mark.parametrize("scorer", ["exact_match", "contains"])
def test_dict_with_datetime_does_not_raise(scorer):
    value = {"created": datetime.datetime(2020, 1, 1, 12, 0)}
    result = run_builtin_scorer(scorer, output=value, expected=value)
    assert result["passed"] is True
    assert result["score"] == 1.0


@pytest.mark.parametrize("scorer", ["exact_match", "contains"])
def test_list_with_non_serializable_object_does_not_raise(scorer):
    value = [object()]
    result = run_builtin_scorer(scorer, output=value, expected="nothing matches this")
    assert result["passed"] is False
    assert result["score"] == 0.0


def test_datetime_dict_mismatch_is_still_a_mismatch():
    result = run_builtin_scorer(
        "exact_match",
        output={"created": datetime.datetime(2020, 1, 1)},
        expected={"created": datetime.datetime(2021, 1, 1)},
    )
    assert result["passed"] is False
    assert result["reason"] == "mismatch"
