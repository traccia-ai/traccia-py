"""Regression tests: exact_match and contains must not crash on non-JSON-serializable values."""

from __future__ import annotations

import datetime
import json

import pytest
from traccia.eval.builtins import _normalize_text, run_builtin_scorer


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


def test_mixed_type_dict_keys_are_order_independent():
    output = {"a": 1, 2: "b"}
    expected = {2: "b", "a": 1}
    assert _normalize_text(output) == '{"2": "b", "a": 1}'
    assert run_builtin_scorer("exact_match", output=output, expected=expected)["passed"]
    assert list(output) == ["a", 2]


def test_nested_mixed_type_dict_keys_are_normalized():
    created = datetime.datetime(2020, 1, 1)
    output = {"outer": [{"z": created, 3: "x"}, ({"a": 1, None: "y"},)]}
    expected = {"outer": [{3: "x", "z": created}, ({None: "y", "a": 1},)]}
    assert _normalize_text(output) == _normalize_text(expected)
    assert run_builtin_scorer("exact_match", output=output, expected=expected)["passed"]
    assert run_builtin_scorer(
        "contains", output=output, expected='{"3": "x", "z": "2020-01-01 00:00:00"}'
    )["passed"]


def test_bool_none_and_other_dict_keys_use_json_rules():
    output = {True: 1, False: 2, None: 3, "a": 4, 1.5: 5, (1, 2): 6}
    expected = {
        "(1, 2)": 6,
        "1.5": 5,
        "a": 4,
        "false": 2,
        "null": 3,
        "true": 1,
    }
    assert json.loads(_normalize_text(output)) == expected
    assert run_builtin_scorer("exact_match", output=output, expected=expected)["passed"]


def test_shared_nested_values_are_not_treated_as_cycles():
    shared = {"a": 1, 2: "b"}
    assert _normalize_text([shared, shared]) == (
        '[{"2": "b", "a": 1}, {"2": "b", "a": 1}]'
    )


@pytest.mark.parametrize("kind", ["dict", "list"])
def test_circular_references_fall_back_to_string(kind):
    if kind == "dict":
        value = {"a": 1}
        value["self"] = value
    else:
        value = []
        value.append(value)
    assert _normalize_text(value) == str(value).strip()
    assert run_builtin_scorer("exact_match", output=value, expected=value)["passed"]
