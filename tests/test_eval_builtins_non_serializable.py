"""Regression tests: exact_match and contains must not crash on non-JSON-serializable values."""

from __future__ import annotations

import datetime
import importlib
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

@pytest.mark.parametrize("scorer", ["exact_match", "contains"])
@pytest.mark.parametrize("kind", ["dict", "list"])
@pytest.mark.parametrize("matches", [True, False])
def test_evaluate_scores_original_non_serializable_output(
    monkeypatch, scorer, kind, matches
):
    evaluate_module = importlib.import_module("traccia.eval.evaluate")
    monkeypatch.setattr(evaluate_module, "_ensure_eval_tracing", lambda **kwargs: False)
    created = datetime.datetime(2020, 1, 1)
    other = datetime.datetime(2021, 1, 1)
    output = {"d": created} if kind == "dict" else [created]
    actual_expected = created if matches else other
    expected = {"d": actual_expected} if kind == "dict" else [actual_expected]
    custom_outputs = []

    def custom(*, output, **kwargs):
        custom_outputs.append(output)
        return True

    result = evaluate_module.evaluate(
        "non-serializable",
        data=[{"input": {}, "expected": expected}],
        task=lambda inp: output,
        scorers=[scorer, custom],
        persist=False,
        progress=False,
    )

    assert result.errors == []
    panel = result.rows[0]["panels"][0]
    scored = panel["scores"][0]
    assert scored["status"] == "judged"
    assert scored["passed"] is matches
    assert scored["score"] == (1.0 if matches else 0.0)
    assert panel["output"] == str(output)
    assert custom_outputs == [str(output)]
    json.dumps(panel)

@pytest.mark.parametrize("scorer", ["exact_match", "contains", "json_valid"])
def test_evaluate_platform_builtin_and_remote_outputs(monkeypatch, scorer):
    evaluate_module = importlib.import_module("traccia.eval.evaluate")
    monkeypatch.setattr(evaluate_module, "_ensure_eval_tracing", lambda **kwargs: False)
    output = {"d": datetime.datetime(2020, 1, 1)}

    def fetch_scorer(name, **kwargs):
        return {
            "id": name,
            "name": name,
            "type": "llm_judge" if name == "remote" else scorer,
        }

    remote_outputs = []

    def score_remote(**kwargs):
        remote_outputs.append(kwargs["output"])
        return {"status": "judged", "passed": True, "score": 1.0}

    monkeypatch.setattr(evaluate_module.eval_client, "fetch_scorer", fetch_scorer)
    monkeypatch.setattr(evaluate_module.eval_client, "score_remote", score_remote)
    result = evaluate_module.evaluate(
        "platform-builtin",
        data=[{"input": {}, "expected": {"d": datetime.datetime(2020, 1, 1)}}],
        task=lambda inp: output,
        scorers=["json_valid", "platform-builtin", "remote"],
        persist=False,
        progress=False,
    )

    assert result.errors == []
    panel = result.rows[0]["panels"][0]
    # json_valid rejects datetime values, which are not valid JSON.
    expected_passes = [False, scorer != "json_valid", True]
    assert [s["passed"] for s in panel["scores"]] == expected_passes
    assert panel["output"] == str(output)
    assert remote_outputs == [str(output)]
