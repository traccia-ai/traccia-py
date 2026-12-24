"""Inline dataset rows keep explicit ids like 0 while generating UUIDs for missing or blank ids."""

from __future__ import annotations

import uuid

from traccia.eval.evaluate import _normalize_inline_rows
from traccia.eval.gate import report_from_rows


def test_normalize_inline_rows_preserves_zero_id():
    rows = _normalize_inline_rows([{"id": 0, "input": {"x": 1}, "expected": "ok"}])
    assert [row["id"] for row in rows] == ["0"]


def test_normalize_inline_rows_generates_uuids_for_missing_none_and_blank_ids():
    rows = _normalize_inline_rows(
        [
            {"input": {"x": 1}, "expected": "ok"},
            {"id": None, "input": {"x": 2}, "expected": "ok"},
            {"id": "", "input": {"x": 3}, "expected": "ok"},
            {"id": "", "input": {"x": 4}, "expected": "ok"},
        ]
    )
    ids = [row["id"] for row in rows]
    for item_id in ids:
        assert str(uuid.UUID(item_id)) == item_id
    assert len(set(ids)) == 4


def test_multiple_blank_inline_ids_do_not_trigger_duplicate_score():
    rows = _normalize_inline_rows(
        [
            {"id": "", "input": {"x": 1}, "expected": "ok"},
            {"id": "", "input": {"x": 2}, "expected": "ok"},
        ]
    )
    result_rows = [
        {
            "item_id": row["id"],
            "panels": [
                {"scores": [{"name": "exact_match", "passed": True, "score": 1.0}]}
            ],
        }
        for row in rows
    ]
    report = report_from_rows(result_rows, scorers=["exact_match"])
    assert report[0]["duplicate"] is False
    assert report[0]["completed"] == 2
    assert report[0]["missing"] == 0


def test_zero_inline_id_matches_gate_item_ids():
    rows = _normalize_inline_rows([{"id": 0, "input": {"x": 1}, "expected": "ok"}])
    # evaluate() stamps result rows with str(row["id"]).
    result_rows = [
        {
            "item_id": row["id"],
            "panels": [
                {"scores": [{"name": "exact_match", "passed": True, "score": 1.0}]}
            ],
        }
        for row in rows
    ]
    report = report_from_rows(result_rows, scorers=["exact_match"], item_ids=[0])
    assert report[0]["missing"] == 0
    assert report[0]["completed"] == 1
