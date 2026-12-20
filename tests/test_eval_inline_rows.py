"""Inline dataset rows must keep caller-supplied ids, including falsy ones."""

from __future__ import annotations

import uuid

from traccia.eval.evaluate import _normalize_inline_rows
from traccia.eval.gate import report_from_rows


def test_normalize_inline_rows_preserves_falsy_explicit_ids():
    rows = _normalize_inline_rows(
        [
            {"id": 0, "input": {"x": 1}, "expected": "ok"},
            {"id": "", "input": {"x": 2}, "expected": "ok"},
        ]
    )
    assert [row["id"] for row in rows] == ["0", ""]


def test_normalize_inline_rows_generates_uuid_for_missing_id():
    rows = _normalize_inline_rows([{"input": {"x": 1}, "expected": "ok"}])
    assert str(uuid.UUID(rows[0]["id"])) == rows[0]["id"]


def test_falsy_inline_id_matches_gate_item_ids():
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
