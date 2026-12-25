"""Regression tests for the FileExporter JSONL writer."""

from __future__ import annotations

import json
from types import SimpleNamespace

from traccia.exporter.file_exporter import FileExporter
from traccia.tracer.span import SpanStatus


class _StubSpan:
    """Minimal span carrying only the attributes FileExporter._serialize reads."""

    def __init__(self, attributes=None):
        self.context = SimpleNamespace(trace_id="0" * 32, span_id="0" * 16)
        self.tracer = None
        self.parent_span_id = None
        self.name = "stub"
        self.start_time_ns = 1
        self.end_time_ns = 2
        self.attributes = attributes or {}
        self.events = []
        self.status = SpanStatus.UNSET
        self.status_description = None


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_reset_on_start_survives_a_failed_first_export(tmp_path):
    """A swallowed first write must not consume the reset_on_start flag."""
    target = tmp_path / "missing" / "traces.jsonl"
    exporter = FileExporter(file_path=str(target), reset_on_start=True)

    # First export fails: the parent directory does not exist.
    assert exporter.export([_StubSpan()]) is False

    # The directory appears later, with stale content from a previous run.
    target.parent.mkdir()
    target.write_text('{"stale": true}\n', encoding="utf-8")

    assert exporter.export([_StubSpan()]) is True
    assert len(_lines(target)) == 1
    assert "stale" not in _lines(target)[0]


def test_non_finite_attributes_produce_valid_json_lines(tmp_path):
    """Non-finite floats must not leak NaN/Infinity tokens into the JSONL file."""
    target = tmp_path / "traces.jsonl"
    exporter = FileExporter(file_path=str(target), reset_on_start=True)
    span = _StubSpan(attributes={"score": float("nan"), "ratio": float("inf")})
    assert exporter.export([span]) is True
    line = _lines(target)[0]
    json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert "NaN" not in line
    assert "Infinity" not in line
