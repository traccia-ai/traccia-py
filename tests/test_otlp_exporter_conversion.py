"""Regression tests for the Traccia-compatible span fallback in OTLPExporter.export."""

from __future__ import annotations

from types import SimpleNamespace

from opentelemetry.exporter.otlp.proto.common._internal.trace_encoder import encode_spans
from opentelemetry.sdk.trace.export import ReadableSpan, SpanExportResult
from opentelemetry.trace import SpanContext, SpanKind

from traccia.exporter.otlp_exporter import OTLPExporter

# conftest's autouse fixture replaces OTLPExporter.export to keep the suite offline;
# capture the real implementation before that patch is applied.
ORIGINAL_EXPORT = OTLPExporter.export


def _traccia_compatible_span():
    return SimpleNamespace(
        context=SimpleNamespace(
            trace_id="a" * 32,
            span_id="b" * 16,
            trace_flags=1,
            trace_state=None,
        ),
        status=SimpleNamespace(value=1),
        status_description=None,
        name="child",
        start_time_ns=1_000_000,
        end_time_ns=2_000_000,
        attributes={},
        events=[],
        parent_span_id="0000000000000001",
    )


def test_fallback_conversion_produces_encodable_parent_span():
    exporter = OTLPExporter(endpoint="http://127.0.0.1:9/v1/traces")
    batches = []

    def _record(batch):
        # The OTel OTLP exporter serializes the batch before sending it.
        encode_spans(batch).SerializePartialToString()
        batches.append(batch)
        return SpanExportResult.SUCCESS

    exporter._otel_exporter.export = _record

    assert ORIGINAL_EXPORT(exporter, [_traccia_compatible_span()]) is True
    assert len(batches) == 1
    assert len(batches[0]) == 1
    span = batches[0][0]
    assert isinstance(span, ReadableSpan)
    assert isinstance(span.parent, SpanContext)
    assert span.parent.span_id == 1
    assert span.kind == SpanKind.INTERNAL
