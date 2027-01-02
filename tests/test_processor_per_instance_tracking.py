"""BatchSpanProcessor and RateLimitingSpanProcessor must track spans per instance."""

from __future__ import annotations

from traccia.processors.batch_processor import BatchSpanProcessor
from traccia.processors.rate_limiter import RateLimitingSpanProcessor
from traccia.tracer import TracerProvider


class _CollectingExporter:
    def __init__(self) -> None:
        self.exported_names: list[str] = []

    def export(self, spans) -> bool:
        self.exported_names.extend(span.name for span in spans)
        return True


class _RecordingProcessor:
    def __init__(self) -> None:
        self.on_end_names: list[str] = []
        self.on_ended_names: list[str] = []

    def on_end(self, span) -> None:
        self.on_end_names.append(span.name)

    def on_ended(self, span) -> None:
        self.on_ended_names.append(span.name)


def _batch(exporter: _CollectingExporter) -> BatchSpanProcessor:
    return BatchSpanProcessor(exporter, schedule_delay_millis=60_000)


def test_two_batch_processors_both_export_same_span():
    e1, e2 = _CollectingExporter(), _CollectingExporter()
    p1, p2 = _batch(e1), _batch(e2)
    provider = TracerProvider()
    provider.add_span_processor(p1)
    provider.add_span_processor(p2)

    provider.get_tracer("test").start_span("shared").end()
    p1.shutdown()
    p2.shutdown()

    assert e1.exported_names == ["shared"]
    assert e2.exported_names == ["shared"]


def test_two_batch_processors_both_export_already_ended_span():
    e1, e2 = _CollectingExporter(), _CollectingExporter()
    p1, p2 = _batch(e1), _batch(e2)
    span = TracerProvider().get_tracer("test").start_span("ended")
    span.end()

    p1.on_end(span)
    p2.on_end(span)
    p1.shutdown()
    p2.shutdown()

    assert e1.exported_names == ["ended"]
    assert e2.exported_names == ["ended"]


def test_single_batch_processor_still_deduplicates_span():
    exporter = _CollectingExporter()
    batch = _batch(exporter)
    span = TracerProvider().get_tracer("test").start_span("once")
    span.end()

    batch.on_end(span)
    batch.on_ended(span)
    batch.on_end(span)
    batch.shutdown()

    assert exporter.exported_names == ["once"]


def test_rate_limiter_drop_is_not_bypassed_by_sibling_admission():
    d1, d2 = _RecordingProcessor(), _RecordingProcessor()
    rl1 = RateLimitingSpanProcessor(
        next_processor=d1, max_spans_per_second=100.0, max_block_ms=0
    )
    rl2 = RateLimitingSpanProcessor(
        next_processor=d2, max_spans_per_second=1.0, max_block_ms=0
    )
    rl2.rate_limiter._tokens = 0.0

    provider = TracerProvider()
    provider.add_span_processor(rl1)
    provider.add_span_processor(rl2)

    provider.get_tracer("test").start_span("guarded").end()

    assert d1.on_end_names == ["guarded"]
    assert d1.on_ended_names == ["guarded"]
    assert d2.on_end_names == []
    assert d2.on_ended_names == []


def test_rate_limiter_with_batch_downstream_does_not_export_dropped_span():
    d1 = _RecordingProcessor()
    e2 = _CollectingExporter()
    b2 = _batch(e2)
    rl1 = RateLimitingSpanProcessor(
        next_processor=d1, max_spans_per_second=100.0, max_block_ms=0
    )
    rl2 = RateLimitingSpanProcessor(
        next_processor=b2, max_spans_per_second=1.0, max_block_ms=0
    )
    rl2.rate_limiter._tokens = 0.0

    provider = TracerProvider()
    provider.add_span_processor(rl1)
    provider.add_span_processor(rl2)

    provider.get_tracer("test").start_span("limited").end()
    rl1.shutdown()
    rl2.shutdown()

    assert d1.on_end_names == ["limited"]
    assert d1.on_ended_names == ["limited"]
    assert e2.exported_names == []


def test_rate_limiter_with_two_batch_processors_only_exports_admitted():
    e1, e2 = _CollectingExporter(), _CollectingExporter()
    b1, b2 = _batch(e1), _batch(e2)
    rl1 = RateLimitingSpanProcessor(
        next_processor=b1, max_spans_per_second=100.0, max_block_ms=0
    )
    rl2 = RateLimitingSpanProcessor(
        next_processor=b2, max_spans_per_second=100.0, max_block_ms=0
    )

    provider = TracerProvider()
    provider.add_span_processor(rl1)
    provider.add_span_processor(rl2)

    provider.get_tracer("test").start_span("both").end()
    rl1.shutdown()
    rl2.shutdown()

    assert e1.exported_names == ["both"]
    assert e2.exported_names == ["both"]
