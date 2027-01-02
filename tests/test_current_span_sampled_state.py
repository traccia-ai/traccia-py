import asyncio
import json

import pytest
from opentelemetry import context as context_api
from opentelemetry import trace

from traccia.context.context import get_current_span
from traccia.exporter.file_exporter import FileExporter
from traccia.processors.sampler import Sampler
from traccia.tracer.provider import SpanProcessor, TracerProvider
from traccia.tracer.span import SpanStatus


class _Collector(SpanProcessor):
    def __init__(self):
        self.spans = []

    def on_ended(self, span):
        self.spans.append(span)


def _setup(sample_rate=1.0):
    provider = TracerProvider()
    provider.set_sampler(Sampler(sample_rate))
    collector = _Collector()
    provider.add_span_processor(collector)
    return provider, collector


@pytest.mark.parametrize("lookup", ["context", "tracer"])
@pytest.mark.parametrize("sample_rate", [0.0, 1.0])
def test_current_child_span_preserves_parent_and_start_time(lookup, sample_rate):
    provider, _ = _setup(sample_rate)
    tracer = provider.get_tracer("test")
    try:
        root = tracer.start_span("root", start_time_ns=1000)
        child = tracer.start_span("child", parent=root, start_time_ns=2000)
        with child:
            current = (
                get_current_span() if lookup == "context" else tracer.get_current_span()
            )
            assert current.parent_span_id == root.context.span_id
            assert current.start_time_ns == 2000
        root.end()
    finally:
        provider.shutdown()


@pytest.mark.parametrize("lookup", ["context", "tracer"])
def test_error_recorded_on_current_span_is_exported(lookup, tmp_path):
    provider, collector = _setup()
    tracer = provider.get_tracer("test")
    try:
        with tracer.start_as_current_span("operation"):
            current = (
                get_current_span() if lookup == "context" else tracer.get_current_span()
            )
            current.record_exception(ValueError("handled failure"))

        path = tmp_path / "traces.jsonl"
        assert FileExporter(str(path)).export(collector.spans)
        (exported,) = json.loads(path.read_text(encoding="utf-8"))["scopeSpans"][0][
            "spans"
        ]
        assert exported["status"] == {"code": 2, "message": "handled failure"}
        assert [event["name"] for event in exported["events"]] == ["exception"]
    finally:
        provider.shutdown()


@pytest.mark.parametrize("lookup", ["context", "tracer"])
def test_ending_current_child_exports_original_hierarchy_once(lookup):
    provider, collector = _setup()
    tracer = provider.get_tracer("test")
    try:
        root = tracer.start_span("root", start_time_ns=1000)
        child = tracer.start_span("child", parent=root, start_time_ns=2000)
        with child:
            current = (
                get_current_span() if lookup == "context" else tracer.get_current_span()
            )
            current.set_status(SpanStatus.ERROR, "failed")
            current.end(end_time_ns=3000)
        root.end()

        children = [span for span in collector.spans if span.name == "child"]
        assert len(children) == 1
        assert children[0].parent_span_id == root.context.span_id
        assert children[0].start_time_ns == 2000
        assert children[0].status == SpanStatus.ERROR
        assert len(collector.spans) == 2
    finally:
        provider.shutdown()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("sample_rate", [0.0, 1.0])
def test_nested_current_span_detaches_and_isolates_repeated_requests(
    asynchronous, sample_rate
):
    provider, _ = _setup(sample_rate)
    tracer = provider.get_tracer("test")
    outer_root = tracer.start_span("parent")

    def following(previous):
        next_span = tracer.start_span("following")
        try:
            assert next_span.parent_span_id is None
            assert next_span.context.trace_id != previous.context.trace_id
            assert not trace.get_current_span().get_span_context().is_valid
            return next_span.context.trace_id
        finally:
            next_span.end()

    async def run():
        traces = []
        for i in range(5):
            request = tracer.start_as_current_span(f"request-{i}")
            if asynchronous:
                async with request:
                    current = get_current_span()
                    assert current is request
                    async with current as nested:
                        assert nested is request
            else:
                with request:
                    current = get_current_span()
                    assert current is request
                    with current as nested:
                        assert nested is request
            following(request)
            traces.append(request.context.trace_id)
        assert len(set(traces)) == 5

    token = context_api.attach(context_api.Context())
    try:
        asyncio.run(run())
        with outer_root:
            child = tracer.start_as_current_span("child")
            with child, get_current_span():
                pass
            # Leaving a child must still restore its parent.
            assert trace.get_current_span() is outer_root._otel_span
            sibling = tracer.start_span("sibling")
            assert sibling.parent_span_id == outer_root.context.span_id
            sibling.end()
        assert not trace.get_current_span().get_span_context().is_valid
    finally:
        context_api.detach(token)
        outer_root.end()
        provider.shutdown()
