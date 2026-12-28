"""Round trips through the public trace context helpers and OpenTelemetry."""

import pytest
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from opentelemetry.trace import get_current_span

from traccia.context.propagators import (
    extract_trace_context,
    extract_traceparent,
    format_traceparent,
    inject_traceparent,
    inject_tracestate,
    parse_traceparent,
)
from traccia.tracer.span_context import SpanContext


TRACE_ID = "0af7651916cd43dd8448eb211c80319c"
SPAN_ID = "b7ad6b7169203331"


@pytest.mark.parametrize("flags", [0, 1, 2, 3])
def test_flag_bits_survive_parse_and_reinjection(flags):
    value = f"00-{TRACE_ID}-{SPAN_ID}-{flags:02x}"
    incoming = {"Traceparent": value, "Tracestate": "vendor=one"}
    context = extract_trace_context(incoming)
    assert context.trace_flags == flags
    assert extract_traceparent(incoming).trace_flags == flags
    assert format_traceparent(parse_traceparent(value)) == value

    outgoing = {}
    inject_traceparent(outgoing, context)
    assert outgoing["traceparent"] == value
    otel = TraceContextTextMapPropagator().extract(outgoing)
    assert int(get_current_span(otel).get_span_context().trace_flags) == flags


@pytest.mark.parametrize("existing", [False, True])
def test_inject_tracestate_only_updates_state(existing):
    headers = {"other": "unchanged"}
    if existing:
        child = SpanContext(trace_id=TRACE_ID, span_id="1234567890abcdef")
        inject_traceparent(headers, child)
    before = headers.copy()
    parent = SpanContext(trace_id=TRACE_ID, span_id=SPAN_ID, trace_state="vendor=one")
    inject_tracestate(headers, parent)
    assert headers == {**before, "tracestate": "vendor=one"}


@pytest.mark.parametrize("state", [None, "", "no-equals"])
def test_missing_or_invalid_state_leaves_headers_alone(state):
    headers = {"traceparent": f"00-{TRACE_ID}-{SPAN_ID}-03", "tracestate": "vendor=old"}
    before = headers.copy()
    inject_tracestate(headers, SpanContext(trace_id=TRACE_ID, span_id=SPAN_ID, trace_state=state))
    assert headers == before


def test_replace_existing_state_using_carrier_spelling():
    headers = {"TraceState": "vendor=old", "TraceParent": f"00-{TRACE_ID}-{SPAN_ID}-03"}
    before = headers.copy()
    context = SpanContext(trace_id=TRACE_ID, span_id=SPAN_ID, trace_state="vendor=new")
    inject_tracestate(headers, context)
    assert headers == {**before, "TraceState": "vendor=new"}
