"""Incoming trace-context headers are matched case-insensitively (RFC 9110)."""

from traccia.context import (
    extract_trace_context,
    extract_traceparent,
    extract_tracestate,
)
from traccia.instrumentation.http_server import extract_parent_context

TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
SPAN_ID = "00f067aa0ba902b7"


def test_extract_traceparent_accepts_capitalized_header():
    for name in ("traceparent", "Traceparent", "TRACEPARENT"):
        context = extract_traceparent({name: TRACEPARENT})
        assert context is not None, name
        assert context.trace_id == TRACE_ID
        assert context.span_id == SPAN_ID
        assert context.trace_flags == 1


def test_extract_trace_context_accepts_capitalized_headers():
    headers = {"Traceparent": TRACEPARENT, "Tracestate": "vendor=1"}

    assert extract_tracestate(headers) == "vendor=1"

    context = extract_trace_context(headers)
    assert context is not None
    assert context.trace_id == TRACE_ID
    assert context.span_id == SPAN_ID
    assert context.trace_state == "vendor=1"


def test_server_span_parent_found_with_capitalized_header():
    context = extract_parent_context({"Traceparent": TRACEPARENT})
    assert context is not None
    assert context.trace_id == TRACE_ID
    assert context.span_id == SPAN_ID


def test_unrelated_and_missing_headers_still_give_no_parent():
    assert extract_traceparent({}) is None
    assert extract_trace_context({"X-Request-Id": "abc"}) is None
    assert extract_traceparent({"Traceparent": "not-a-traceparent"}) is None


def test_exact_header_name_wins_over_other_cases():
    for headers in (
        {"traceparent": TRACEPARENT, "Traceparent": "bad"},
        {"Traceparent": "bad", "traceparent": TRACEPARENT},
        {"Traceparent": TRACEPARENT, "TRACEPARENT": "bad"},
    ):
        for extract in (extract_traceparent, extract_trace_context):
            context = extract(headers)
            assert context is not None, headers
            assert context.trace_id == TRACE_ID

    assert extract_tracestate({"Tracestate": "a=1", "tracestate": "b=2"}) == "b=2"
