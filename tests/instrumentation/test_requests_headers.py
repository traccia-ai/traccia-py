"""Regression tests for header handling in instrumentation/requests.py."""

import contextlib
from types import SimpleNamespace

import pytest
import requests

import instrumentation.requests as requests_instrumentation


class _FakeSpan:
    def set_attribute(self, key, value):
        pass

    def record_exception(self, exc):
        pass

    def set_status(self, status, message=None):
        pass


class _FakeTracer:
    @contextlib.contextmanager
    def start_as_current_span(self, name, attributes=None):
        yield _FakeSpan()


@pytest.fixture
def patched(monkeypatch):
    """Install wrapped_request with stubbed propagation helpers."""
    received = []

    def fake_original(self, method, url, *args, **kwargs):
        received.append(kwargs)
        return SimpleNamespace(status_code=200)

    current = {"span": SimpleNamespace(context=SimpleNamespace(trace_id=1))}

    def fake_get_current_span():
        return current["span"]

    # The real helpers write into the mapping they are given.
    def fake_inject_traceparent(headers, context):
        headers["traceparent"] = "00-" + "0" * 32 + "-" + "1" * 16 + "-01"

    def fake_inject_tracestate(headers, context):
        headers["tracestate"] = "vendor=value"

    monkeypatch.setattr(requests_instrumentation, "_patched", False)
    monkeypatch.setattr(requests.sessions.Session, "request", fake_original)
    monkeypatch.setattr(requests_instrumentation, "_get_tracer", lambda name: _FakeTracer())
    monkeypatch.setattr(requests_instrumentation, "get_current_span", fake_get_current_span)
    monkeypatch.setattr(requests_instrumentation, "inject_traceparent", fake_inject_traceparent)
    monkeypatch.setattr(requests_instrumentation, "inject_tracestate", fake_inject_tracestate)

    assert requests_instrumentation.patch_requests() is True
    return received, current


def test_no_caller_header_mutation(patched):
    received, _ = patched
    shared = {"X-App": "1"}
    session = requests.Session()

    session.request("GET", "https://example.com/x", headers=shared)

    assert shared == {"X-App": "1"}
    assert "traceparent" in received[-1]["headers"]


def test_no_stale_trace_context_on_reused_headers(patched):
    received, current = patched
    shared = {"X-App": "1"}
    session = requests.Session()

    session.request("GET", "https://example.com/x", headers=shared)
    assert "traceparent" in received[-1]["headers"]

    current["span"] = None
    session.request("GET", "https://example.com/y", headers=shared)

    assert "traceparent" not in received[-1]["headers"]
