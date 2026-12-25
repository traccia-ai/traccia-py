"""Every span carries session.id and user.id, read from the runtime config when it starts.

The dashboard reads a trace's session from span attributes only, so the ids must be on
the spans, and set_session_id()/set_user_id() called after init() must reach later spans.
Checks read the underlying OpenTelemetry span's attributes after end(): exactly what
the OTLP exporter sends.
"""

from __future__ import annotations

import pytest

from traccia import init, runtime_config, stop_tracing, get_tracer
from traccia.tracer import TracerProvider


def _exported(span):
    return dict(span._otel_span.attributes)


def _assert_ids(span, **ids):
    attrs = _exported(span)
    for key, value in ids.items():
        assert attrs.get(key) == value, (key, attrs)


def _assert_no_id(span, key):
    attrs = _exported(span)
    assert attrs, "span exported no attributes at all, so the check would pass vacuously"
    assert key not in attrs, attrs


@pytest.fixture(autouse=True)
def clear_ids():
    yield
    runtime_config.set_session_id(None)
    runtime_config.set_user_id(None)


@pytest.fixture
def tracer():
    return TracerProvider().get_tracer("span-identity-test")


def test_configured_ids_are_written_on_every_span(tracer):
    runtime_config.set_session_id("session-1")
    runtime_config.set_user_id("user-1")

    parent = tracer.start_span("parent")
    child = tracer.start_span("child", parent=parent)
    child.end()
    parent.end()

    for span in (parent, child):
        _assert_ids(span, **{"session.id": "session-1", "user.id": "user-1"})


def test_setter_call_after_a_span_started_applies_to_the_next_span_only(tracer):
    runtime_config.set_session_id("session-1")
    runtime_config.set_user_id("user-1")
    before = tracer.start_span("before")

    runtime_config.set_session_id("session-2")
    runtime_config.set_user_id("user-2")
    after = tracer.start_span("after")
    before.end()
    after.end()

    _assert_ids(before, **{"session.id": "session-1", "user.id": "user-1"})
    _assert_ids(after, **{"session.id": "session-2", "user.id": "user-2"})


def test_no_attributes_when_no_id_is_configured(tracer):
    span = tracer.start_span("anonymous", attributes={"k": "v"})
    span.end()

    _assert_no_id(span, "session.id")
    _assert_no_id(span, "user.id")


def test_cleared_id_is_no_longer_written(tracer):
    runtime_config.set_session_id("session-1")
    runtime_config.set_session_id(None)
    span = tracer.start_span("cleared", attributes={"k": "v"})
    span.end()

    _assert_no_id(span, "session.id")


def test_ids_passed_as_span_attributes_are_kept(tracer):
    runtime_config.set_session_id("session-config")
    runtime_config.set_user_id("user-config")
    span = tracer.start_span(
        "explicit", attributes={"session.id": "session-span", "user.id": "user-span"}
    )
    span.end()

    _assert_ids(span, **{"session.id": "session-span", "user.id": "user-span"})


def test_caller_attributes_dict_is_not_modified(tracer):
    runtime_config.set_session_id("session-1")
    attributes = {"k": "v"}
    span = tracer.start_span("caller-dict", attributes=attributes)
    span.end()

    assert attributes == {"k": "v"}


def test_ids_reach_spans_after_init_and_after_a_later_setter_call():
    try:
        init(
            enable_patching=False,
            auto_start_trace=False,
            session_id="session-init",
            user_id="user-init",
        )
        first = get_tracer("test").start_span("first")
        first.end()
        runtime_config.set_session_id("session-later")
        runtime_config.set_user_id("user-later")
        second = get_tracer("test").start_span("second")
        second.end()
    finally:
        stop_tracing()

    _assert_ids(first, **{"session.id": "session-init", "user.id": "user-init"})
    _assert_ids(second, **{"session.id": "session-later", "user.id": "user-later"})
