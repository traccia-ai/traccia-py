"""Regression tests for review findings on traccia-py PR #74 (TRC-298).

Each test describes behavior the reviewer reproduced as broken; they fail until fixed.
"""

from __future__ import annotations

import threading
import time

import pytest
from opentelemetry.sdk.trace.export import BatchSpanProcessor as OTelBatchSpanProcessor
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import traccia
from traccia import auto, get_tracer_provider, set_tracer_provider
from traccia.tracer.provider import TracerProvider


class CollectingExporter:
    """Traccia-style exporter that keeps every exported span."""

    def __init__(self) -> None:
        self.spans = []

    def export(self, spans) -> bool:
        self.spans.extend(spans)
        return True

    def shutdown(self) -> None:
        pass

    @property
    def names(self):
        return [s.name for s in self.spans]


@pytest.fixture
def fresh_provider():
    """A fresh global provider; tracing is stopped and the old provider restored after."""
    previous = get_tracer_provider()
    provider = TracerProvider()
    set_tracer_provider(provider)
    yield provider
    auto.stop_tracing()
    set_tracer_provider(previous)


def _start(exporter, **kwargs):
    return auto.start_tracing(
        exporter=exporter,
        enable_costs=False,
        enable_metrics=False,
        enable_patching=False,
        load_env=False,
        service_name="trc298-test",
        **kwargs,
    )


def _wait_until_exited(threads, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not any(t.is_alive() for t in threads):
            return []
        time.sleep(0.05)
    return [t for t in threads if t.is_alive()]


# --- Finding 1: a failed setup must shut down what it started -------------------


def test_failed_start_stops_the_batch_processor_worker(fresh_provider, monkeypatch):
    """start_tracing() raising after the batch processor started must not leak its worker."""
    before = set(threading.enumerate())
    alive_at_failure = []

    def _fail(*args, **kwargs):
        alive_at_failure.extend(t for t in threading.enumerate() if t not in before)
        raise RuntimeError("boom")

    with monkeypatch.context() as patch:
        patch.setattr(auto, "_start_pricing_refresh", _fail)
        with pytest.raises(RuntimeError):
            _start(CollectingExporter())

    started_by_failed_attempt = alive_at_failure
    assert started_by_failed_attempt, "precondition: the failed attempt started a worker thread"
    still_alive = _wait_until_exited(started_by_failed_attempt)
    assert still_alive == [], f"worker threads of the failed attempt still running: {still_alive}"


# --- Finding 2: caller-registered processors must survive a restart -------------


def test_user_registered_otel_batch_processor_still_exports_after_restart(fresh_provider):
    """provider.shutdown() in stop_tracing() shuts the caller's processor down for good."""
    memory = InMemorySpanExporter()
    fresh_provider.add_span_processor(OTelBatchSpanProcessor(memory, schedule_delay_millis=50))
    early = traccia.get_tracer("module-level")

    _start(CollectingExporter())
    early.start_span("first-run").end()
    auto.force_flush()
    assert [s.name for s in memory.get_finished_spans()] == ["first-run"]
    auto.stop_tracing()

    memory.clear()
    _start(CollectingExporter())
    early.start_span("after-restart").end()
    auto.force_flush()

    assert [s.name for s in memory.get_finished_spans()] == ["after-restart"]


# --- Finding 3: an omitted setting must not carry over from the previous run ----


def test_restart_without_service_role_drops_the_first_runs_role(fresh_provider):
    early = traccia.get_tracer("module-level")
    _start(CollectingExporter(), service_role="first-role")
    auto.stop_tracing()

    _start(CollectingExporter())  # service_role omitted
    memory = InMemorySpanExporter()
    fresh_provider._otel_provider.add_span_processor(SimpleSpanProcessor(memory))
    early.start_span("after-restart").end()

    (span,) = memory.get_finished_spans()
    assert "traccia.service_role" not in span.resource.attributes, (
        f"first run's role leaked: {span.resource.attributes.get('traccia.service_role')!r}"
    )


def test_restart_without_agent_name_drops_the_first_runs_agent_name(fresh_provider):
    """Same carry-over for the other init-derived resource attributes."""
    early = traccia.get_tracer("module-level")
    _start(CollectingExporter(), agent_name="first-agent")
    auto.stop_tracing()

    _start(CollectingExporter())  # agent_name omitted
    memory = InMemorySpanExporter()
    fresh_provider._otel_provider.add_span_processor(SimpleSpanProcessor(memory))
    early.start_span("after-restart").end()

    (span,) = memory.get_finished_spans()
    assert "agent.name" not in span.resource.attributes, (
        f"first run's agent.name leaked: {span.resource.attributes.get('agent.name')!r}"
    )
