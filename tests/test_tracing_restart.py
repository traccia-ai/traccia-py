"""Tests for stop/restart and failed-start behavior of start_tracing().

Covers cleanup of failed starts, caller-owned processors across restarts, resource
rebuilds, retired providers being collectable, and exit-time flushing after a restart.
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


# --- Finding 4: a retired OpenTelemetry provider must not stay registered for exit ------


def test_restarts_do_not_keep_retired_otel_providers_alive(fresh_provider):
    """Each OTel provider registers an exit callback that holds it; a retired one must let go."""
    import gc
    import weakref

    retired = []
    for _ in range(3):
        _start(CollectingExporter(), service_role="role")
        retired.append(weakref.ref(fresh_provider._otel_provider))
        auto.stop_tracing()
    _start(CollectingExporter(), service_role="role")
    gc.collect()

    alive = [ref for ref in retired if ref() is not None and ref() is not fresh_provider._otel_provider]
    assert alive == [], f"{len(alive)} retired OTel provider(s) still alive after restarts"


def test_caller_owned_processor_keeps_exporting_after_the_provider_is_retired(fresh_provider):
    """Retiring the old provider's exit callback must not stop a processor the caller registered."""
    memory = InMemorySpanExporter()
    fresh_provider.add_span_processor(SimpleSpanProcessor(memory))
    early = traccia.get_tracer("module-level")
    for run in range(3):
        _start(CollectingExporter(), service_role="role")
        early.start_span(f"run-{run}").end()
        auto.stop_tracing()

    assert [s.name for s in memory.get_finished_spans()] == ["run-0", "run-1", "run-2"]


# --- Finding 5: the resource follows the settings whatever the export backend --------


def test_restart_without_otlp_rebuilds_the_resource_caller_processors_see(fresh_provider, tmp_path):
    memory = InMemorySpanExporter()
    fresh_provider.add_span_processor(SimpleSpanProcessor(memory))
    early = traccia.get_tracer("module-level")
    common = dict(enable_costs=False, enable_metrics=False, enable_patching=False, load_env=False)

    auto.start_tracing(exporter=CollectingExporter(), service_name="first-name", service_role="first-role", **common)
    auto.stop_tracing()
    auto.start_tracing(
        exporter=CollectingExporter(),
        use_otlp=False,
        enable_file_exporter=True,
        file_exporter_path=str(tmp_path / "traces.jsonl"),
        service_name="second-name",
        **common,
    )
    early.start_span("after-restart").end()

    (span,) = memory.get_finished_spans()
    attrs = span.resource.attributes
    assert attrs.get("service.name") == "second-name"
    assert "traccia.service_role" not in attrs, f"first run's role leaked: {attrs.get('traccia.service_role')!r}"


# --- Exit after a restart: in-flight calls end before the export shuts down ---------------

_EXIT_AFTER_RESTART = r'''
import sys
from traccia import auto, get_tracer
from traccia.exporter import OTLPExporter
from traccia.governance.pep import track_open_call, untrack_open_call

out_path = sys.argv[1]

class FileSpanExporter:
    """Stands in for the OTLP HTTP exporter: writes each exported span's name to a file."""
    def export(self, spans):
        with open(out_path, "a", encoding="utf-8") as f:
            for span in spans:
                f.write(span.name + "\n")
        from opentelemetry.sdk.trace.export import SpanExportResult
        return SpanExportResult.SUCCESS
    def shutdown(self):
        pass
    def force_flush(self, timeout_millis=30000):
        return True

def start():
    exporter = OTLPExporter(endpoint="http://127.0.0.1:9/v1/traces", api_key="test")
    exporter._otel_exporter = FileSpanExporter()
    auto.start_tracing(exporter=exporter, enable_costs=False, enable_metrics=False, enable_patching=False, load_env=False)

class Call:
    def __init__(self, span):
        self.span = span
    def settle_at_shutdown(self, timeout, caller):
        self.span.end()

start()
first = Call(None)
track_open_call(first)  # the app's first LLM call registers the governance exit hook
untrack_open_call(first)
auto.stop_tracing()

start()
in_flight = get_tracer("app").start_span("in-flight-at-exit")
call = Call(in_flight)
track_open_call(call)
# The process exits with the call still open.
'''


def test_a_call_in_flight_at_exit_after_a_restart_is_exported(tmp_path):
    """The exit hook settles open calls before the export shuts down, also after a restart."""
    import os
    import subprocess
    import sys

    script = tmp_path / "exit_after_restart.py"
    script.write_text(_EXIT_AFTER_RESTART, encoding="utf-8")
    out = tmp_path / "exported.txt"
    result = subprocess.run(
        [sys.executable, str(script), str(out)], capture_output=True, text=True, timeout=60, env=dict(os.environ)
    )
    assert result.returncode == 0, result.stderr
    exported = out.read_text(encoding="utf-8").split() if out.exists() else []
    assert "in-flight-at-exit" in exported, f"exported: {exported}; stderr: {result.stderr[-500:]}"
