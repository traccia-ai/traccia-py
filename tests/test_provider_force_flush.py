"""Tests for force_flush timeout conversion."""

from traccia.tracer.otel_adapter import TracciaTracerProviderAdapter
from traccia.tracer.provider import TracerProvider


def test_provider_force_flush_timeout_zero_is_immediate(monkeypatch):
    provider = TracerProvider()
    calls = []
    monkeypatch.setattr(provider._otel_provider, "force_flush", lambda **kwargs: calls.append(kwargs))

    provider.force_flush(timeout=0)
    provider.force_flush(timeout=0.25)
    provider.force_flush()

    assert calls == [
        {"timeout_millis": 0},
        {"timeout_millis": 250},
        {"timeout_millis": 30000},
    ]


def test_adapter_force_flush_timeout_zero_is_immediate(monkeypatch):
    provider = TracciaTracerProviderAdapter()
    calls = []
    monkeypatch.setattr(provider._otel_provider, "force_flush", lambda **kwargs: calls.append(kwargs))

    provider.force_flush(timeout=0)
    provider.force_flush(timeout=0.25)
    provider.force_flush()

    assert calls == [
        {"timeout_millis": 0},
        {"timeout_millis": 250},
        {"timeout_millis": 30000},
    ]
