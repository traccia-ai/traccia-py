"""With no API key, init() sends nothing to Traccia; other endpoints still get spans."""

import logging
from unittest.mock import MagicMock

import pytest

import traccia
from traccia import auto
from traccia.exporter import OTLPExporter

CRED_ENV = (
    "TRACCIA_API_KEY",
    "TRACCIA_ENDPOINT",
    "AGENT_DASHBOARD_API_KEY",
    "AGENT_DASHBOARD_ENDPOINT",
    "TRACCIA_METRICS_ENDPOINT",
)


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    traccia.stop_tracing()
    for name in CRED_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    yield
    traccia.stop_tracing()


@pytest.fixture
def otlp_endpoints(monkeypatch):
    """Record the endpoint of every OTLPExporter init() builds."""
    endpoints = []
    original = OTLPExporter.__init__

    def spy(self, *args, **kwargs):
        endpoints.append(kwargs.get("endpoint"))
        original(self, *args, **kwargs)

    monkeypatch.setattr(OTLPExporter, "__init__", spy)
    return endpoints


@pytest.fixture
def metrics_init(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(auto, "_initialize_metrics", mock)
    return mock


def _init(**kwargs):
    traccia.init(load_env=False, auto_start_trace=False, enable_patching=False, **kwargs)


def test_no_key_sends_nothing_to_traccia(clean_env, otlp_endpoints, metrics_init, caplog):
    with caplog.at_level(logging.WARNING, logger="traccia.auto"):
        _init(enable_console_exporter=True)

    assert otlp_endpoints == []
    metrics_init.assert_not_called()
    assert "no API key set" in caplog.text


def test_no_key_with_traccia_endpoint_sends_nothing(clean_env, otlp_endpoints, metrics_init):
    _init(endpoint="https://api.traccia.ai/v2/traces", enable_console_exporter=True)

    assert otlp_endpoints == []
    metrics_init.assert_not_called()


def test_no_key_and_no_other_exporter_does_not_raise(clean_env, otlp_endpoints, metrics_init):
    _init()

    assert otlp_endpoints == []
    metrics_init.assert_not_called()


def test_no_key_with_custom_endpoint_still_exports(clean_env, otlp_endpoints, metrics_init):
    _init(endpoint="http://localhost:4318/v1/traces")

    assert otlp_endpoints == ["http://localhost:4318/v1/traces"]
    metrics_init.assert_called_once()


def test_key_with_default_endpoint_exports(clean_env, otlp_endpoints, metrics_init):
    _init(api_key="tr_test_key")

    assert otlp_endpoints == ["https://api.traccia.ai/v2/traces"]
    metrics_init.assert_called_once()


@pytest.mark.parametrize(
    "url, expected",
    [
        (None, True),
        ("", True),
        ("https://api.traccia.ai/v2/traces", True),
        ("https://traccia.ai/v2/traces", True),
        ("http://localhost:4318/v1/traces", False),
        ("https://traccia.ai.example.com/v1/traces", False),
        ("https://nottraccia.ai/v1/traces", False),
    ],
)
def test_is_traccia_endpoint(url, expected):
    assert auto._is_traccia_endpoint(url) is expected


def test_metrics_shutdown_after_otel_exit_hook_does_not_warn(monkeypatch, caplog):
    from opentelemetry import metrics as otel_metrics
    from opentelemetry.sdk.metrics import MeterProvider

    provider = MeterProvider(shutdown_on_exit=False)
    provider.shutdown()  # what OTel's own exit hook does first
    monkeypatch.setattr(otel_metrics, "get_meter_provider", lambda: provider)
    monkeypatch.setattr(auto, "_metrics_shutdown", False)

    with caplog.at_level(logging.WARNING):
        auto._flush_and_shutdown_metrics(0.1)

    assert "shutdown can only be called once" not in caplog.text
    assert auto._metrics_shutdown is True
