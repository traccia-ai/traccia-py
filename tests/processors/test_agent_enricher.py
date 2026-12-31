"""Tests for AgentEnrichmentProcessor identity precedence."""

from __future__ import annotations

import json
import os
from collections import namedtuple
from types import SimpleNamespace

from traccia import runtime_config
from traccia.processors.agent_enricher import AgentEnrichmentProcessor


class _FakeSpan:
    def __init__(self, attrs: dict, instrumentation_scope: str | None = None):
        self.attributes = dict(attrs)
        self.tracer = (
            SimpleNamespace(instrumentation_scope=instrumentation_scope)
            if instrumentation_scope is not None
            else None
        )

    def set_attribute(self, key: str, value):
        self.attributes[key] = value


class _ValidatingFakeSpan(_FakeSpan):
    """Mirror OTel attribute validation: non-primitive values are dropped."""

    def set_attribute(self, key: str, value):
        if value is None or isinstance(value, (str, bool, int, float)):
            super().set_attribute(key, value)


def _clear_identity_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("TRACCIA_", "AGENT_DASHBOARD_")):
            monkeypatch.delenv(key, raising=False)
    for name in ("get_agent_id", "get_agent_name", "get_env"):
        monkeypatch.setattr(runtime_config, name, lambda: None)


def test_span_agent_id_overrides_single_catalog(tmp_path, monkeypatch):
    config_path = tmp_path / "agent_config.json"
    config_path.write_text(
        json.dumps({"agents": [{"id": "only-agent", "name": "Catalog Name"}]})
    )
    _clear_identity_env(monkeypatch)

    processor = AgentEnrichmentProcessor(agent_config_path=str(config_path))
    span = _FakeSpan({"agent.id": "caller-agent", "agent.name": "Caller Name"})

    processor.on_end(span)

    assert span.attributes["agent.id"] == "caller-agent"
    assert span.attributes["agent.name"] == "Caller Name"


def test_single_catalog_agent_takes_precedence_over_tracer_scope(tmp_path, monkeypatch):
    config_path = tmp_path / "agent_config.json"
    config_path.write_text(
        json.dumps(
            {
                "agents": [
                    {
                        "id": "only-agent",
                        "name": "Catalog Name",
                        "owner": "platform",
                        "env": "staging",
                    }
                ]
            }
        )
    )
    _clear_identity_env(monkeypatch)

    processor = AgentEnrichmentProcessor(agent_config_path=str(config_path))
    span = _FakeSpan({}, instrumentation_scope="my-app")

    processor.on_end(span)

    assert span.attributes["agent.id"] == "only-agent"
    assert span.attributes["agent.name"] == "Catalog Name"
    assert span.attributes["owner"] == "platform"
    assert span.attributes["env"] == "staging"


def test_single_catalog_metadata_not_applied_to_different_agent_id(tmp_path, monkeypatch):
    config_path = tmp_path / "agent_config.json"
    config_path.write_text(
        json.dumps(
            {
                "agents": [
                    {
                        "id": "only-agent",
                        "name": "Catalog Name",
                        "owner": "platform",
                        "env": "staging",
                    }
                ]
            }
        )
    )
    _clear_identity_env(monkeypatch)

    processor = AgentEnrichmentProcessor(
        agent_config_path=str(config_path),
        default_agent_name="Init Name",
        default_env="production",
    )
    span = _FakeSpan({"agent.id": "caller-agent"}, instrumentation_scope="my-app")

    processor.on_end(span)

    assert span.attributes["agent.id"] == "caller-agent"
    assert span.attributes["agent.name"] == "Init Name"
    assert "owner" not in span.attributes
    assert span.attributes["env"] == "production"


def test_tracer_scope_object_falls_back_to_scope_name(tmp_path, monkeypatch):
    config_path = tmp_path / "agent_config.json"
    _clear_identity_env(monkeypatch)

    processor = AgentEnrichmentProcessor(agent_config_path=str(config_path))
    # OTel's InstrumentationScope is a hashable object carrying the scope name.
    scope = namedtuple("InstrumentationScope", "name version")("openai", None)
    span = _ValidatingFakeSpan({}, instrumentation_scope=scope)

    processor.on_end(span)

    assert span.attributes["agent.id"] == "openai"
    assert span.attributes["agent.name"] == "openai"
