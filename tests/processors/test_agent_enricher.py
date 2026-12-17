"""Tests for AgentEnrichmentProcessor identity precedence."""

import json
import os

from traccia import runtime_config
from traccia.processors.agent_enricher import AgentEnrichmentProcessor


class _FakeSpan:
    def __init__(self, attrs: dict):
        self.attributes = dict(attrs)
        self.tracer = None

    def set_attribute(self, key: str, value):
        self.attributes[key] = value


def test_span_agent_id_overrides_single_catalog(tmp_path, monkeypatch):
    config_path = tmp_path / "agent_config.json"
    config_path.write_text(
        json.dumps({"agents": [{"id": "only-agent", "name": "Catalog Name"}]})
    )

    for key in list(os.environ):
        if key.startswith(("TRACCIA_", "AGENT_DASHBOARD_")):
            monkeypatch.delenv(key, raising=False)
    for name in ("get_agent_id", "get_agent_name", "get_env"):
        monkeypatch.setattr(runtime_config, name, lambda: None)

    processor = AgentEnrichmentProcessor(agent_config_path=str(config_path))
    span = _FakeSpan({"agent.id": "caller-agent", "agent.name": "Caller Name"})

    processor.on_end(span)

    assert span.attributes["agent.id"] == "caller-agent"
    assert span.attributes["agent.name"] == "Caller Name"
