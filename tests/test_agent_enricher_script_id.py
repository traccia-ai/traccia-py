"""A script traced without an agent_id is named after its file, not ``__main__``."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

from traccia import runtime_config
from traccia.processors.agent_enricher import AgentEnrichmentProcessor, _script_agent_id


def _span_from_scope(scope: str, attributes=None):
    span = MagicMock()
    span.attributes = dict(attributes or {})
    span.set_attribute.side_effect = lambda k, v: span.attributes.__setitem__(k, v)
    span.tracer = MagicMock()
    span.tracer.instrumentation_scope = scope
    return span


@pytest.fixture
def no_identity(monkeypatch, tmp_path):
    for var in ("TRACCIA_AGENT_ID", "AGENT_DASHBOARD_AGENT_ID", "AGENT_DASHBOARD_AGENT_CONFIG"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)  # no agent_config.json catalog
    runtime_config.set_agent_id(None)
    yield
    runtime_config.set_agent_id(None)


@pytest.fixture
def fake_main(monkeypatch):
    def _install(file):
        main = types.ModuleType("__main__")
        if file is not None:
            main.__file__ = file
        monkeypatch.setitem(sys.modules, "__main__", main)

    return _install


def test_script_run_is_named_after_the_file(no_identity, fake_main):
    fake_main("/home/me/agents/refund_agent.py")
    span = _span_from_scope("__main__")
    AgentEnrichmentProcessor().on_end(span)
    assert span.attributes["agent.id"] == "refund_agent"
    assert span.attributes["agent.name"] == "refund_agent"


def test_repl_without_a_file_keeps_main(no_identity, fake_main, monkeypatch):
    fake_main(None)
    monkeypatch.setattr(sys, "argv", [""])
    span = _span_from_scope("__main__")
    AgentEnrichmentProcessor().on_end(span)
    assert span.attributes["agent.id"] == "__main__"


def test_module_scope_is_left_alone(no_identity, fake_main):
    fake_main("/home/me/agents/refund_agent.py")
    span = _span_from_scope("myapp.tools")
    AgentEnrichmentProcessor().on_end(span)
    assert span.attributes["agent.id"] == "myapp.tools"


def test_explicit_agent_id_still_wins(no_identity, fake_main):
    fake_main("/home/me/agents/refund_agent.py")
    span = _span_from_scope("__main__", {"agent.id": "refund-agent"})
    AgentEnrichmentProcessor().on_end(span)
    assert span.attributes["agent.id"] == "refund-agent"


def test_init_agent_id_still_wins(no_identity, fake_main):
    fake_main("/home/me/agents/refund_agent.py")
    span = _span_from_scope("__main__")
    AgentEnrichmentProcessor(default_agent_id="refund-agent").on_end(span)
    assert span.attributes["agent.id"] == "refund-agent"


def test_python_m_uses_the_module_file(fake_main):
    fake_main("/home/me/pkg/runner/__main__.py")
    # python -m pkg.runner sets __main__.__file__ to .../runner/__main__.py
    assert _script_agent_id() == "runner"
