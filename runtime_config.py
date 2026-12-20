"""Runtime configuration state management."""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

# Run-scoped identity (contextvars): when set, get_agent_id/get_agent_name/get_env return these
# instead of the global _config. Used for parallel runs in one process without re-initing.
_run_agent_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("traccia_run_agent_id", default=None)
_run_agent_name: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("traccia_run_agent_name", default=None)
_run_env: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("traccia_run_env", default=None)
_run_tenant_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("traccia_run_tenant_id", default=None)
_run_project_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("traccia_run_project_id", default=None)
_run_pep_enabled: contextvars.ContextVar[bool] = contextvars.ContextVar("traccia_run_pep_enabled", default=False)
# The @govern run's local fail mode override ("open"/"closed"), or None: use init's, else the
# customer's setting (TRC-342). Per run, so concurrent runs never see each other's.
_run_pep_fail_mode: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("traccia_run_pep_fail_mode", default=None)
# The @govern run's dashboard idempotency settings; None outside a run that opened the slot.
_run_idempotency_tools: contextvars.ContextVar[Optional[Dict[str, Dict[str, Any]]]] = contextvars.ContextVar(
    "traccia_run_idempotency_tools", default=None)

# Global runtime configuration state
_config = {
    "auto_instrument_tools": False,
    "tool_include": [],
    "max_tool_spans": 1000,
    "max_span_depth": 100,
    "session_id": None,
    "user_id": None,
    "tenant_id": None,
    "project_id": None,
    "agent_id": None,
    "agent_name": None,
    "env": None,
    "debug": False,
    "attr_truncation_limit": 1000,
    "openai_agents": True,
    "crewai": True,
}


def set_auto_instrument_tools(value: bool) -> None:
    _config["auto_instrument_tools"] = value


def get_auto_instrument_tools() -> bool:
    return _config["auto_instrument_tools"]


def set_tool_include(value: List[str]) -> None:
    _config["tool_include"] = value


def get_tool_include() -> List[str]:
    return _config["tool_include"]


def set_max_tool_spans(value: int) -> None:
    _config["max_tool_spans"] = value


def get_max_tool_spans() -> int:
    return _config["max_tool_spans"]


def set_max_span_depth(value: int) -> None:
    _config["max_span_depth"] = value


def get_max_span_depth() -> int:
    return _config["max_span_depth"]


def set_session_id(value: Optional[str]) -> None:
    _config["session_id"] = value


def get_session_id() -> Optional[str]:
    return _config["session_id"]


def set_user_id(value: Optional[str]) -> None:
    _config["user_id"] = value


def get_user_id() -> Optional[str]:
    return _config["user_id"]


def set_tenant_id(value: Optional[str]) -> None:
    _config["tenant_id"] = value


def get_tenant_id() -> Optional[str]:
    """Return run-scoped tenant_id if set, else global value."""
    run_val = _run_tenant_id.get()
    if run_val is not None:
        return run_val
    return _config["tenant_id"]


def set_project_id(value: Optional[str]) -> None:
    _config["project_id"] = value


def get_project_id() -> Optional[str]:
    """Return run-scoped project_id if set, else global value."""
    run_val = _run_project_id.get()
    if run_val is not None:
        return run_val
    return _config["project_id"]


def set_agent_id(value: Optional[str]) -> None:
    _config["agent_id"] = value


def get_agent_id() -> Optional[str]:
    """Return run-scoped agent_id if set, else global (init-time) value."""
    run_val = _run_agent_id.get()
    if run_val is not None:
        return run_val
    return _config["agent_id"]


def set_agent_name(value: Optional[str]) -> None:
    _config["agent_name"] = value


def get_agent_name() -> Optional[str]:
    """Return run-scoped agent_name if set, else global (init-time) value."""
    run_val = _run_agent_name.get()
    if run_val is not None:
        return run_val
    return _config["agent_name"]


def set_env(value: Optional[str]) -> None:
    _config["env"] = value


def get_env() -> Optional[str]:
    """Return run-scoped env if set, else global (init-time) value."""
    run_val = _run_env.get()
    if run_val is not None:
        return run_val
    return _config["env"]


# True while the SDK sends its own HTTP request (policy check, settle, OTLP export,
# prompt and eval runtime). Outbound HTTP checks skip it; user code is still checked,
# even to the Traccia host.
_sdk_traffic: contextvars.ContextVar[bool] = contextvars.ContextVar("traccia_sdk_traffic", default=False)


@contextmanager
def sdk_traffic():
    """Mark the HTTP requests sent inside this block as the SDK's own traffic."""
    token = _sdk_traffic.set(True)
    try:
        yield
    finally:
        _sdk_traffic.reset(token)


def is_sdk_traffic() -> bool:
    return bool(_sdk_traffic.get())


def pep_enabled() -> bool:
    return bool(_run_pep_enabled.get())


def pep_fail_mode() -> Optional[str]:
    """The current @govern run's local fail mode override, or None."""
    return _run_pep_fail_mode.get()


def idempotency_tools() -> Dict[str, Dict[str, Any]]:
    """The current @govern run's dashboard idempotency settings, {tool name: settings}, or {}."""
    return _run_idempotency_tools.get() or {}


def store_idempotency_tools(tools: Dict[str, Dict[str, Any]]) -> None:
    """Keep the status check's settings for the current run; a no-op outside a run that opened the slot."""
    if _run_idempotency_tools.get() is not None:
        _run_idempotency_tools.set(dict(tools))


def set_debug(value: bool) -> None:
    _config["debug"] = value


def get_debug() -> bool:
    return _config["debug"]


def set_attr_truncation_limit(value: int) -> None:
    _config["attr_truncation_limit"] = value


def get_attr_truncation_limit() -> int:
    return _config["attr_truncation_limit"]


def get_openai_agents() -> bool:
    """Get whether OpenAI Agents SDK integration is enabled."""
    return _config.get("openai_agents", True)


def set_openai_agents(value: bool) -> None:
    """Set whether OpenAI Agents SDK integration is enabled."""
    _config["openai_agents"] = value


def get_crewai() -> bool:
    """Get whether CrewAI integration is enabled."""
    return _config.get("crewai", True)


def set_crewai(value: bool) -> None:
    """Set whether CrewAI integration is enabled."""
    _config["crewai"] = value


def set_config_value(key: str, value: Any) -> None:
    """Set a runtime config value."""
    _config[key] = value


def get_config_value(key: str, default: Any = None) -> Any:
    """Get a runtime config value."""
    return _config.get(key, default)


@contextmanager
def run_identity(
    *,
    agent_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    env: Optional[str] = None,
    tenant_id: Optional[str] = None,
    project_id: Optional[str] = None,
    pep_enabled: Optional[bool] = None,
    pep_fail_mode: Optional[str] = None,
    idempotency_tools: Optional[Dict[str, Dict[str, Any]]] = None,
):
    """
    Context manager to set run-scoped agent identity for the current context (e.g. one request).
    Use this when one process runs multiple agents in parallel: init once at startup, then
    wrap each run with run_identity(agent_id=..., agent_name=..., env=...) so spans get the
    correct identity without calling init() again.
    On exit, run-scoped values are cleared (global init-time values are unchanged).
    ``idempotency_tools`` opens the run's slot for its dashboard idempotency settings.
    """
    resets: List[tuple] = []  # (ContextVar, token)
    try:
        if agent_id is not None:
            resets.append((_run_agent_id, _run_agent_id.set(agent_id)))
        if agent_name is not None:
            resets.append((_run_agent_name, _run_agent_name.set(agent_name)))
        if env is not None:
            resets.append((_run_env, _run_env.set(env)))
        if tenant_id is not None:
            resets.append((_run_tenant_id, _run_tenant_id.set(tenant_id)))
        if project_id is not None:
            resets.append((_run_project_id, _run_project_id.set(project_id)))
        if pep_enabled is not None:
            resets.append((_run_pep_enabled, _run_pep_enabled.set(bool(pep_enabled))))
        if pep_fail_mode is not None:
            resets.append((_run_pep_fail_mode, _run_pep_fail_mode.set(pep_fail_mode)))
        if idempotency_tools is not None:
            resets.append((_run_idempotency_tools, _run_idempotency_tools.set(dict(idempotency_tools))))
        yield
    finally:
        for var, token in reversed(resets):
            try:
                var.reset(token)
            except ValueError:
                pass
