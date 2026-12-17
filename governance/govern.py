"""Runtime policy enforcement combined with observability."""

from __future__ import annotations

import functools
import inspect
import logging
import os
import warnings
from typing import Any, Callable, Optional

from traccia import client_config, observe, runtime_config
from traccia.governance import fail_mode
from traccia.governance.config import gov_config
from traccia.governance.evidence import governed_run
from traccia.governance.pep import run_off_loop
from traccia.governance.policy import (
    AgentBlockedError,
    GovernanceConfigError,
    check_agent_status,
    check_agent_status_async,
)

logger = logging.getLogger("traccia.governance")
_DEFAULT_CHECK_AGENT_STATUS = check_agent_status
_MAX_REINIT_RECHECKS = 3


def _status_check_snapshot(
    override_id: Optional[str],
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str], Optional[str]]:
    aid = _resolve_govern_agent_id(override_id)
    api_key, traces_endpoint = client_config.resolve_credentials()
    return (
        aid,
        api_key,
        traces_endpoint,
        gov_config.status_check_endpoint,
        gov_config.policy_fail_mode,
    )


def _resolve_govern_agent_id(explicit: Optional[str]) -> Optional[str]:
    """init is identity. govern agent_id is an override only."""
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    from_init = runtime_config.get_agent_id()
    if from_init and str(from_init).strip():
        return str(from_init).strip()
    env = (os.environ.get("TRACCIA_AGENT_ID") or "").strip()
    return env or None


def _local_fail_mode(fail_open: Optional[bool], policy_fail_mode: Optional[str]) -> Optional[str]:
    """This run's override. fail_open is a deprecated alias: True = "open", False = "closed"."""
    mode = fail_mode.validate_mode(policy_fail_mode)
    if fail_open is None:
        return mode
    warnings.warn(
        "govern(fail_open=...) is deprecated. Omit it to follow your Traccia setting "
        "(Settings -> Policy Enforcement), or pass policy_fail_mode='open' or 'closed'.",
        DeprecationWarning,
        stacklevel=3,
    )
    legacy = "open" if fail_open else "closed"
    if mode is not None and mode != legacy:
        raise ValueError(f"govern(fail_open={fail_open!r}) conflicts with policy_fail_mode={mode!r}; pass only one.")
    return legacy


def govern(
    agent_id: Optional[str] = None,
    fail_open: Optional[bool] = None,
    policy_fail_mode: Optional[str] = None,
    **observe_kwargs,
):
    """
    Observability plus runtime policy enforcement.

    Unlike @observe, @govern:
    1. Polls agent status (lagged next-run breaker) before the function body.
    2. Turns on per-call policy checks for instrumented LLM clients and
       @observe(as_type="tool") functions (Spend Cap, Model Boundary, Loop Cap).

    Identity comes from init(agent_id=...) or TRACCIA_AGENT_ID. Pass agent_id
    here only to override for one function in a multi-agent process.

    Deny raises AgentBlockedError. Reshape may swap the model on the in-flight
    request. Observe/Warn in the dashboard still let the call proceed.

    When Traccia gives no answer (HTTP error, timeout), the policy fail mode
    applies: your Traccia setting (Settings -> Policy Enforcement), else block.
    policy_fail_mode="open" or "closed" overrides it for this run and the checks
    inside it, and only then: a rejected API key, a block, a deny or a missing
    API key, endpoint or agent ID always stops the call. fail_open is deprecated
    (True = "open", False = "closed").

    Requires a Traccia account (API key + endpoint). Tracing-only or self-hosted
    setups should use @observe instead.
    """
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        observed_func = observe(**observe_kwargs)(func)
        attributes = observe_kwargs.get("attributes") or {}
        agent_name = attributes.get("agent.name")
        override_id = agent_id

        def _enforce_or_warn() -> str:
            aid = _resolve_govern_agent_id(override_id)
            if not aid:
                raise GovernanceConfigError(
                    "No agent_id on init, @govern, or TRACCIA_AGENT_ID. "
                    "@govern needs one to check policies; use @observe for tracing only."
                )
            check_agent_status(aid, policy_fail_mode=local)
            return aid

        async def _enforce_or_warn_async() -> str:
            for _ in range(_MAX_REINIT_RECHECKS + 1):
                before = _status_check_snapshot(override_id)
                aid, api_key, traces_endpoint, _, _ = before
                if not aid:
                    raise GovernanceConfigError(
                        "No agent_id on init, @govern, or TRACCIA_AGENT_ID. "
                        "@govern needs one to check policies; use @observe for tracing only."
                    )
                if check_agent_status is _DEFAULT_CHECK_AGENT_STATUS:
                    await check_agent_status_async(
                        aid,
                        policy_fail_mode=local,
                        credentials=(api_key, traces_endpoint),
                    )
                else:
                    await run_off_loop(functools.partial(check_agent_status, aid, policy_fail_mode=local))
                if _status_check_snapshot(override_id) == before:
                    return aid
            raise AgentBlockedError(
                "Traccia SDK configuration changed while checking agent status; stopping run.",
                reasons=["config_changed"],
            )

        def _run_kwargs(checked_agent_id: Optional[str] = None) -> dict:
            kwargs: dict[str, Any] = {"pep_enabled": True, "pep_fail_mode": local}
            if override_id and str(override_id).strip():
                kwargs["agent_id"] = str(override_id).strip()
            elif checked_agent_id:
                kwargs["agent_id"] = checked_agent_id
            if agent_name:
                kwargs["agent_name"] = agent_name
            return kwargs

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            checked_agent_id = _enforce_or_warn()
            with runtime_config.run_identity(**_run_kwargs(checked_agent_id)), governed_run():
                return observed_func(*args, **kwargs)

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            checked_agent_id = await _enforce_or_warn_async()
            with runtime_config.run_identity(**_run_kwargs(checked_agent_id)), governed_run():
                return await observed_func(*args, **kwargs)

        return async_wrapper if inspect.iscoroutinefunction(func) else sync_wrapper

    if callable(agent_id):
        func = agent_id
        agent_id = None
        local = None
        return decorator(func)

    local = _local_fail_mode(fail_open, policy_fail_mode)
    return decorator
