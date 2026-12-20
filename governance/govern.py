"""Runtime policy enforcement combined with observability."""

from __future__ import annotations

import functools
import inspect
import logging
import os
import warnings
from typing import Any, Callable, Dict, Iterable, Optional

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
from traccia.instrumentation.decorator import _build_idempotency_spec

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
    *,
    idempotent: bool = False,
    key_fields: Optional[Iterable[str]] = None,
    unconfirmed_on: Optional[Iterable[type]] = None,
    release_on: Optional[Iterable[type]] = None,
    release_unconfirmed: bool = False,
    idempotency_scope: Optional[str] = None,
    key_extra: Optional[Callable[..., Any]] = None,
    in_flight_wait_s: Optional[float] = None,
    key_types: Optional[Dict[str, str]] = None,
    **observe_kwargs,
):
    """
    Observability plus runtime policy enforcement.

    Unlike @observe, @govern:
    1. Polls agent status (lagged next-run breaker) before the function body.
    2. Turns on per-call policy checks for instrumented LLM clients and
       @govern(as_type="tool") or @observe(as_type="tool") functions (Spend Cap,
       Model Boundary, Loop Cap).

    @govern(as_type="tool") called inside a governed run joins it (no status check, the run's
    agent and fail mode) unless it passes its own agent_id, policy_fail_mode or fail_open.
    Outside a run, a tool is a run of one call.

    ``idempotent=True`` (tools only): the call gets a key, read inside the tool with
    ``traccia.idempotency_key()``, from all arguments or only ``key_fields``. It is committed
    when the tool returns; when it raises, the key is held as unconfirmed unless the error is a
    ``traccia.DefiniteFailure`` or in ``release_on``, which releases it so a retry runs.
    ``unconfirmed_on`` classes hold the call wherever they appear in the chain.
    ``release_unconfirmed=True`` lets a retry run after an unclear outcome with the same
    downstream key, for a downstream that dedupes by it.
    ``idempotency_scope="workspace"`` shares the key across the workspace's agents.
    ``key_extra(*tool_args)`` returns non-argument values added to the key (None adds nothing).
    ``in_flight_wait_s`` (default 30): how long a call denied as in flight waits and re-checks.
    ``key_types`` ({name: "string" | "number" | "boolean"}) converts arguments before keying,
    so 123 and "123" key the same; type hints are not read.

    Identity comes from init(agent_id=...) or TRACCIA_AGENT_ID. Pass agent_id
    here only to override for one function in a multi-agent process.

    Deny raises AgentBlockedError. Reshape may swap the model on the in-flight
    request. Observe/Warn in the dashboard still let the call proceed.

    When Traccia gives no answer (HTTP error, timeout), the policy fail mode
    applies: your Traccia setting (Settings -> Policy Enforcement), else block.
    policy_fail_mode="open" or "closed" overrides it for this run and the checks
    inside it, and only then: a rejected API key, a block, a deny or a missing
    API key, endpoint or agent ID always stops the call. An idempotent tool is
    blocked whatever the fail mode: only Traccia can give its downstream key.
    fail_open is deprecated (True = "open", False = "closed").

    Requires a Traccia account (API key + endpoint). Tracing-only or self-hosted
    setups should use @observe instead.
    """
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        as_type = observe_kwargs.get("as_type", "span")
        spec = _build_idempotency_spec(
            func,
            name=observe_kwargs.get("name"),
            as_type=as_type,
            idempotent=idempotent,
            key_fields=key_fields,
            unconfirmed_on=unconfirmed_on,
            release_on=release_on,
            release_unconfirmed=release_unconfirmed,
            idempotency_scope=idempotency_scope,
            key_extra=key_extra,
            in_flight_wait_s=in_flight_wait_s,
            key_types=key_types,
        )
        observed_func = observe(**observe_kwargs, _idempotency_spec=spec)(func)
        # A tool joins the governed run it is called in, unless it names its own agent or fail mode.
        has_override = bool(agent_id and str(agent_id).strip()) or fail_open is not None or policy_fail_mode is not None
        joins_run = as_type == "tool" and not has_override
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
            # @govern's own check keeps the answer's idempotency settings for the run.
            check_agent_status(aid, policy_fail_mode=local, _store_settings=True)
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
                    # Settles in this coroutine's context, so the run keeps the answer's settings.
                    await check_agent_status_async(
                        aid,
                        policy_fail_mode=local,
                        credentials=(api_key, traces_endpoint),
                        _store_settings=True,
                    )
                else:
                    # A replaced check runs on a worker thread, in a copy of this context: settings it
                    # stored would never reach the run, so it is called without _store_settings.
                    await run_off_loop(functools.partial(check_agent_status, aid, policy_fail_mode=local))
                if _status_check_snapshot(override_id) == before:
                    return aid
            raise AgentBlockedError(
                "Traccia SDK configuration changed while checking agent status; stopping run.",
                reasons=["config_changed"],
            )

        def _run_kwargs() -> dict:
            # A slot of the run's own for its dashboard settings, so nested runs never share them.
            kwargs: dict[str, Any] = {"pep_enabled": True, "pep_fail_mode": local, "idempotency_tools": {}}
            if override_id and str(override_id).strip():
                kwargs["agent_id"] = str(override_id).strip()
            if agent_name:
                kwargs["agent_name"] = agent_name
            return kwargs

        def _checked_identity(checked_agent_id: Optional[str]) -> dict:
            # The run carries the agent its status was checked for, unless @govern names one.
            if override_id and str(override_id).strip():
                return {}
            return {"agent_id": checked_agent_id} if checked_agent_id else {}

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            if joins_run and runtime_config.pep_enabled():
                return observed_func(*args, **kwargs)
            with runtime_config.run_identity(**_run_kwargs()):
                checked_agent_id = _enforce_or_warn()  # inside the run, which keeps the answer's settings
                with runtime_config.run_identity(**_checked_identity(checked_agent_id)), governed_run():
                    return observed_func(*args, **kwargs)

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            if joins_run and runtime_config.pep_enabled():
                return await observed_func(*args, **kwargs)
            with runtime_config.run_identity(**_run_kwargs()):
                checked_agent_id = await _enforce_or_warn_async()
                with runtime_config.run_identity(**_checked_identity(checked_agent_id)), governed_run():
                    return await observed_func(*args, **kwargs)

        wrapper = async_wrapper if inspect.iscoroutinefunction(func) else sync_wrapper
        # Through @observe's wrapper, so self/cls of a tool attached to a class later stays out of its key.
        wrapper.__wrapped__ = observed_func
        return wrapper

    if callable(agent_id):
        func = agent_id
        agent_id = None
        local = None
        return decorator(func)

    local = _local_fail_mode(fail_open, policy_fail_mode)
    return decorator
