"""Internal runtime policy checks against the Traccia platform."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
import time
from concurrent.futures import Future
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import quote, urlparse

import requests

from traccia import client_config, runtime_config
from traccia.governance import fail_mode
from traccia.governance.config import gov_config

logger = logging.getLogger("traccia.governance")

DEFAULT_STATUS_PATH = "/api/v1/agents/{agent_id}/status"
AGENT_STATUSES = ("allowed", "soft_block", "hard_block")
DEFAULT_BLOCK_PATH = "/api/v1/agents/{agent_id}/blocks"
# Asks the status check for the dashboard's idempotency settings (idempotency_tools in the answer).
CAPS_HEADER = "X-Traccia-Caps"
CAPS = "idempotency_tools"


class AgentBlockedError(Exception):
    """Raised when an agent execution is hard blocked by governance policy."""

    def __init__(self, message: str, *, decision_id=None, remaining_budget_usd=None, reasons=None):
        super().__init__(message)
        self.decision_id = decision_id
        self.remaining_budget_usd = remaining_budget_usd
        self.reasons = reasons or []


IDEMPOTENCY_REPEAT = "idempotency_repeat"
IDEMPOTENCY_UNCONFIRMED = "idempotency_unconfirmed"
IDEMPOTENCY_IN_FLIGHT = "idempotency_in_flight"
IDEMPOTENCY_DENY_REASONS = (IDEMPOTENCY_REPEAT, IDEMPOTENCY_UNCONFIRMED, IDEMPOTENCY_IN_FLIGHT)


IDEMPOTENCY_SETTINGS = "idempotency_settings"


class ToolSettingsReply(AgentBlockedError):
    """A cold start: Traccia answered a tool sent unmarked with the dashboard's settings for it
    (``tools``: {name: settings}), because the SDK had none yet. @govern keys the call with them
    and checks again; anywhere else it is a block, so a call never runs without its key."""

    def __init__(self, message: str, tools: Dict[str, Dict[str, Any]], **kwargs: Any):
        super().__init__(message, **kwargs)
        self.tools = tools


class IdempotencyRepeat(AgentBlockedError):
    """An idempotent tool was denied as a repeat of a call with the same key.

    ``reason``: ``idempotency_repeat`` (the earlier call finished), ``idempotency_unconfirmed``
    (it may or may not have happened) or ``idempotency_in_flight``. ``already_done`` is True only
    for a finished one, so a retried compound tool can skip a step that already ran::

        try:
            charge(order_id, amount)
        except traccia.IdempotencyRepeat as exc:
            if not exc.already_done:
                raise
    """

    def __init__(self, message: str, *, reason: str, **kwargs):
        super().__init__(message, **kwargs)
        self.reason = reason

    @property
    def already_done(self) -> bool:
        return self.reason == IDEMPOTENCY_REPEAT


class GovernanceConfigError(AgentBlockedError):
    """@govern or a policy check is missing its API key, endpoint or agent ID.

    The call is blocked, whatever the fail mode: a misconfigured check never allows.
    """


REJECT_REASONS = {401: "invalid_api_key", 403: "permission_denied"}


class ApprovalPending(Exception):
    """Raised when a tool call is waiting for a person. Do not run the tool or retry the check.

    Catch this at the agent boundary. If the framework retries raised errors, return
    pending_tool_result() so the model ends the turn. Traccia does not resume the agent.
    """

    def __init__(self, message: str, *, approval_id=None, expires_at=None, decision_id=None):
        super().__init__(message)
        self.approval_id = approval_id
        self.expires_at = expires_at
        self.decision_id = decision_id


def pending_tool_result(error: ApprovalPending) -> dict:
    """A normal tool result the model can read. Use this when a framework retries exceptions."""
    return {
        "status": "pending_approval",
        "approval_id": error.approval_id,
        "expires_at": error.expires_at,
    }


class AgentStatusCache:
    """Thread-safe TTL cache for agent status responses, with the agent's idempotency settings."""

    def __init__(self, ttl_seconds: int = 60) -> None:
        self.ttl_seconds = ttl_seconds
        self._cache: Dict[Any, Tuple[float, str, Optional[str], Dict[str, Dict]]] = {}
        # When the request behind each entry was sent (fail_mode clock): a status
        # fetched before the key was rejected no longer holds.
        self._sent_at: Dict[Any, float] = {}
        # The last idempotency settings Traccia gave each key, kept past the TTL: when a status
        # goes unanswered, a tool the dashboard marked idempotent is still treated as one.
        self._last_tools: Dict[Any, Dict[str, Dict]] = {}
        self._lock = threading.Lock()

    def get(self, key: Any) -> Optional[Tuple[str, Optional[str], Dict[str, Dict]]]:
        with self._lock:
            entry = self._cache.get(key)
            if not entry:
                return None
            timestamp, status, policy_id, tools = entry
            if time.time() - timestamp < self.ttl_seconds:
                return status, policy_id, tools
            del self._cache[key]
            self._sent_at.pop(key, None)
            return None

    def set(
        self,
        key: Any,
        status: str,
        policy_id: Optional[str] = None,
        sent_at: Optional[float] = None,
        idempotency_tools: Optional[Dict[str, Dict]] = None,
    ) -> None:
        with self._lock:
            self._cache[key] = (time.time(), status, policy_id, dict(idempotency_tools or {}))
            self._sent_at[key] = fail_mode._now() if sent_at is None else sent_at
            self._last_tools[key] = dict(idempotency_tools or {})

    def last_tools(self, key: Any) -> Optional[Dict[str, Dict]]:
        """The idempotency settings of the key's last answer, however old, or None."""
        with self._lock:
            tools = self._last_tools.get(key)
            return dict(tools) if tools is not None else None

    def sent_at(self, key: Any) -> float:
        with self._lock:
            return self._sent_at.get(key, 0.0)

    def drop(self, key: Any) -> None:
        with self._lock:
            self._cache.pop(key, None)
            self._sent_at.pop(key, None)


class _InFlightCoalescer:
    """Share one HTTP status fetch when multiple callers miss the cache."""

    def __init__(self) -> None:
        self._futures: Dict[Any, Future] = {}
        self._lock = threading.Lock()

    def _acquire(self, key: Any) -> Tuple[Future, bool]:
        with self._lock:
            future = self._futures.get(key)
            if future is None:
                future = Future()
                self._futures[key] = future
                return future, True
            return future, False

    def _execute(self, key: Any, future: Future, fn: Callable[[], Any]) -> None:
        try:
            result = fn()
            future.set_result(result)
        except BaseException as exc:
            future.set_exception(exc)
        finally:
            with self._lock:
                if self._futures.get(key) is future:
                    self._futures.pop(key, None)

    def run(self, key: Any, fn):
        future, leader = self._acquire(key)
        if leader:
            self._execute(key, future, fn)
        return future.result()

    def submit(self, key: Any, fn: Callable[[], Any], submit_fn: Callable[..., Any]) -> Future:
        future, leader = self._acquire(key)
        if leader:
            try:
                submit_fn(self._execute, key, future, fn)
            except BaseException as exc:
                future.set_exception(exc)
                with self._lock:
                    if self._futures.get(key) is future:
                        self._futures.pop(key, None)
        return future


_status_cache = AgentStatusCache()
_inflight = _InFlightCoalescer()


class _SdkSession(requests.Session):
    """The SDK's own session to Traccia: its requests are never outbound-HTTP checked."""

    def request(self, *args: Any, **kwargs: Any) -> requests.Response:
        with runtime_config.sdk_traffic():
            return super().request(*args, **kwargs)


# Policy checks, settle, status and block reports all go through this session.
_http_session = _SdkSession()


def _derive_base_url(traces_endpoint: str) -> str:
    parsed = urlparse(traces_endpoint)
    return f"{parsed.scheme}://{parsed.netloc}"


def _status_url(base_url: str, agent_id: str) -> str:
    quoted = quote(str(agent_id), safe="")
    if gov_config.status_check_endpoint:
        return gov_config.status_check_endpoint.format(agent_id=quoted)
    return f"{base_url}{DEFAULT_STATUS_PATH.format(agent_id=quoted)}"


def _block_url(base_url: str, agent_id: str) -> str:
    quoted = quote(str(agent_id), safe="")
    if gov_config.post_block_endpoint:
        return gov_config.post_block_endpoint.format(agent_id=quoted)
    return f"{base_url}{DEFAULT_BLOCK_PATH.format(agent_id=quoted)}"


def _idempotency_tools(answer: Dict[str, Any]) -> Dict[str, Dict]:
    """The answer's idempotency settings, {tool name: settings}, without malformed entries; {} for none."""
    tools = answer.get("idempotency_tools")
    if not isinstance(tools, dict):
        return {}
    return {name: dict(settings) for name, settings in tools.items()
            if isinstance(name, str) and isinstance(settings, dict)}


def _handle_status(status: str, agent_id: str) -> None:
    if status == "hard_block":
        logger.error(
            "Agent %s is HARD BLOCKED by governance policy. Terminating execution.",
            agent_id,
        )
        raise AgentBlockedError(
            f"Agent {agent_id} execution is hard blocked by governance policy."
        )
    if status == "soft_block":
        logger.warning(
            "Agent %s is SOFT BLOCKED by governance policy. Execution continuing with warning.",
            agent_id,
        )


def _record_block_async(
    block_url: str,
    api_key: str,
    agent_id: str,
    status: str,
    policy_id: str,
) -> None:
    def _post() -> None:
        try:
            headers = {"Authorization": f"Bearer {api_key}"}
            payload = {"policy_id": policy_id, "block_type": status}
            _http_session.post(block_url, headers=headers, json=payload, timeout=5)
        except Exception as exc:
            logger.warning("Failed to record agent block to Traccia API: %s", exc)

    threading.Thread(target=_post, daemon=True).start()


def rejected_error(status: int) -> AgentBlockedError:
    """Traccia refused the API key. No fail mode or override applies."""
    return AgentBlockedError(
        f"Traccia rejected this API key (HTTP {status}). Check TRACCIA_API_KEY and its workspace.",
        reasons=[REJECT_REASONS.get(status, "rejected")],
    )


def _status_key(api_key: str, status_url: str) -> Tuple[str, str]:
    """Status belongs to one API key and URL (endpoint and agent), never to the agent ID alone."""
    return hashlib.sha256(api_key.encode()).hexdigest(), status_url


def _unanswered(ident, started_at: float, detail: str) -> Tuple[str, Any]:
    rejected = fail_mode.rejected_since(ident, started_at)
    if rejected:
        return "rejected", rejected
    return "unavailable", detail


def _fetch_status(api_key: str, base_url: str, status_url: str, agent_id: str) -> Tuple[str, Any]:
    """One status request, shared by the callers that missed the cache. Never raises.

    Returns ("ok", answer), ("rejected", 401/403) or ("unavailable", detail). Records
    the fail mode, a rejection, the cache entry and a block report once, here; each
    caller then applies its own override to the result.
    """
    ident = fail_mode.identity(api_key, base_url)
    started_at = fail_mode._now()
    try:
        headers = {"Authorization": f"Bearer {api_key}", CAPS_HEADER: CAPS}
        response = _http_session.get(status_url, headers=headers, timeout=5)
    except Exception as exc:
        return _unanswered(ident, started_at, f"error: {exc}")
    if response.status_code in fail_mode.REJECT_STATUSES:
        fail_mode.note_rejection(ident, response.status_code)
        return "rejected", response.status_code
    if response.status_code != 200:
        return _unanswered(ident, started_at, f"HTTP {response.status_code}")
    try:
        answer = response.json()
    except Exception:
        answer = None
    if not fail_mode.valid_fields(answer) or answer.get("status") not in AGENT_STATUSES:
        return _unanswered(ident, started_at, "invalid status answer")
    rejected = fail_mode.rejected_since(ident, started_at)
    if rejected:
        return "rejected", rejected
    fail_mode.note_answer(ident, answer, started_at)

    status = answer["status"]
    policy_id = answer.get("policy_id")
    _status_cache.set(_status_key(api_key, status_url), status, policy_id, sent_at=started_at,
                      idempotency_tools=_idempotency_tools(answer))
    if status in ("soft_block", "hard_block") and policy_id:
        _record_block_async(_block_url(base_url, agent_id), api_key, agent_id, status, policy_id)
    return "ok", answer


def _resolve_status_target(
    agent_id: str,
    credentials: Optional[Tuple[Optional[str], Optional[str]]] = None,
) -> Tuple[str, str, str, Tuple[str, str], fail_mode.Identity]:
    api_key, traces_endpoint = (
        credentials if credentials is not None else client_config.resolve_credentials()
    )
    if not api_key:
        raise GovernanceConfigError(
            "Traccia API key not found. @govern requires a Traccia platform account. "
            "Set TRACCIA_API_KEY, or use @observe for tracing only."
        )
    if not traces_endpoint:
        raise GovernanceConfigError(
            "Traccia endpoint not found. @govern requires a Traccia platform endpoint. "
            "Set TRACCIA_ENDPOINT, or use @observe for tracing only."
        )
    base_url = _derive_base_url(traces_endpoint)
    status_url = _status_url(base_url, agent_id)
    key = _status_key(api_key, status_url)
    ident = fail_mode.identity(api_key, base_url)
    return api_key, base_url, status_url, key, ident


def _cached_status(
    key: Tuple[str, str], ident: fail_mode.Identity
) -> Optional[Tuple[str, Optional[str], Dict[str, Dict]]]:
    _status_cache.ttl_seconds = gov_config.status_cache_ttl_seconds
    cached = _status_cache.get(key)
    if cached and fail_mode.rejected_since(ident, _status_cache.sent_at(key)):
        # The key was rejected after this status was fetched, by any check for any
        # agent: it no longer holds. Ask again; a still-rejected key gets 401/403.
        _status_cache.drop(key)
        return None
    return cached


def _apply_status_outcome(
    outcome: str,
    value: Any,
    agent_id: str,
    ident: fail_mode.Identity,
    policy_fail_mode: Optional[str],
    store_settings: bool = False,
    last_tools: Optional[Dict[str, Dict]] = None,
) -> None:
    if outcome == "rejected":
        raise rejected_error(value)
    if outcome == "unavailable":
        if store_settings and last_tools is not None:
            runtime_config.store_idempotency_tools(last_tools)
        local = policy_fail_mode if policy_fail_mode is not None else gov_config.policy_fail_mode
        mode = fail_mode.resolve(ident, local)
        if mode == "open":
            logger.warning("Could not verify agent status with Traccia (%s). Allowing execution (policy fail mode: open).", value)
            return
        logger.error("Could not verify agent status with Traccia (%s). Blocking execution (policy fail mode: closed).", value)
        raise AgentBlockedError(
            f"Could not verify agent status with Traccia ({value}). Blocking because the policy fail mode is closed.",
            reasons=["policy_unavailable"],
        )
    _handle_status(value["status"], agent_id)
    if store_settings:
        runtime_config.store_idempotency_tools(_idempotency_tools(value))


def _apply_cached_status(cached: Tuple[str, Optional[str], Dict[str, Dict]], agent_id: str, store_settings: bool) -> None:
    # A cached status is not a new answer: it does not renew the fail mode.
    _handle_status(cached[0], agent_id)
    if store_settings:
        runtime_config.store_idempotency_tools(cached[2])


async def _await_shared_future(future: Future) -> Any:
    """Await a shared concurrent.futures.Future without cancelling it if one waiter cancels."""
    if future.done():
        return future.result()
    loop = asyncio.get_running_loop()
    waiter = loop.create_future()

    def _resolve(done: Future) -> None:
        if waiter.done():
            return
        try:
            result = done.result()
        except BaseException as exc:
            def _set_exc(e: BaseException = exc) -> None:
                if not waiter.done():
                    waiter.set_exception(e)

            try:
                loop.call_soon_threadsafe(_set_exc)
            except RuntimeError:
                pass
        else:
            def _set_res(r: Any = result) -> None:
                if not waiter.done():
                    waiter.set_result(r)

            try:
                loop.call_soon_threadsafe(_set_res)
            except RuntimeError:
                pass

    future.add_done_callback(_resolve)
    return await waiter


def _submit_status_fetch(fn: Callable[..., Any], *args: Any) -> Future:
    from traccia.governance.pep import submit_off_loop

    return submit_off_loop(fn, *args)


def check_agent_status(
    agent_id: str, *, policy_fail_mode: Optional[str] = None, _store_settings: bool = False
) -> None:
    """
    Verify agent status with the Traccia platform before execution.

    A hard block raises AgentBlockedError, whatever the fail mode. When Traccia gives
    no answer, the fail mode applies: *policy_fail_mode* (this run's override), else
    init's, else the customer's setting, else closed (block). A missing API key or
    endpoint raises GovernanceConfigError; use @observe for tracing only.

    ``_store_settings`` (internal, @govern's own check) keeps the answer's idempotency settings for
    the current run; any other call leaves them as they are.
    """
    api_key, base_url, status_url, key, ident = _resolve_status_target(agent_id)
    cached = _cached_status(key, ident)
    if cached:
        _apply_cached_status(cached, agent_id, _store_settings)
        return

    try:
        outcome, value = _inflight.run(key, lambda: _fetch_status(api_key, base_url, status_url, agent_id))
    except Exception as exc:  # pragma: no cover - _fetch_status does not raise
        outcome, value = "unavailable", f"error: {exc}"
    _apply_status_outcome(outcome, value, agent_id, ident, policy_fail_mode, _store_settings,
                          _status_cache.last_tools(key))


async def check_agent_status_async(
    agent_id: str,
    *,
    policy_fail_mode: Optional[str] = None,
    credentials: Optional[Tuple[Optional[str], Optional[str]]] = None,
    _store_settings: bool = False,
) -> None:
    """Async counterpart to check_agent_status().

    Cache hits return directly on the event loop without queuing a worker. Concurrent
    misses for the same key share one worker fetch without occupying extra workers.
    The outcome is applied in the caller's context, so ``_store_settings`` reaches its run.
    """
    api_key, base_url, status_url, key, ident = _resolve_status_target(agent_id, credentials=credentials)
    cached = _cached_status(key, ident)
    if cached:
        _apply_cached_status(cached, agent_id, _store_settings)
        return

    future = _inflight.submit(
        key,
        lambda: _fetch_status(api_key, base_url, status_url, agent_id),
        _submit_status_fetch,
    )
    try:
        outcome, value = await _await_shared_future(future)
    except Exception as exc:  # pragma: no cover - _fetch_status does not raise
        outcome, value = "unavailable", f"error: {exc}"
    _apply_status_outcome(outcome, value, agent_id, ident, policy_fail_mode, _store_settings,
                          _status_cache.last_tools(key))
