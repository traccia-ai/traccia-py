"""Governed tool calls: the policy check, idempotency key and settle around one tool call."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import hmac
import inspect
import logging
import random
import time
import weakref
from concurrent.futures import Future
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncIterator, Dict, Iterator, NamedTuple, Optional, Tuple, Union

from traccia import runtime_config
from traccia.governance import pep
from traccia.governance.asyncio_internals import never_ran, peek_exception, unstarted_task_frame
from traccia.governance.idempotency import (
    KEY_PATTERN,
    KEY_PREFIX,
    OUTCOME_ABANDON,
    OUTCOME_COMMIT,
    OUTCOME_RELEASE,
    OUTCOME_UNCONFIRMED,
    IdempotencySpec,
    Outcome,
    Unkeyable,
    bound_key,
    derive_key,
    is_unconfirmed,
)
from traccia.governance.policy import IDEMPOTENCY_IN_FLIGHT, AgentBlockedError, IdempotencyRepeat
from traccia.governance.serialization import json_safe

logger = logging.getLogger("traccia.governance")


def enforce_tool_call(
    name: str,
    arguments: Optional[Dict[str, Any]] = None,
    *,
    idempotency: Optional[Dict[str, str]] = None,
    idempotency_scope: str = "agent",
    idempotency_source: str = "code",
    idempotency_in_code: bool = False,
    _accept_tool_settings: bool = False,
) -> Optional[Dict[str, Any]]:
    """Check a tool call. ``idempotency`` ({"key": ...} or {"unkeyable": reason}) marks it idempotent;
    ``idempotency_source`` is "code" or "ui"; ``idempotency_in_code``: marked idempotent in code,
    whatever the source (a policy that lists no tools judges such calls)."""
    if not runtime_config.pep_enabled():
        return None
    payload = arguments or {}
    context: Dict[str, Any] = {"input": json_safe(payload), "tool_name": name}
    freshness = pep._freshness_context(pep._resource_id(payload))
    if freshness:
        context["freshness"] = freshness
    customer_id = pep._customer_id(payload)
    if customer_id:
        context["customer_id"] = customer_id
    action: Dict[str, Any] = {"type": "tool_call", "name": name}
    if idempotency is not None:
        action["idempotent"] = True
        context["idempotency"] = {**idempotency, "source": idempotency_source}
        if idempotency_in_code:
            context["idempotency"]["in_code"] = True
        if idempotency_scope == "workspace":
            action["idempotency_scope"] = "workspace"
    return pep.check_policy(action=action, context=context, _accept_tool_settings=_accept_tool_settings)


class CallKey(NamedTuple):
    """An idempotent call's key and offline downstream key, or the Unkeyable of a call that
    cannot be keyed."""

    key: Optional[str] = None
    offline: Optional[str] = None
    unkeyable: Optional[Unkeyable] = None

    def wire(self) -> Dict[str, str]:
        """The idempotency field the check sends."""
        if self.key is None:
            return {"unkeyable": str(self.unkeyable)}
        wire = {"key": self.key}
        if self.offline != self.key:
            # A new attempt adopts it, so a call with checks off and its checked retry match.
            wire["fallback_key"] = self.offline
        return wire


def _call_key(
    spec: Optional[IdempotencySpec],
    arguments: Dict[str, Any],
    key_arguments: Optional[Union[Dict[str, Any], Unkeyable]] = None,
    bound_args: Optional[inspect.BoundArguments] = None,
) -> Optional[CallKey]:
    """The call key (None for a non-idempotent tool), derived from ``key_arguments`` (default:
    ``arguments``); a workspace-scoped key leaves the agent out. No I/O."""
    if spec is None:
        return None
    if spec.unkeyable is not None:
        return CallKey(unkeyable=Unkeyable(spec.unkeyable))
    if isinstance(key_arguments, Unkeyable):
        return CallKey(unkeyable=key_arguments)  # before key_extra runs
    agent = None if spec.scope == "workspace" else pep._agent_id()
    extra = None
    if spec.key_extra is not None:
        try:
            extra = spec.key_extra(*bound_args.args, **bound_args.kwargs)
        except Exception as exc:  # its message may hold raw values: send only the type
            return CallKey(unkeyable=Unkeyable(f"{type(exc).__name__} while computing key_extra"))
    try:
        key = derive_key(
            agent, spec.name, arguments if key_arguments is None else key_arguments, spec.key_fields, extra,
            positional=_var_positional(bound_args),
        )
    except Unkeyable as u:
        return CallKey(unkeyable=u)
    except Exception as exc:  # e.g. a raising model_dump(): send only the type
        return CallKey(unkeyable=Unkeyable(f"{type(exc).__name__} while keying arguments"))
    return CallKey(key, _offline_downstream_key(key))


def _var_positional(bound_args: Optional[inspect.BoundArguments]) -> Optional[str]:
    """The name of the tool's ``*args`` parameter, if it has one."""
    if bound_args is None:
        return None
    return next(
        (p.name for p in bound_args.signature.parameters.values() if p.kind is inspect.Parameter.VAR_POSITIONAL),
        None,
    )


# A call denied as in flight re-checks with doubling delays, so it runs if the first call fails.
IN_FLIGHT_FIRST_DELAY_S = 0.5
IN_FLIGHT_MAX_DELAY_S = 4.0
_monotonic = time.monotonic
_sleep = time.sleep
_async_sleep = asyncio.sleep


def _recheck_wire(wire: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The idempotency field of a re-check, flagged so the server does not count or store it."""
    return None if wire is None else {**wire, "recheck": True}


def _jittered(delay: float) -> float:
    """``delay`` scaled by a random 0.5-1.5, so waiting callers do not re-check in lockstep."""
    return delay * random.uniform(0.5, 1.5)


def _in_flight_pauses(wait_s: float) -> Iterator[float]:
    """The pauses before each re-check, doubling and jittered, the last cut to end at ``wait_s``."""
    deadline = _monotonic() + wait_s

    def pauses() -> Iterator[float]:
        delay = IN_FLIGHT_FIRST_DELAY_S
        while True:
            left = deadline - _monotonic()
            if left <= 0:
                return
            yield min(_jittered(delay), left)
            delay = min(delay * 2, IN_FLIGHT_MAX_DELAY_S)

    return pauses()


def _next_pause(exc: IdempotencyRepeat, pauses: Iterator[float]) -> Optional[float]:
    """The pause before checking again after ``exc``, or None to raise it."""
    return next(pauses, None) if exc.reason == IDEMPOTENCY_IN_FLIGHT else None


# Idempotent calls running in this context, so a tool calling itself never waits on its own reservation.
_active_calls: contextvars.ContextVar[tuple] = contextvars.ContextVar("traccia_active_idem_calls", default=())


class _ActiveCall:
    __slots__ = ("key", "running")

    def __init__(self, key: str) -> None:
        self.key = key
        self.running = True


def _reentrant(call_key: Optional[CallKey]) -> bool:
    """Whether this context is already running the same idempotent call. Such a call is still
    checked, but never waits."""
    return (call_key is not None and call_key.key is not None and runtime_config.pep_enabled()
            and any(c.key == call_key.key and c.running for c in _active_calls.get()))


@contextmanager
def _active(call_key: Optional[CallKey]) -> Iterator[None]:
    if call_key is None or call_key.key is None:
        yield
        return
    call = _ActiveCall(call_key.key)
    token = _active_calls.set(_active_calls.get() + (call,))
    try:
        yield
    finally:
        call.running = False
        _active_calls.reset(token)


def _on_event_loop_thread() -> bool:
    """Whether an asyncio event loop is running on this thread (the check is per thread)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _check_tool(
    name: str,
    arguments: Dict[str, Any],
    wire: Optional[Dict[str, str]],
    spec: Optional[IdempotencySpec],
    source: str = "code",
    in_code: bool = False,
    accept_tool_settings: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[pep.SettleTarget]]:
    target = pep.settle_target()
    scope = spec.scope if spec is not None else "agent"
    decision = enforce_tool_call(
        name, arguments, idempotency=wire, idempotency_scope=scope, idempotency_source=source,
        idempotency_in_code=in_code, _accept_tool_settings=accept_tool_settings and wire is None,
    )
    return decision, target


def _prepare(
    spec: Optional[IdempotencySpec],
    arguments: Dict[str, Any],
    key_arguments: Optional[Union[Dict[str, Any], Unkeyable]],
    bound_args: Optional[inspect.BoundArguments],
) -> Tuple[Optional[CallKey], Optional[Dict[str, str]], float]:
    """The call key, the idempotency field the check sends, and how long an in-flight denial is
    waited out."""
    call_key = _call_key(spec, arguments, key_arguments, bound_args)
    wire = None if call_key is None else call_key.wire()
    if spec is None or _reentrant(call_key):
        return call_key, wire, 0.0
    return call_key, wire, spec.in_flight_wait_s


@contextmanager
def governed_tool_call(
    name: str,
    arguments: Dict[str, Any],
    spec: Optional[IdempotencySpec] = None,
    *,
    key_arguments: Optional[Union[Dict[str, Any], Unkeyable]] = None,
    bound_args: Optional[inspect.BoundArguments] = None,
    idempotency_source: str = "code",
    idempotency_in_code: bool = False,
    accept_tool_settings: bool = False,
) -> Iterator["ToolCallSettle"]:
    """Check a tool call, run the block, then settle what the check reserved.

    With a ``spec`` the downstream key is bound for ``traccia.idempotency_key()``, even with checks
    off. Success commits; an exception settles by ``_failure_outcome`` and is re-raised.
    Yields a ToolCallSettle: a sync tool that returned an awaitable passes it to ``defer()``.
    ``accept_tool_settings``: a call sent unmarked may get the dashboard's settings for its tool
    (ToolSettingsReply, raised before the block runs).
    """
    call_key, wire, wait_s = _prepare(spec, arguments, key_arguments, bound_args)
    if wait_s > 0 and _on_event_loop_thread():
        wait_s = 0.0  # sleeping would freeze the event loop
    if runtime_config.pep_enabled():
        pauses = _in_flight_pauses(wait_s)
        wire_now = wire
        while True:
            try:
                decision, target = _check_tool(
                    name, arguments, wire_now, spec, idempotency_source, idempotency_in_code, accept_tool_settings)
                break
            except IdempotencyRepeat as exc:
                pause = _next_pause(exc, pauses)
                if pause is None:
                    raise
            _sleep(pause)
            wire_now = _recheck_wire(wire)
    else:
        decision, target = None, None
    downstream_key = _resolve_downstream_key(call_key, decision)
    call = ToolCallSettle(decision, target, downstream_key, spec)
    try:
        with _active(call_key), bound_key(downstream_key):
            yield call
    except BaseException as exc:
        _settle_quietly(decision, target, _settle_outcome(exc, spec))
        raise
    if not call._deferred:
        _settle_quietly(decision, target, OUTCOME_COMMIT)


class ToolCallSettle:
    """The settle of one governed sync tool call, which can wait for an awaitable it returned."""

    def __init__(
        self,
        decision: Optional[Dict[str, Any]],
        target: Optional[pep.SettleTarget],
        downstream_key: Optional[Union[str, Unkeyable]],
        spec: Optional[IdempotencySpec],
    ) -> None:
        self._decision = decision
        self._target = target
        self._downstream_key = downstream_key
        self._spec = spec
        self._deferred = False  # settled when the awaitable the tool returned finishes
        self._started = False  # the coroutine defer() returned has started
        self._awaitable: Any = None  # the awaitable that coroutine awaits
        self._unstarted_frame: Any = None  # a returned task's coroutine frame, before its first step
        self._pending_finalizer: Optional[weakref.finalize] = None  # abandons a returned future dropped unfinished

    def defer(self, awaitable: Any) -> Any:
        """Settle when ``awaitable`` finishes; returns what to hand back (a task or future as it
        is, anything else wrapped in a coroutine). Never raises: on an internal error the call
        settles as unconfirmed."""
        try:
            return self._defer(awaitable)
        except Exception:  # noqa: BLE001 - bookkeeping must never decide the call's outcome
            logger.warning("traccia: could not track the awaitable an idempotent tool returned; "
                           "its key is held as unconfirmed", exc_info=True)
            self._deferred = True
            _settle_tool_in_background(self._decision, self._target, OUTCOME_UNCONFIRMED)
            return awaitable

    def _defer(self, awaitable: Any) -> Any:
        """The body of :meth:`defer`. A coroutine dropped before its first step abandons the
        reservation when collected."""
        if self._downstream_key is None:
            return awaitable  # not idempotent: nothing waits on the work
        self._deferred = True
        if isinstance(awaitable, Future):
            awaitable.add_done_callback(self._settle_concurrent_done)
            return awaitable
        if isinstance(awaitable, asyncio.Future):
            # Runs by itself: settle when it ends and hand it back unwrapped.
            self._unstarted_frame = unstarted_task_frame(awaitable)
            awaitable.add_done_callback(self._settle_when_done)
            if not isinstance(awaitable, asyncio.Task):
                # A plain future dropped uncompleted never calls back: abandon when collected.
                pep.start_handoff_worker()
                self._pending_finalizer = weakref.finalize(awaitable, pep.hand_off, self._abandon_never_completed)
            return awaitable
        self._awaitable = awaitable
        finishing = self._finish(awaitable)
        # The finalizer may run inside a lock that settling takes, so it only hands the work off.
        pep.start_handoff_worker()
        weakref.finalize(finishing, pep.hand_off, self._abandon_if_never_started)
        return finishing

    def _settle(self, exc: Optional[BaseException]) -> None:
        _settle_tool_in_background(self._decision, self._target, _settle_outcome(exc, self._spec))

    def _settle_concurrent_done(self, future: Any) -> None:
        self._on_done(future, asyncio_future=False)

    def _abandon_never_completed(self) -> None:
        _abandon(self._decision, self._target)

    def _settle_when_done(self, future: Any) -> None:
        if self._pending_finalizer is not None:
            self._pending_finalizer.detach()  # it completed: settled here, never abandoned
            self._pending_finalizer = None
        self._on_done(future, asyncio_future=True)

    def _on_done(self, future: Any, asyncio_future: bool) -> None:
        """Settle by how a returned concurrent or (``asyncio_future``) asyncio future ended."""
        if future.cancelled():
            frame, self._unstarted_frame = self._unstarted_frame, None
            if frame is not None and never_ran(frame):
                _abandon(self._decision, self._target)  # cancelled before its first step
                return
            # May have run (a concurrent future can be cancelled mid-run): held.
            exc: Optional[BaseException] = asyncio.CancelledError()
        elif asyncio_future:
            exc = peek_exception(future)  # asyncio still logs an error nobody else reads
        else:
            exc = future.exception()  # done: returns at once
        self._settle(exc)

    def _abandon_if_never_started(self) -> None:
        if self._started:
            return
        close = getattr(self._awaitable, "close", None)
        if callable(close):
            try:
                close()  # the work never ran: no "never awaited" warning for it either
            except Exception:  # noqa: BLE001 - best effort
                pass
        _abandon(self._decision, self._target)

    async def _finish(self, awaitable: Any) -> Any:
        self._started = True
        try:
            with bound_key(self._downstream_key):
                value = await awaitable
        except BaseException as exc:
            await _settle_tool_off_loop(self._decision, self._target, _settle_outcome(exc, self._spec))
            raise
        await _settle_tool_off_loop(self._decision, self._target, OUTCOME_COMMIT)
        return value


_SETTLED_BY_TOOL = "_traccia_settled_by_tool"


def _failure_outcome(exc: BaseException, spec: Optional[IdempotencySpec]) -> Outcome:
    """How a failed call settles its key: ``release`` when the tool says the failure is definite
    (see is_unconfirmed()); otherwise ``unconfirmed``, or ``abandon`` with ``release_unconfirmed``
    (the retry runs with the same downstream key, which the downstream dedupes)."""
    hold = spec.unconfirmed_types if spec is not None else ()
    release = spec.release_types if spec is not None else ()
    try:
        # Inside the try: a custom error's attribute lookup may raise anything.
        maybe_done = getattr(exc, _SETTLED_BY_TOOL, False) or is_unconfirmed(exc, hold, release)
    except Exception:  # noqa: BLE001 - classifying must never cost the settle
        maybe_done = True
    if spec is not None:
        try:
            # An error leaving an inner idempotent tool says nothing definite about the tools around
            # it. A tool with no key vouches for nothing, so it leaves the error as it is.
            setattr(exc, _SETTLED_BY_TOOL, True)
        except Exception:  # noqa: BLE001
            pass
    if maybe_done:
        return OUTCOME_ABANDON if spec is not None and spec.release_unconfirmed else OUTCOME_UNCONFIRMED
    return OUTCOME_RELEASE


def _settle_outcome(exc: Optional[BaseException], spec: Optional[IdempotencySpec]) -> Outcome:
    """The outcome of a call that ended with ``exc``: commit when it is None."""
    return OUTCOME_COMMIT if exc is None else _failure_outcome(exc, spec)


def _resolve_downstream_key(
    call_key: Optional[CallKey], decision: Optional[Dict[str, Any]]
) -> Optional[Union[str, Unkeyable]]:
    """What ``idempotency_key()`` returns, stamped on the span: the check's per-attempt key, else
    the offline key; an unkeyable call's Unkeyable."""
    if call_key is None:
        return None
    if call_key.key is None:
        if _unanswered(decision):
            # Traccia would have denied it as unkeyable; without its answer, do not run it unkeyed.
            raise AgentBlockedError(
                "Policy check could not complete, and this idempotent call cannot be keyed "
                f"({call_key.unkeyable}). Blocking instead of running it unprotected.",
                reasons=list(decision.get("reasons") or []) + [DOWNSTREAM_KEY_UNKNOWN],
            )
        return call_key.unkeyable
    if _unanswered(decision) or ((decision or {}).get("obligations") or {}).get(DOWNSTREAM_KEY_UNKNOWN) is True:
        raise AgentBlockedError(
            "Policy check could not complete, so this idempotent call's downstream key is unknown. "
            "Blocking instead of sending a key Traccia may have replaced.",
            reasons=list(decision.get("reasons") or []) + [DOWNSTREAM_KEY_UNKNOWN],
        )
    downstream_key = ((decision or {}).get("obligations") or {}).get("idempotency_downstream_key")
    if not (isinstance(downstream_key, str) and KEY_PATTERN.fullmatch(downstream_key)):
        downstream_key = call_key.offline
    pep._stamp_attribute(pep.DOWNSTREAM_KEY_ATTRIBUTE, downstream_key)
    return downstream_key


DOWNSTREAM_KEY_UNKNOWN = "idempotency_downstream_key_unknown"
_UNANSWERED_REASONS = frozenset({"check_error", "check_http_error"})


def _unanswered(decision: Optional[Dict[str, Any]]) -> bool:
    """Whether the decision is the fail-open allow given when Traccia did not answer."""
    reasons = (decision or {}).get("reasons") or []
    return decision is not None and "id" not in decision and bool(_UNANSWERED_REASONS.intersection(reasons))


def _offline_downstream_key(call_key: str) -> str:
    """``idk1_`` + HMAC-SHA256(API key, call key), so a receiver cannot reverse it by guessing the
    arguments; the call key when no API key is set."""
    try:
        api_key, _endpoint = pep._credentials()
    except Exception:
        api_key = None
    if not api_key:
        return call_key
    return KEY_PREFIX + hmac.new(api_key.encode("utf-8"), call_key.encode("utf-8"), hashlib.sha256).hexdigest()


def _settle_tool_in_background(
    decision: Optional[Dict[str, Any]], target: Optional[pep.SettleTarget], outcome: Outcome
) -> None:
    """_settle_quietly() on a settle worker; flush_pending_settles() waits for it."""
    if not decision:
        return
    pep._submit_settle(_settle_quietly, decision, target, outcome)


def _abandon(decision: Optional[Dict[str, Any]], target: Optional[pep.SettleTarget]) -> None:
    """Abandon, in the background, the reservation of a call that never ran."""
    _settle_tool_in_background(decision, target, OUTCOME_ABANDON)


# The tool was cancelled during its policy check: abandon what the check reserved.
_abandon_late_check = pep._late_release(_abandon)


async def _settle_tool_off_loop(
    decision: Optional[Dict[str, Any]], target: Optional[pep.SettleTarget], outcome: Outcome
) -> None:
    """Await the settle on a worker thread; if cancelled before it started, it runs in the background."""
    if not decision:
        return

    def _if_cancelled(done: Optional[Future]) -> None:
        if done is None:
            _settle_tool_in_background(decision, target, outcome)

    def _settle() -> None:
        _settle_quietly(decision, target, outcome)

    await pep.run_off_loop(_settle, if_cancelled=_if_cancelled)


@asynccontextmanager
async def async_governed_tool_call(
    name: str,
    arguments: Dict[str, Any],
    spec: Optional[IdempotencySpec] = None,
    *,
    key_arguments: Optional[Union[Dict[str, Any], Unkeyable]] = None,
    bound_args: Optional[inspect.BoundArguments] = None,
    idempotency_source: str = "code",
    idempotency_in_code: bool = False,
    accept_tool_settings: bool = False,
) -> AsyncIterator["ToolCallSettle"]:
    """governed_tool_call() for an async tool: the check and settle run on a worker thread and are
    awaited. A tool cancelled during its check abandons what it reserved once the check returns."""
    call_key, wire, wait_s = _prepare(spec, arguments, key_arguments, bound_args)
    if runtime_config.pep_enabled():
        pauses = _in_flight_pauses(wait_s)
        wire_now = wire
        while True:
            try:
                decision, target = await pep.run_off_loop(
                    _check_tool, name, arguments, wire_now, spec, idempotency_source, idempotency_in_code,
                    accept_tool_settings, if_cancelled=_abandon_late_check,
                )
                break
            except IdempotencyRepeat as exc:
                pause = _next_pause(exc, pauses)
                if pause is None:
                    raise
            await _async_sleep(pause)
            wire_now = _recheck_wire(wire)
    else:
        decision, target = None, None  # no check, so no I/O: stay on the loop
    downstream_key = _resolve_downstream_key(call_key, decision)
    call = ToolCallSettle(decision, target, downstream_key, spec)
    try:
        with _active(call_key), bound_key(downstream_key):
            yield call
    except BaseException as exc:
        await _settle_tool_off_loop(decision, target, _settle_outcome(exc, spec))
        raise
    if not call._deferred:
        await _settle_tool_off_loop(decision, target, OUTCOME_COMMIT)


def _settle_quietly(
    decision: Optional[Dict[str, Any]], target: Optional[pep.SettleTarget], outcome: Outcome
) -> None:
    """Settle a tool call; never let a settle error replace the tool's result or exception."""
    if not decision:
        return
    try:
        pep.settle_policy(decision, target=target, outcome=outcome)
    except Exception:
        logger.debug("tool settle failed", exc_info=True)
