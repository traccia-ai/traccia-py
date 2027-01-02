"""Anthropic monkey patching for messages.create."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional
from traccia.instrumentation import gateway
from traccia.tracer.span import SpanStatus

_patched = False


def _compute_cost(
    model: Optional[str],
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
    vendor: str = "anthropic",
) -> Optional[float]:
    """Cost of one call, priced like its span: with the vendor it sets as llm.vendor, from the
    shared resolver's table (which includes pricing overrides)."""
    if not model or prompt_tokens is None or completion_tokens is None:
        return None
    try:
        from traccia.cost_resolver import get_resolver
        from traccia.processors.cost_engine import compute_cost as _compute
        return _compute(model, prompt_tokens, completion_tokens, get_resolver().pricing_table, vendor=vendor)
    except Exception:
        return None


def _record_llm_metrics(
    model: Optional[str],
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    duration: Optional[float],
    cost: Optional[float]
):
    """Record LLM metrics if metrics are enabled."""
    try:
        from traccia.metrics.recorder import get_metrics_recorder
        recorder = get_metrics_recorder()
        if not recorder:
            return
        
        # Build attributes — always include per-run agent identity so the ingestion
        # metrics converter can attribute data points to the correct agent.
        attributes = {
            "gen_ai.system": "anthropic",
        }
        if model:
            attributes["gen_ai.request.model"] = model

        try:
            from traccia import runtime_config as _rc
            _aid = _rc.get_agent_id()
            _aname = _rc.get_agent_name()
            _env = _rc.get_env()
            if _aid:
                attributes["agent.id"] = _aid
                attributes["agent_id"] = _aid
            if _aname:
                attributes["agent.name"] = _aname
            if _env:
                attributes["environment"] = _env
        except Exception:
            pass

        # Record token usage
        if input_tokens is not None or output_tokens is not None:
            recorder.record_token_usage(
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                attributes=attributes
            )
        
        # Record duration
        if duration is not None:
            recorder.record_duration(duration, attributes=attributes)
        
        # Record cost
        if cost is not None:
            recorder.record_cost(cost, attributes=attributes)
    except Exception:
        # Silently fail if metrics recording fails
        pass


def _safe_get(obj, path: str, default=None):
    cur = obj
    for part in path.split("."):
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            cur = getattr(cur, part, None)
    return cur if cur is not None else default


def _settle_now(decision, **kwargs) -> None:
    from traccia.governance.pep import finish_llm_call

    finish_llm_call(decision, **kwargs)


def _settle_in_background(target):
    """A settle function for the async wrapper: settles on a worker thread, so the policy server
    never blocks the event loop, in a copy of the caller's context, with the API key, endpoint
    and agent its policy check used. stop_tracing() waits for it."""

    def settle(decision, **kwargs) -> None:
        from traccia.governance.pep import finish_llm_call_in_background

        finish_llm_call_in_background(decision, target=target, **kwargs)

    return settle


def _completion_text(resp: Any) -> Optional[str]:
    """Join the text blocks of an Anthropic Messages reply, or None when it has none."""
    try:
        content = _safe_get(resp, "content")
    except Exception:
        return None
    return _content_text(content)


def _content_text(content: Any) -> Optional[str]:
    """The text of a message's content: the string itself, or its text blocks joined.

    Tool-use, tool-result, thinking and image blocks are left out. Blocks may be SDK
    objects or dicts.
    """
    if isinstance(content, str):
        return content or None
    if not isinstance(content, (list, tuple)):
        return None
    parts = []
    for block in content:
        if _safe_get(block, "type") not in (None, "text"):
            continue
        text = _safe_get(block, "text")
        if isinstance(text, str) and text:
            parts.append(text)
    return "".join(parts) or None


def _prompt_text(kwargs: Dict[str, Any]) -> Optional[str]:
    """The request's system prompt and first 50 messages as "role: text" lines, or None.

    An iterator is left unread: reading it here would leave no messages for the request.
    """
    lines = []
    system = _content_text(kwargs.get("system"))
    if system:
        lines.append(f"system: {system}")
    messages = kwargs.get("messages")
    if isinstance(messages, (list, tuple)):
        for message in messages[:50]:
            text = _content_text(_safe_get(message, "content"))
            if text:
                role = _safe_get(message, "role")
                lines.append(f"{role}: {text}" if role else text)
    return "\n".join(lines) or None


def _reply_attributes(resp) -> Dict[str, Any]:
    """The stop reason and completion text a messages span records from *resp*."""
    attributes: Dict[str, Any] = {}
    stop_reason = _safe_get(resp, "stop_reason")
    if stop_reason:
        attributes["llm.stop_reason"] = stop_reason
    completion = _completion_text(resp)
    if completion:
        attributes["llm.completion"] = completion[:4096]
    return attributes


def _record_response(span, resp, model, t0, decision, settle=_settle_now) -> None:
    # The SDK returns a typed Message whose Usage is not subscriptable; read both
    # typed and dict responses through _safe_get.
    usage = _safe_get(resp, "usage")
    input_tokens_val = _safe_get(usage, "input_tokens")
    output_tokens_val = _safe_get(usage, "output_tokens")
    if usage:
        span.set_attribute("llm.usage.source", "provider_usage")
        # Provide OpenAI-style aliases so downstream processors (cost, etc.)
        # can treat Anthropic uniformly.
        for key, alias, value in (
            ("input_tokens", "prompt", input_tokens_val),
            ("output_tokens", "completion", output_tokens_val),
        ):
            if value is None:
                continue
            span.set_attribute(f"llm.usage.{key}", value)
            if f"llm.usage.{alias}_tokens" not in span.attributes:
                span.set_attribute(f"llm.usage.{alias}_tokens", value)
            span.set_attribute(f"llm.usage.{alias}_source", "provider_usage")
    for key, value in _reply_attributes(resp).items():
        span.set_attribute(key, value)

    # Record metrics
    duration_val = time.perf_counter() - t0
    cost_val = _compute_cost(model, input_tokens_val, output_tokens_val)
    _record_llm_metrics(
        model=model,
        input_tokens=input_tokens_val,
        output_tokens=output_tokens_val,
        duration=duration_val,
        cost=cost_val
    )
    settle(decision, actual_usd=cost_val)


def _record_error(span, exc, model, decision, settle=_settle_now) -> None:
    """A call that failed, or was cancelled, before a response: release its reservation."""
    if decision is not None:
        try:
            settle(decision, release=True)
        except Exception:
            pass
    span.record_exception(exc)
    span.set_status(SpanStatus.ERROR, str(exc) or type(exc).__name__)
    try:
        from traccia.metrics.recorder import get_metrics_recorder
        rec = get_metrics_recorder()
        if rec:
            rec.record_exception(attributes={"gen_ai.system": "anthropic", "gen_ai.request.model": model or "unknown"})
    except Exception:
        pass


def _span_attributes(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    attributes: Dict[str, Any] = {"llm.vendor": "anthropic"}
    model = kwargs.get("model")
    if model:
        attributes["llm.model"] = model
    # A streamed call records no usage, and its prompt alone would be priced as the whole call.
    prompt = None if kwargs.get("stream") is True else _prompt_text(kwargs)
    if prompt:
        attributes["llm.prompt"] = prompt
    return attributes


def _wrap_sync(create_fn):
    def wrapped_create(self, *args, **kwargs):
        if gateway.is_gateway_call(self):  # the gateway records and checks it
            return gateway.send(
                self, create_fn, (self, *args), kwargs, lambda: _span_attributes(kwargs), _reply_attributes
            )
        model = kwargs.get("model")
        t0 = time.perf_counter()
        with _get_tracer("anthropic").start_as_current_span("llm.anthropic.messages", attributes=_span_attributes(kwargs)) as span:
            decision = None
            try:
                from traccia.governance.pep import enforce_llm_call

                decision = enforce_llm_call(kwargs, vendor="anthropic")
                # A reshape may have swapped the model; report and price the one we called.
                model = kwargs.get("model")
                if isinstance(model, str) and model:
                    span.set_attribute("llm.model", model)
                resp = create_fn(self, *args, **kwargs)
                _record_response(span, resp, model, t0, decision)
                return resp
            except BaseException as exc:
                # BaseException too (KeyboardInterrupt), so the reservation is never left held.
                _record_error(span, exc, model, decision)
                raise

    wrapped_create._agent_trace_patched = True
    return wrapped_create


def _wrap_async(create_fn):
    async def wrapped_create(self, *args, **kwargs):
        if gateway.is_gateway_call(self):  # the gateway records and checks it
            return await gateway.send_async(
                self, create_fn, (self, *args), kwargs, lambda: _span_attributes(kwargs), _reply_attributes
            )
        model = kwargs.get("model")
        t0 = time.perf_counter()
        with _get_tracer("anthropic").start_as_current_span("llm.anthropic.messages", attributes=_span_attributes(kwargs)) as span:
            decision = None
            settle = _settle_now
            try:
                from traccia.governance.pep import enforce_llm_call_off_loop

                # On a worker thread, so a slow policy server delays no other task. A call
                # cancelled during the check releases what the check reserves.
                decision, target = await enforce_llm_call_off_loop(kwargs, vendor="anthropic")
                # A reshape may have swapped the model; report and price the one we called.
                model = kwargs.get("model")
                if isinstance(model, str) and model:
                    span.set_attribute("llm.model", model)
                settle = _settle_in_background(target)
                resp = await create_fn(self, *args, **kwargs)
                _record_response(span, resp, model, t0, decision, settle)
                return resp
            except BaseException as exc:
                # BaseException too: a cancelled call (asyncio.CancelledError, a wait_for()
                # timeout) releases its reservation instead of holding it until it expires.
                _record_error(span, exc, model, decision, settle)
                raise

    wrapped_create._agent_trace_patched = True
    return wrapped_create


def patch_anthropic() -> bool:
    """Patch Messages.create and AsyncMessages.create; returns True if patched.

    Client.messages is a cached_property, so patch the resource classes instead.
    """
    global _patched
    if _patched:
        return True
    try:
        from anthropic.resources.messages import AsyncMessages, Messages
    except Exception:
        return False

    for cls, wrap in ((Messages, _wrap_sync), (AsyncMessages, _wrap_async)):
        create_fn = getattr(cls, "create", None)
        if create_fn is None:
            return False
        if not getattr(create_fn, "_agent_trace_patched", False):
            setattr(cls, "create", wrap(create_fn))
    _patched = True
    return True


def _get_tracer(name: str):
    import traccia

    return traccia.get_tracer(name)

