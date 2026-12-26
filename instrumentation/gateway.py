"""Model calls sent through the Traccia gateway.

The gateway records a span and checks policies for every model call it proxies. When a
patched client's base URL is the gateway, the SDK sends the call on with only trace
context added: ``traceparent`` / ``tracestate`` from the current span, and the run's
session, user and environment as ``traccia_*`` W3C baggage. The call is then recorded and
checked once, by the gateway, inside the caller's trace.

The run's guardrail summary is still built by the SDK, from the run's spans. So a call left
to the gateway is passed to the run's span processors with the attributes its SDK span would
have had (``count_call``), without recording a span.

The gateway is ``https://gateway.traccia.ai``, plus the URL set with
``init(gateway_url=...)`` or ``TRACCIA_GATEWAY_URL`` (a self-hosted gateway). A base URL
matches when its scheme, host and port are the gateway's and its path is the gateway's
path or below it. Anything else, including a base URL that cannot be read, is not the
gateway, so the SDK records and checks the call as usual.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from urllib.parse import quote, urlsplit

from traccia import runtime_config
from traccia.context import get_current_span, inject_traceparent, inject_tracestate

logger = logging.getLogger(__name__)

DEFAULT_GATEWAY_URL = "https://gateway.traccia.ai"
CONFIG_KEY = "gateway_url"
ENV_VAR = "TRACCIA_GATEWAY_URL"
_DEFAULT_PORTS = {"http": 80, "https": 443}
_logged = False

# scheme, host, port, path without its trailing slash
_Location = Tuple[str, str, int, str]


def _location(url: Any) -> Optional[_Location]:
    try:
        parts = urlsplit(str(url).strip())
        scheme = parts.scheme.lower()
        host = (parts.hostname or "").lower()
        port = parts.port or _DEFAULT_PORTS.get(scheme)
    except (TypeError, ValueError):
        return None
    if scheme not in _DEFAULT_PORTS or not host:
        return None
    return scheme, host, port, parts.path.rstrip("/")


def _gateways() -> List[_Location]:
    configured = runtime_config.get_config_value(CONFIG_KEY) or os.environ.get(ENV_VAR)
    urls = [DEFAULT_GATEWAY_URL] + ([configured] if configured else [])
    return [loc for loc in map(_location, urls) if loc]


def is_gateway_call(resource: Any) -> bool:
    """Whether *resource* (a provider client's resource, such as ``client.chat.completions``) calls the gateway."""
    try:
        base = _location(resource._client.base_url)
    except Exception:
        return False
    if base is None:
        return False
    for scheme, host, port, path in _gateways():
        if base[:3] == (scheme, host, port) and (base[3] == path or base[3].startswith(path + "/")):
            return True
    return False


def _find(headers: Mapping[str, Any], name: str) -> Optional[str]:
    """The key of header *name* in *headers*, matched without case."""
    return next((key for key in headers if isinstance(key, str) and key.lower() == name), None)


def _client_header(resource: Any, name: str) -> Any:
    try:
        defaults = resource._client.default_headers
        key = _find(defaults, name)
        return defaults[key] if key else None
    except Exception:
        return None


def _member(key: str, value: Any) -> Optional[str]:
    """One baggage member, or None for a value that cannot be sent (the gateway would drop it too)."""
    try:
        return f"{key}={quote(str(value), safe='')}"
    except (UnicodeError, ValueError):
        return None


def gateway_headers(resource: Any, extra_headers: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """A copy of the call's extra headers with trace context and the run's context as baggage added.

    Trace context the caller sends, or sets on the client, is kept. Baggage the caller
    sends, or sets on the client, is kept ahead of the SDK's members, so the caller's
    ``traccia_*`` values win.
    """
    global _logged
    headers = dict(extra_headers or {})
    callers_context = any(
        _find(headers, name) is not None or _client_header(resource, name) is not None
        for name in ("traceparent", "tracestate")
    )
    if not callers_context:
        span = get_current_span()
        if span is not None:
            inject_traceparent(headers, span.context)
            inject_tracestate(headers, span.context)

    context = (
        ("traccia_session_id", runtime_config.get_session_id()),
        ("traccia_user_id", runtime_config.get_user_id()),
        ("traccia_environment", runtime_config.get_env()),
    )
    members = [m for m in (_member(key, value) for key, value in context if value) if m]
    if members:
        key = _find(headers, "baggage")
        existing = headers.pop(key) if key else _client_header(resource, "baggage")
        if isinstance(existing, str) and existing.strip():
            members.insert(0, existing.strip())
        headers["baggage"] = ",".join(members)

    if not _logged:
        _logged = True
        logger.debug(
            "Model calls to the Traccia gateway are recorded and policy-checked by the gateway; "
            "the SDK adds trace context only."
        )
    return headers


def count_call(attributes: Mapping[str, Any]) -> None:
    """Count a call left to the gateway towards the current run, as its SDK span would have counted.

    Span processors that take calls without a span (``observe_model_call``) get *attributes*;
    no span is recorded. Without a current span there is no run to count towards. A
    processor's failure is logged and never reaches the caller.
    """
    span = get_current_span()
    if span is None:
        return
    try:
        processors = list(span.tracer._provider._enrichment_processors)
        context = span.context
    except Exception:
        return
    for processor in processors:
        observe = getattr(processor, "observe_model_call", None)
        if observe is None:
            continue
        try:
            observe(attributes, trace_id=context.trace_id, span_id=context.span_id)
        except Exception as exc:
            logger.debug("Could not count a gateway call towards the run: %s", exc)


def _read(attributes: Callable[..., Mapping[str, Any]], *args: Any) -> Mapping[str, Any]:
    """*attributes* called with *args*, or no attributes when they cannot be read."""
    try:
        return attributes(*args)
    except Exception:
        return {}


def send(resource: Any, create: Callable, args: Tuple, kwargs: Dict[str, Any],
         request_attributes: Callable[[], Mapping[str, Any]], reply_attributes: Callable[[Any], Mapping[str, Any]]) -> Any:
    """Send a call to the gateway with trace context added, and count it towards the run.

    *request_attributes* gives the request attributes the call's SDK span would have had,
    and *reply_attributes* the ones it would have added from the reply. A call that fails
    still counts, with its request attributes, as its SDK span would have. Attributes that
    cannot be read are left out; they never stop or change the call.
    """
    kwargs["extra_headers"] = gateway_headers(resource, kwargs.get("extra_headers"))
    attributes = _read(request_attributes)
    try:
        reply = create(*args, **kwargs)
    except BaseException:
        count_call(attributes)
        raise
    count_call({**attributes, **_read(reply_attributes, reply)})
    return reply


async def send_async(resource: Any, create: Callable, args: Tuple, kwargs: Dict[str, Any],
                     request_attributes: Callable[[], Mapping[str, Any]], reply_attributes: Callable[[Any], Mapping[str, Any]]) -> Any:
    """``send`` for an async client."""
    kwargs["extra_headers"] = gateway_headers(resource, kwargs.get("extra_headers"))
    attributes = _read(request_attributes)
    try:
        reply = await create(*args, **kwargs)
    except BaseException:
        count_call(attributes)
        raise
    count_call({**attributes, **_read(reply_attributes, reply)})
    return reply
