"""Policy checks on outbound HTTP requests (TRC-307 Environment Boundary).

With ``check_outbound_http=True`` on init() (or ``TRACCIA_CHECK_OUTBOUND_HTTP=1``),
every HTTP request an agent sends inside ``@govern`` is checked before it goes out,
as an ``http_request`` action. An Environment Boundary policy can then stop an
agent outside production from calling a production URL, even when the call is
not a governed tool.

Every redirect hop is checked, not only the first URL:

- ``requests``: ``Session.send`` runs once per hop (``resolve_redirects`` calls it).
- ``httpx``: ``Client._send_single_request`` / ``AsyncClient._send_single_request``
  run once per hop.

Only the destination is sent for the check: scheme, host, port and path. User
names, passwords, query strings and fragments never leave the process, since they
can carry credentials (signed URLs, tokens).

With the destination goes ``request_fingerprint``: an HMAC-SHA256, keyed with the
SDK's API key, of the method, the full URL (query included, user info and fragment
removed) and a SHA-256 of the body. It is opaque to Traccia and binds an approval to
the exact request a person approved: the same destination with another query or
body is another request. The body hash is ``none`` without a body.

A body that cannot be read without consuming it (a file, generator or stream) cannot
be verified. Its fingerprint then mixes in a fresh random nonce, so it never matches
another request: an approval for such a call is never reused, and a retry is held for
approval again. Traccia still sees the destination and method. To retry an approved
call, send its body as ``bytes`` or ``str``.

``patch_status()`` reports which clients are actually checked. When outbound checks
are on but an installed client could not be patched (an unsupported httpx version),
a warning is logged once, and that client's requests are not checked.

The SDK's own requests (policy checks, settle, OTLP export, prompt and eval
runtime) run inside ``runtime_config.sdk_traffic()`` and are never checked. A request
from user code is checked even when it goes to the Traccia host. Requests made while a
check is running are never checked either. A deny raises ``AgentBlockedError`` and a held approval
``ApprovalPending`` before anything is sent. When Traccia gives no answer, the
policy fail mode applies, as for every other check.
"""

from __future__ import annotations

import contextvars
import hashlib
import hmac
import logging
import os
import secrets
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

from traccia import runtime_config
from traccia.runtime_config import sdk_traffic  # noqa: F401  (re-exported)

logger = logging.getLogger("traccia.governance")

CONFIG_KEY = "check_outbound_http"
_TRUTHY = {"1", "true", "yes", "on"}
_checking: contextvars.ContextVar[bool] = contextvars.ContextVar("traccia_outbound_checking", default=False)
_patched = {"requests": False, "httpx": False}
# Per client: "patched", "not_installed" or "unsupported".
_status = {"requests": "not_installed", "httpx": "not_installed"}
_warned: set = set()
# Body of a request that is not known (not passed by the caller).
UNHASHED = "unhashed"
NO_BODY = "none"


def enabled() -> bool:
    configured = runtime_config.get_config_value(CONFIG_KEY)
    if configured is not None:
        return bool(configured)
    return os.environ.get("TRACCIA_CHECK_OUTBOUND_HTTP", "").strip().lower() in _TRUTHY


def set_enabled(value: bool) -> None:
    runtime_config.set_config_value(CONFIG_KEY, bool(value))
    if value:
        patch_outbound_http()


def should_check(url: str) -> bool:
    """Whether to check this request. The SDK's own traffic is exempt; no host is."""
    if _checking.get() or runtime_config.is_sdk_traffic():
        return False
    if not enabled() or not runtime_config.pep_enabled():
        return False
    return bool(urlsplit(url).hostname)


def sanitize_destination(url: str) -> str:
    """scheme://host[:port]/path of a URL: no user info, query or fragment.

    The policy matcher needs only these parts. Anything else can carry
    credentials, so it is never sent.
    """
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if not host:
        return ""
    if ":" in host:
        host = f"[{host}]"
    try:
        port = parts.port
    except ValueError:
        port = None
    out = f"{parts.scheme.lower()}://{host}" if parts.scheme else host
    if port:
        out += f":{port}"
    return out + (parts.path or "")


def body_digest(body: Any) -> str:
    """SHA-256 hex of a request body's exact bytes, ``none`` without one, ``unhashed`` when unknown."""
    if body is None or body == b"" or body == "":
        return NO_BODY
    if isinstance(body, str):
        body = body.encode("utf-8")
    if isinstance(body, (bytes, bytearray, memoryview)):
        return hashlib.sha256(bytes(body)).hexdigest()
    return UNHASHED  # a file, generator or stream: reading it would consume it


def _url_without_fragment(url: str) -> str:
    """The full URL with its query, without user info or fragment."""
    parts = urlsplit(url)
    netloc = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, ""))


def request_fingerprint(method: str, url: str, body_hash: str, api_key: Optional[str]) -> Optional[str]:
    """Opaque identity of one request, keyed with the API key. None without a key.

    A body that could not be hashed (``unhashed``) gets a fresh random nonce, so its
    fingerprint never matches another request and an approval for it is never reused.
    """
    if not api_key:
        return None
    if body_hash == UNHASHED:
        body_hash = f"{UNHASHED}:{secrets.token_hex(16)}"
    message = "\n".join((str(method or "GET").upper(), _url_without_fragment(url), body_hash))
    return hmac.new(api_key.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()


def _api_key() -> Optional[str]:
    try:
        from traccia import client_config

        key, _endpoint = client_config.resolve_credentials()
        return key or None
    except Exception:
        return None


def check_request(method: str, url: str, body_hash: str = UNHASHED) -> None:
    """Check one outbound request (one hop). Raises when the call must not be sent."""
    if not should_check(url):
        return
    from traccia.governance.pep import check_policy

    verb = str(method or "GET").upper()
    request_input = {"url": sanitize_destination(url), "method": verb}
    fingerprint = request_fingerprint(verb, url, body_hash, _api_key())
    if fingerprint:
        request_input["request_fingerprint"] = fingerprint
    token = _checking.set(True)
    try:
        check_policy(
            action={"type": "http_request", "name": "http_request", "method": verb},
            context={"input": request_input},
        )
    finally:
        _checking.reset(token)


async def check_request_async(method: str, url: str, body_hash: str = UNHASHED) -> None:
    if not should_check(url):
        return
    import asyncio

    ctx = contextvars.copy_context()
    await asyncio.get_running_loop().run_in_executor(None, ctx.run, check_request, method, url, body_hash)


def _httpx_body_hash(request: Any) -> str:
    try:
        return body_digest(request.content)  # raises RequestNotRead for an unread stream
    except Exception:
        pass
    stream = getattr(request, "stream", None)
    if stream is None:
        return NO_BODY
    try:
        import httpx

        if isinstance(stream, httpx.ByteStream):  # in-memory bytes (a redirect hop): safe to re-read
            return body_digest(b"".join(stream))
    except Exception:
        pass
    return UNHASHED


def _patch_requests() -> bool:
    if _patched["requests"]:
        return True
    try:
        import requests
    except Exception:
        _status["requests"] = "not_installed"
        return False
    original = requests.Session.send
    if getattr(original, "_traccia_outbound", False):
        _patched["requests"] = True
        _status["requests"] = "patched"
        return True

    def send(self: Any, request: Any, **kwargs: Any):
        check_request(
            getattr(request, "method", "GET"), str(getattr(request, "url", "")), body_digest(getattr(request, "body", None))
        )
        return original(self, request, **kwargs)

    send._traccia_outbound = True  # type: ignore[attr-defined]
    requests.Session.send = send
    _patched["requests"] = True
    _status["requests"] = "patched"
    return True


def _patch_httpx() -> bool:
    if _patched["httpx"]:
        return True
    try:
        import httpx
    except Exception:
        _status["httpx"] = "not_installed"
        return False
    sync_original = getattr(httpx.Client, "_send_single_request", None)
    async_original = getattr(httpx.AsyncClient, "_send_single_request", None)
    if sync_original is None or async_original is None:
        _status["httpx"] = "unsupported"
        return False
    if not getattr(sync_original, "_traccia_outbound", False):
        def send_single(self: Any, request: Any, *args: Any, **kwargs: Any):
            check_request(request.method, str(request.url), _httpx_body_hash(request))
            return sync_original(self, request, *args, **kwargs)

        send_single._traccia_outbound = True  # type: ignore[attr-defined]
        httpx.Client._send_single_request = send_single
    if not getattr(async_original, "_traccia_outbound", False):
        async def send_single_async(self: Any, request: Any, *args: Any, **kwargs: Any):
            await check_request_async(request.method, str(request.url), _httpx_body_hash(request))
            return await async_original(self, request, *args, **kwargs)

        send_single_async._traccia_outbound = True  # type: ignore[attr-defined]
        httpx.AsyncClient._send_single_request = send_single_async
    _patched["httpx"] = True
    _status["httpx"] = "patched"
    return True


def patch_status() -> dict:
    """Which HTTP clients are checked: "patched", "not_installed" or "unsupported" each."""
    return dict(_status)


def _warn_unchecked() -> None:
    if not enabled():
        return
    for client, state in _status.items():
        if state == "unsupported" and client not in _warned:
            _warned.add(client)
            version = ""
            try:
                version = " " + __import__(client).__version__
            except Exception:
                pass
            logger.warning(
                "check_outbound_http is on, but %s%s is not supported: its requests are NOT checked. "
                "Supported: requests>=2.25, httpx>=0.23.",
                client, version,
            )


def patch_outbound_http() -> dict:
    """Install the checks on the installed HTTP clients. Safe to call twice.

    Returns {client: True/False} for whether each one is checked; see
    ``patch_status()`` for why a client is not.
    """
    result = {"requests": _patch_requests(), "httpx": _patch_httpx()}
    _warn_unchecked()
    return result
