"""HTTP client for prompt-runtime fetch."""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Dict, Optional, Tuple
from urllib.parse import quote, urlencode, urlparse

import requests

from traccia import client_config, runtime_config
from traccia.config import DEFAULT_OTLP_TRACE_ENDPOINT

logger = logging.getLogger("traccia.prompts")

DEFAULT_RUNTIME_PATH = "/api/v1/prompt-runtime/prompts/{name}"


class PromptFetchError(RuntimeError):
    """Raised when the prompt runtime API is unreachable or returns an error."""


def derive_base_url(traces_endpoint: str) -> str:
    parsed = urlparse(traces_endpoint)
    return f"{parsed.scheme}://{parsed.netloc}"


def _resolve_backend(
    *,
    api_key: Optional[str] = None,
    endpoint: Optional[str] = None,
    prompt_api_base: Optional[str] = None,
) -> Tuple[Optional[str], str]:
    """Return (api_key or None, base_url) without raising when no key is set."""
    import os

    key, traces = client_config.resolve_credentials(api_key=api_key, endpoint=endpoint)
    traces = traces or DEFAULT_OTLP_TRACE_ENDPOINT

    base = prompt_api_base
    if not base:
        try:
            from traccia.prompts import get_prompt_api_base

            base = get_prompt_api_base()
        except Exception:
            base = None
    if not base:
        base = os.environ.get("TRACCIA_PROMPT_API_BASE")
    if not base:
        base = derive_base_url(traces)
    return key or None, str(base).rstrip("/")


def resolve_credentials(
    *,
    api_key: Optional[str] = None,
    endpoint: Optional[str] = None,
    prompt_api_base: Optional[str] = None,
) -> Tuple[str, str]:
    """Return (api_key, base_url) from args, init(), env, or SDK config.

    Prefer prompt_api_base / TRACCIA_PROMPT_API_BASE when set; otherwise derive from the traces endpoint.
    """
    key, base = _resolve_backend(
        api_key=api_key, endpoint=endpoint, prompt_api_base=prompt_api_base
    )
    if not key:
        raise PromptFetchError(
            "Traccia API key not found. Call init(api_key=...) or set TRACCIA_API_KEY before load_prompt."
        )
    return key, base


def key_fingerprint(api_key: Optional[str]) -> str:
    """Short, one-way fingerprint of an API key, safe to keep in memory or logs."""
    if not api_key:
        return "-"
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


def resolve_backend_identity() -> Tuple[Optional[str], str, str]:
    """Return (api_key, base_url, namespace) for the backend load_prompt would call now.

    The namespace is "<base_url>|<key fingerprint>": the API key selects the
    workspace, the base URL the server. It holds no plaintext credential.
    Never raises: a missing key or unreadable config gives a namespace of its own.
    """
    try:
        key, base = _resolve_backend()
    except Exception:
        return None, "", "?|-"
    return key, base, f"{base}|{key_fingerprint(key)}"


def fetch_prompt_runtime(
    name: str,
    *,
    label: Optional[str] = None,
    version: Optional[int] = None,
    api_key: Optional[str] = None,
    endpoint: Optional[str] = None,
    prompt_api_base: Optional[str] = None,
    timeout: float = 5.0,
    session: Optional[requests.Session] = None,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """GET /api/v1/prompt-runtime/prompts/{name}. Returns (payload, etag)."""
    if label and version is not None:
        raise ValueError("Pass label or version, not both")

    key, base_url = resolve_credentials(
        api_key=api_key, endpoint=endpoint, prompt_api_base=prompt_api_base
    )
    params: Dict[str, Any] = {}
    if version is not None:
        params["version"] = version
    elif label:
        params["label"] = label
    else:
        params["label"] = "production"

    url = f"{base_url}{DEFAULT_RUNTIME_PATH.format(name=quote(name, safe=''))}"
    if params:
        url = f"{url}?{urlencode(params)}"

    http = session or requests.Session()
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
    try:
        with runtime_config.sdk_traffic():
            resp = http.get(url, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        raise PromptFetchError(f"Failed to fetch prompt '{name}': {exc}") from exc

    if resp.status_code == 404:
        raise PromptFetchError(f"Prompt '{name}' not found")
    if resp.status_code >= 400:
        detail = resp.text[:200] if resp.text else resp.reason
        raise PromptFetchError(f"Prompt fetch failed ({resp.status_code}): {detail}")

    try:
        payload = resp.json()
    except ValueError as exc:
        raise PromptFetchError(f"Invalid JSON from prompt runtime for '{name}'") from exc

    etag = resp.headers.get("ETag")
    return payload, etag
