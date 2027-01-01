"""Prompt runtime helpers: load_prompt, prefetch_prompts."""

from __future__ import annotations

import logging
import random
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from traccia.prompts.cache import PromptCache
from traccia.prompts.client import PromptFetchError, fetch_prompt_runtime, resolve_backend_identity
from traccia.prompts.compile import CompileError
from traccia.prompts.prompt import LoadedPrompt

logger = logging.getLogger("traccia.prompts")

_DEFAULT_TTL_S = 60.0
_cache = PromptCache(ttl_seconds=_DEFAULT_TTL_S)
_cache_ttl_s = _DEFAULT_TTL_S
_prompt_api_base: Optional[str] = None
_fetch_impl: Callable[..., Tuple[Dict[str, Any], Optional[str]]] = fetch_prompt_runtime

# Default of configure_prompts(prompt_api_base=...): "not passed", as opposed to None.
_UNSET: Any = object()


def configure_prompts(
    *,
    cache_ttl_s: Optional[float] = None,
    prompt_api_base: Optional[str] = _UNSET,
) -> None:
    """Update prompt client settings (called from init / start_tracing).

    Args:
        cache_ttl_s: Prompt cache TTL in seconds. None keeps the current TTL.
        prompt_api_base: Prompt-runtime base URL override. None clears it, so the
            base is derived from the traces endpoint again; leave it out to keep
            the current override.
    """
    global _cache_ttl_s, _prompt_api_base
    if cache_ttl_s is not None:
        _cache_ttl_s = float(cache_ttl_s)
        _cache.ttl_seconds = _cache_ttl_s
    if prompt_api_base is not _UNSET:
        new_base = (prompt_api_base or "").rstrip("/") or None
        if new_base != _prompt_api_base:
            # Another backend: entries cached for the old one must not be served.
            _cache.clear()
        _prompt_api_base = new_base


def get_prompt_api_base() -> Optional[str]:
    return _prompt_api_base


def reset_prompt_cache() -> None:
    """Clear the in-process prompt cache (tests / process recycle)."""
    _cache.clear()


def _reset_prompt_backend() -> None:
    """Forget the prompt_api_base override and every cached prompt.

    stop_tracing() calls this, so a later init() with another backend, key or no
    override starts clean instead of reusing the previous configuration.
    """
    global _prompt_api_base
    _prompt_api_base = None
    _cache.clear()


def _set_fetch_impl_for_tests(fn: Callable[..., Tuple[Dict[str, Any], Optional[str]]]) -> None:
    global _fetch_impl
    _fetch_impl = fn


def _reset_fetch_impl_for_tests() -> None:
    global _fetch_impl
    _fetch_impl = fetch_prompt_runtime


def _validate_payload(payload: Any, name: str) -> LoadedPrompt:
    """Validate a fetched prompt payload before it can enter the cache."""
    if not isinstance(payload, Mapping):
        raise PromptFetchError(
            f"Invalid prompt payload for '{name}': expected object, got {type(payload).__name__}"
        )
    body = payload.get("body")
    if body is not None and not isinstance(body, Mapping):
        raise PromptFetchError(
            f"Invalid prompt payload for '{name}': expected 'body' to be an object, got {type(body).__name__}"
        )
    model_config = payload.get("model_config")
    if model_config is not None and not isinstance(model_config, Mapping):
        raise PromptFetchError(
            f"Invalid prompt payload for '{name}': expected 'model_config' to be an object, got {type(model_config).__name__}"
        )
    config = payload.get("config")
    if not model_config and config is not None and not isinstance(config, Mapping):
        raise PromptFetchError(
            f"Invalid prompt payload for '{name}': expected 'config' to be an object, got {type(config).__name__}"
        )
    try:
        prompt = LoadedPrompt.from_payload(payload, is_stale=False)
    except Exception as exc:
        raise PromptFetchError(f"Invalid prompt payload for '{name}': {exc}") from exc
    if prompt.type == "chat":
        messages = prompt.body.get("messages")
        if messages is not None and not isinstance(messages, (list, tuple)):
            raise PromptFetchError(
                f"Invalid prompt payload for '{name}': expected 'body.messages' to be a list, got {type(messages).__name__}"
            )
    return prompt


def load_prompt(
    name: str,
    *,
    label: str = "production",
    version: Optional[int] = None,
    fallback: Optional[Mapping[str, Any]] = None,
    force_refresh: bool = False,
) -> LoadedPrompt:
    """
    Fetch a named prompt from Traccia with TTL cache, SWR, and optional fallback.

    Args:
        name: Prompt name in the workspace library.
        label: Deploy label (default production). Ignored when version is set.
        version: Exact version number (mutually exclusive with label).
        fallback: Body to use when fetch fails and no cached value exists.
        force_refresh: Bypass cache and fetch synchronously.

    Returns:
        LoadedPrompt with .compile(**vars), .config, .version, .is_fallback, .is_stale.
    """
    if version is not None:
        resolved_label: Optional[str] = None
    else:
        resolved_label = label

    # Key by the backend this call would reach (base URL + API key fingerprint),
    # so a configuration change never serves another backend's prompt.
    api_key, base_url, namespace = resolve_backend_identity()

    # No key: no cache lookup and no fetch. The fetcher resolves credentials
    # again on its own, so a key set in between would cache that workspace's
    # prompt under the no-key entry and later serve it to no-key calls.
    if not api_key:
        exc = PromptFetchError(
            "Traccia API key not found. Call init(api_key=...) or set TRACCIA_API_KEY before load_prompt."
        )
        if fallback is not None:
            logger.warning("load_prompt fallback used for '%s': %s", name, exc)
            return LoadedPrompt.from_fallback(name, fallback, label=resolved_label)
        raise exc
    key = _cache.make_key(name, label=resolved_label, version=version, namespace=namespace)

    # Pin the fetch to that backend: a background SWR refresh that runs after a
    # configuration change must not store the new backend's prompt under this key.
    pinned: Dict[str, Any] = {}
    if api_key:
        pinned = {"api_key": api_key, "prompt_api_base": base_url}

    def _fetch_validated() -> Tuple[LoadedPrompt, Dict[str, Any], Optional[str]]:
        payload, etag = _fetch_impl(name, label=resolved_label, version=version, **pinned)
        prompt = _validate_payload(payload, name)
        return prompt, payload, etag

    def do_fetch() -> Tuple[Dict[str, Any], Optional[str]]:
        _, payload, etag = _fetch_validated()
        return payload, etag

    if not force_refresh:
        cached = _cache.get(key)
        if cached is not None:
            entry, is_fresh = cached
            if is_fresh:
                return LoadedPrompt.from_payload(entry.payload, is_stale=False)
            # Stale-while-revalidate: serve last good, refresh in background
            _cache.stale_while_revalidate(key, do_fetch)
            logger.info("prompt_stale_served: serving cached prompt for %s", key[1:])
            return LoadedPrompt.from_payload(entry.payload, is_stale=True)

    try:
        prompt, payload, etag = _fetch_validated()
        _cache.set(key, payload, etag=etag)
        return prompt
    except Exception as exc:
        cached = _cache.get(key)
        if cached is not None:
            entry, _ = cached
            logger.warning("prompt_stale_served: fetch failed (%s); using last good cache", exc)
            return LoadedPrompt.from_payload(entry.payload, is_stale=True)

        if fallback is not None:
            logger.warning("load_prompt fallback used for '%s': %s", name, exc)
            return LoadedPrompt.from_fallback(name, fallback, label=resolved_label)

        if isinstance(exc, PromptFetchError):
            raise
        raise PromptFetchError(str(exc)) from exc


def prefetch_prompts(
    names: Sequence[str],
    *,
    label: str = "production",
    jitter_s: float = 1.0,
) -> List[LoadedPrompt]:
    """
    Warm the cache at startup. Optional jitter spreads multi-replica stampede.
    """
    results: List[LoadedPrompt] = []
    for i, name in enumerate(names):
        if i > 0 and jitter_s > 0:
            time.sleep(random.uniform(0, jitter_s))
        results.append(load_prompt(name, label=label, force_refresh=True))
    return results


__all__ = [
    "load_prompt",
    "prefetch_prompts",
    "configure_prompts",
    "reset_prompt_cache",
    "LoadedPrompt",
    "CompileError",
    "PromptFetchError",
]
