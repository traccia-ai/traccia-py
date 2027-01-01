"""Client-side prompt cache with TTL and stale-while-revalidate."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

logger = logging.getLogger("traccia.prompts")

# (backend namespace, name, "label:production" | "version:12"). The namespace is
# "<base_url>|<api key fingerprint>", so two backends or workspaces never share
# an entry for the same prompt name.
CacheKey = Tuple[str, str, str]


@dataclass
class CacheEntry:
    payload: Dict[str, Any]
    fetched_at: float
    etag: Optional[str] = None


class PromptCache:
    """Thread-safe TTL cache. Expired entries remain for SWR until replaced."""

    def __init__(self, ttl_seconds: float = 60.0) -> None:
        self.ttl_seconds = ttl_seconds
        self._entries: Dict[CacheKey, CacheEntry] = {}
        self._lock = threading.Lock()
        self._refreshing: dict[CacheKey, object] = {}

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._refreshing.clear()

    def make_key(
        self,
        name: str,
        *,
        label: Optional[str],
        version: Optional[int],
        namespace: str = "",
    ) -> CacheKey:
        if version is not None:
            return (namespace, name, f"version:{version}")
        return (namespace, name, f"label:{label or 'production'}")

    def get(self, key: CacheKey) -> Optional[Tuple[CacheEntry, bool]]:
        """Return (entry, is_fresh) or None."""
        with self._lock:
            entry = self._entries.get(key)
            if not entry:
                return None
            age = time.time() - entry.fetched_at
            return entry, age < self.ttl_seconds

    def set(self, key: CacheKey, payload: Dict[str, Any], *, etag: Optional[str] = None) -> None:
        with self._lock:
            self._entries[key] = CacheEntry(payload=payload, fetched_at=time.time(), etag=etag)
            # This write supersedes any background refresh still in flight.
            self._refreshing.pop(key, None)

    def begin_refresh(self, key: CacheKey) -> bool:
        """Return True if this caller should perform the background refresh."""
        with self._lock:
            if key in self._refreshing:
                return False
            self._refreshing[key] = object()
            return True

    def end_refresh(self, key: CacheKey) -> None:
        with self._lock:
            self._refreshing.pop(key, None)

    def stale_while_revalidate(
        self,
        key: CacheKey,
        fetch: Callable[[], Tuple[Dict[str, Any], Optional[str]]],
    ) -> None:
        """Kick a daemon thread to refresh; on failure keep last good."""
        token = object()
        with self._lock:
            if key in self._refreshing:
                return
            self._refreshing[key] = token

        def _run() -> None:
            try:
                payload, etag = fetch()
                with self._lock:
                    # clear() or a newer synchronous write invalidates this refresh.
                    if self._refreshing.get(key) is token:
                        self._entries[key] = CacheEntry(
                            payload=payload, fetched_at=time.time(), etag=etag
                        )
            except Exception as exc:
                logger.warning("prompt_stale_served: background refresh failed for %s: %s", key, exc)
            finally:
                with self._lock:
                    if self._refreshing.get(key) is token:
                        del self._refreshing[key]

        try:
            threading.Thread(target=_run, name="traccia-prompt-swr", daemon=True).start()
        except Exception as exc:
            # _run never runs, so its finally cannot release the guard.
            with self._lock:
                if self._refreshing.get(key) is token:
                    del self._refreshing[key]
            logger.warning(
                "prompt_stale_served: background refresh failed to start for %s: %s",
                key,
                exc,
            )
