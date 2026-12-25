"""TRC-290: the prompt cache must not survive a change of backend, workspace or key.

These tests drive the real fetch path (resolve credentials -> URL -> HTTP) and stub
only the HTTP session, so each "backend" is a base URL + API key pair that serves
its own content for the same prompt name and label.
"""

from __future__ import annotations

import functools
import threading
import time
from typing import Dict, List, Tuple

import pytest

import traccia
import traccia.prompts as prompts_mod
from traccia import client_config
from traccia.config import load_config
from traccia.errors import ConfigError
from traccia.prompts import (
    PromptFetchError,
    configure_prompts,
    get_prompt_api_base,
    load_prompt,
    reset_prompt_cache,
)
from traccia.prompts.client import fetch_prompt_runtime, key_fingerprint, resolve_backend_identity

CRED_ENV = (
    "TRACCIA_API_KEY",
    "TRACCIA_ENDPOINT",
    "TRACCIA_PROMPT_API_BASE",
    "AGENT_DASHBOARD_API_KEY",
    "AGENT_DASHBOARD_ENDPOINT",
)

BASE_A = "http://backend-a.test"
BASE_B = "http://backend-b.test"
KEY_A = "tr_workspace_a_secret_key"
KEY_B = "tr_workspace_b_secret_key"


def _payload(text: str, version: int = 1) -> dict:
    return {
        "name": "greet",
        "type": "text",
        "version": version,
        "version_id": f"vid-{text}",
        "label": "production",
        "body": {"text": text},
    }


class _Resp:
    def __init__(self, status: int, payload: dict | None = None) -> None:
        self.status_code = status
        self._payload = payload
        self.headers: Dict[str, str] = {}
        self.text = "" if payload is not None else "not found"
        self.reason = "Not Found"

    def json(self) -> dict:
        return self._payload  # type: ignore[return-value]


class FakeBackends:
    """Fake HTTP session: content per (base URL, API key); records every request."""

    def __init__(self) -> None:
        self.content: Dict[Tuple[str, str], str] = {}
        self.down: set = set()
        self.calls: List[Tuple[str, str]] = []
        self.gate: threading.Event | None = None
        self.lock = threading.Lock()

    def serve(self, base: str, key: str, text: str) -> None:
        self.content[(base, key)] = text

    def get(self, url: str, headers=None, timeout=None):  # noqa: ARG002
        if self.gate is not None:
            assert self.gate.wait(5), "test gate never opened"
        key = headers["Authorization"].removeprefix("Bearer ")
        base = url.split("/api/v1/")[0]
        with self.lock:
            self.calls.append((base, key))
        if base in self.down:
            import requests

            raise requests.ConnectionError(f"{base} is down")
        text = self.content.get((base, key))
        if text is None:
            return _Resp(404)
        return _Resp(200, _payload(text))


@pytest.fixture
def backends(monkeypatch, tmp_path):
    traccia.stop_tracing()  # an earlier test may have left the SDK initialized
    for name in CRED_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert not load_config().tracing.api_key

    client_config.clear_client_config()
    prompts_mod._reset_prompt_backend()
    configure_prompts(cache_ttl_s=60)

    fake = FakeBackends()
    fake.serve(BASE_A, KEY_A, "Hello from A")
    fake.serve(BASE_B, KEY_A, "Hello from B")
    fake.serve(BASE_A, KEY_B, "Hello from A, workspace B")
    # The real fetch (credential resolution, URL, headers) with only the HTTP
    # session swapped, so nothing else in the SDK sees the fake.
    prompts_mod._set_fetch_impl_for_tests(functools.partial(fetch_prompt_runtime, session=fake))
    yield fake
    prompts_mod._reset_fetch_impl_for_tests()

    client_config.clear_client_config()
    prompts_mod._reset_prompt_backend()
    configure_prompts(cache_ttl_s=60)
    traccia.stop_tracing()


def _text(prompt) -> str:
    return prompt.body["text"]


# --- The ticket's reproduction -------------------------------------------------


def test_reconfigured_base_fetches_from_new_backend(backends):
    """Ticket steps 1-3: load from A, reconfigure to B, load again -> B is fetched."""
    client_config.set_client_config(KEY_A, "http://ignored.test/v1/traces")
    configure_prompts(prompt_api_base=BASE_A)
    assert _text(load_prompt("greet")) == "Hello from A"

    configure_prompts(prompt_api_base=BASE_B)
    second = load_prompt("greet")

    assert _text(second) == "Hello from B"
    assert second.is_stale is False
    assert backends.calls == [(BASE_A, KEY_A), (BASE_B, KEY_A)]


def test_switching_api_key_fetches_the_other_workspace(backends):
    """Same server, another key (workspace): must not reuse the first workspace's prompt."""
    configure_prompts(prompt_api_base=BASE_A)
    client_config.set_client_config(KEY_A, "http://ignored.test/v1/traces")
    assert _text(load_prompt("greet")) == "Hello from A"

    client_config.set_client_config(KEY_B, "http://ignored.test/v1/traces")
    assert _text(load_prompt("greet")) == "Hello from A, workspace B"
    assert backends.calls == [(BASE_A, KEY_A), (BASE_A, KEY_B)]


def test_endpoint_change_without_prompt_base_fetches_new_backend(backends):
    """Base derived from the traces endpoint (no override) is part of the identity too."""
    client_config.set_client_config(KEY_A, f"{BASE_A}/v1/traces")
    assert _text(load_prompt("greet")) == "Hello from A"

    client_config.set_client_config(KEY_A, f"{BASE_B}/v1/traces")
    assert _text(load_prompt("greet")) == "Hello from B"
    assert backends.calls == [(BASE_A, KEY_A), (BASE_B, KEY_A)]


def test_env_change_without_init_fetches_new_backend(backends, monkeypatch):
    """No init(): credentials come from env, and changing them changes the backend."""
    monkeypatch.setenv("TRACCIA_API_KEY", KEY_A)
    monkeypatch.setenv("TRACCIA_PROMPT_API_BASE", BASE_A)
    assert _text(load_prompt("greet")) == "Hello from A"

    monkeypatch.setenv("TRACCIA_PROMPT_API_BASE", BASE_B)
    assert _text(load_prompt("greet")) == "Hello from B"

    monkeypatch.setenv("TRACCIA_PROMPT_API_BASE", BASE_A)
    monkeypatch.setenv("TRACCIA_API_KEY", KEY_B)
    assert _text(load_prompt("greet")) == "Hello from A, workspace B"
    assert backends.calls == [(BASE_A, KEY_A), (BASE_B, KEY_A), (BASE_A, KEY_B)]


def test_reinit_with_another_backend_fetches_new_backend(backends):
    """init(A) -> load -> stop_tracing -> init(B) -> load must return B's prompt."""
    traccia.init(
        api_key=KEY_A, endpoint=f"{BASE_A}/v1/traces", agent_id="agent-1",
        auto_start_trace=False, enable_patching=False,
    )
    assert _text(load_prompt("greet")) == "Hello from A"
    traccia.stop_tracing()

    traccia.init(
        api_key=KEY_A, endpoint=f"{BASE_B}/v1/traces", agent_id="agent-1",
        auto_start_trace=False, enable_patching=False,
    )
    assert _text(load_prompt("greet")) == "Hello from B"
    assert backends.calls == [(BASE_A, KEY_A), (BASE_B, KEY_A)]


def test_stop_tracing_forgets_prompt_api_base_override(backends):
    """init(prompt_api_base=B) then a plain init(): the old override must not linger."""
    traccia.init(
        api_key=KEY_A, endpoint=f"{BASE_A}/v1/traces", agent_id="agent-1",
        auto_start_trace=False, enable_patching=False, prompt_api_base=BASE_B,
    )
    assert get_prompt_api_base() == BASE_B
    assert _text(load_prompt("greet")) == "Hello from B"
    traccia.stop_tracing()
    assert get_prompt_api_base() is None

    traccia.init(
        api_key=KEY_A, endpoint=f"{BASE_A}/v1/traces", agent_id="agent-1",
        auto_start_trace=False, enable_patching=False,
    )
    assert _text(load_prompt("greet")) == "Hello from A"


# --- Stale / fallback paths must stay within one backend -----------------------


def test_failed_fetch_on_new_backend_does_not_serve_old_backend(backends):
    """B is down: the last good copy from A is not B's last good copy."""
    client_config.set_client_config(KEY_A, f"{BASE_A}/v1/traces")
    assert _text(load_prompt("greet")) == "Hello from A"

    backends.down.add(BASE_B)
    client_config.set_client_config(KEY_A, f"{BASE_B}/v1/traces")
    with pytest.raises(PromptFetchError):
        load_prompt("greet")

    fb = load_prompt("greet", fallback={"type": "text", "text": "fallback"})
    assert fb.is_fallback is True
    assert _text(fb) == "fallback"


def test_failed_fetch_on_same_backend_still_serves_last_good(backends):
    """Unchanged behavior: same backend, fetch fails -> last good copy, marked stale."""
    client_config.set_client_config(KEY_A, f"{BASE_A}/v1/traces")
    assert _text(load_prompt("greet")) == "Hello from A"

    backends.down.add(BASE_A)
    again = load_prompt("greet", force_refresh=True)
    assert _text(again) == "Hello from A"
    assert again.is_stale is True


def test_background_refresh_stays_on_the_backend_it_was_started_for(backends):
    """A stale entry for A starts an SWR refresh; switching to B meanwhile must not
    make that refresh fetch B or store B's prompt under A's key."""
    client_config.set_client_config(KEY_A, f"{BASE_A}/v1/traces")
    configure_prompts(cache_ttl_s=0.05)
    assert _text(load_prompt("greet")) == "Hello from A"
    time.sleep(0.08)

    backends.serve(BASE_A, KEY_A, "Hello from A v2")
    backends.gate = threading.Event()  # hold the refresh until we have switched
    stale = load_prompt("greet")
    assert stale.is_stale is True and _text(stale) == "Hello from A"

    client_config.set_client_config(KEY_A, f"{BASE_B}/v1/traces")
    backends.gate.set()
    deadline = time.time() + 3
    while time.time() < deadline and len(backends.calls) < 2:
        time.sleep(0.01)
    time.sleep(0.05)  # let the refresh thread store its result
    assert backends.calls[1] == (BASE_A, KEY_A), "SWR refresh went to the new backend"

    configure_prompts(cache_ttl_s=60)
    assert _text(load_prompt("greet")) == "Hello from B"
    client_config.set_client_config(KEY_A, f"{BASE_A}/v1/traces")
    assert _text(load_prompt("greet")) == "Hello from A v2"




def _failed_init(**kwargs) -> None:
    """A start that applies the prompt settings and then raises, so tracing never starts.

    The next init() then runs in full instead of returning the running provider. This
    calls start_tracing() because init() rejects use_otlp=False with no exporter before
    any setting is applied.
    """
    with pytest.raises(ConfigError):
        traccia.start_tracing(
            agent_id="agent-1", enable_patching=False, use_otlp=False, **kwargs,
        )


def test_reinit_without_prompt_api_base_drops_the_old_override(backends):
    """init(prompt_api_base=B) then init() with another key and none.

    The new workspace's key must go to the host derived from the new endpoint, not to B.
    """
    _failed_init(api_key=KEY_A, prompt_api_base=BASE_B)
    assert get_prompt_api_base() == BASE_B

    traccia.init(
        api_key=KEY_B, endpoint=f"{BASE_A}/v1/traces", agent_id="agent-1",
        auto_start_trace=False, enable_patching=False,
    )
    assert get_prompt_api_base() is None
    assert _text(load_prompt("greet")) == "Hello from A, workspace B"
    assert backends.calls == [(BASE_A, KEY_B)]


def test_reinit_still_takes_prompt_api_base_from_env(backends, monkeypatch):
    """TRACCIA_PROMPT_API_BASE is the override when init() is given none."""
    _failed_init(api_key=KEY_A, prompt_api_base=BASE_A)
    assert get_prompt_api_base() == BASE_A

    monkeypatch.setenv("TRACCIA_PROMPT_API_BASE", BASE_B)
    traccia.init(
        api_key=KEY_A, endpoint=f"{BASE_A}/v1/traces", agent_id="agent-1",
        auto_start_trace=False, enable_patching=False,
    )
    assert get_prompt_api_base() == BASE_B
    assert _text(load_prompt("greet")) == "Hello from B"
    assert backends.calls == [(BASE_B, KEY_A)]

def test_configure_prompts_keeps_or_clears_the_override(backends):
    """Leaving prompt_api_base out keeps the override; passing None clears it."""
    configure_prompts(prompt_api_base=BASE_B)
    configure_prompts(cache_ttl_s=30)
    assert get_prompt_api_base() == BASE_B

    configure_prompts(prompt_api_base=None)
    assert get_prompt_api_base() is None
    client_config.set_client_config(KEY_A, f"{BASE_A}/v1/traces")
    assert _text(load_prompt("greet")) == "Hello from A"
    assert backends.calls == [(BASE_A, KEY_A)]

# --- No regressions in normal caching ------------------------------------------


def test_same_backend_still_hits_cache(backends):
    client_config.set_client_config(KEY_A, f"{BASE_A}/v1/traces")
    configure_prompts(prompt_api_base=BASE_A)
    for _ in range(5):
        assert _text(load_prompt("greet")) == "Hello from A"
    # init() calls configure_prompts again with the same base: no invalidation.
    configure_prompts(cache_ttl_s=60, prompt_api_base=BASE_A + "/")
    assert _text(load_prompt("greet")) == "Hello from A"
    assert backends.calls == [(BASE_A, KEY_A)]


def test_switching_back_reuses_each_backends_own_entry(backends):
    """Key/endpoint switches keep per-backend entries apart; each serves its own."""
    client_config.set_client_config(KEY_A, f"{BASE_A}/v1/traces")
    assert _text(load_prompt("greet")) == "Hello from A"
    client_config.set_client_config(KEY_A, f"{BASE_B}/v1/traces")
    assert _text(load_prompt("greet")) == "Hello from B"
    client_config.set_client_config(KEY_A, f"{BASE_A}/v1/traces")
    assert _text(load_prompt("greet")) == "Hello from A"
    client_config.set_client_config(KEY_A, f"{BASE_B}/v1/traces")
    assert _text(load_prompt("greet")) == "Hello from B"
    assert backends.calls == [(BASE_A, KEY_A), (BASE_B, KEY_A)]


def test_label_and_version_still_separate_entries_within_a_backend(backends):
    client_config.set_client_config(KEY_A, f"{BASE_A}/v1/traces")
    load_prompt("greet")
    load_prompt("greet", label="staging")
    load_prompt("greet", version=1)
    load_prompt("greet")
    assert len(backends.calls) == 3


# --- Cache keys never hold plaintext credentials -------------------------------


def test_cache_keys_hold_no_plaintext_api_key(backends):
    client_config.set_client_config(KEY_A, f"{BASE_A}/v1/traces")
    load_prompt("greet")
    client_config.set_client_config(KEY_B, f"{BASE_A}/v1/traces")
    load_prompt("greet")

    keys = list(prompts_mod._cache._entries.keys())
    assert len(keys) == 2
    flat = repr(keys)
    assert KEY_A not in flat and KEY_B not in flat
    assert key_fingerprint(KEY_A) in flat and key_fingerprint(KEY_B) in flat


def test_identity_without_key_does_not_raise(backends):
    key, base, namespace = resolve_backend_identity()
    assert key is None
    assert namespace.endswith("|-")


def test_fingerprint_is_stable_and_distinct():
    assert key_fingerprint(KEY_A) == key_fingerprint(KEY_A)
    assert key_fingerprint(KEY_A) != key_fingerprint(KEY_B)
    assert len(key_fingerprint(KEY_A)) == 16
    assert key_fingerprint(None) == key_fingerprint("") == "-"


def test_reset_prompt_cache_still_clears(backends):
    client_config.set_client_config(KEY_A, f"{BASE_A}/v1/traces")
    load_prompt("greet")
    reset_prompt_cache()
    load_prompt("greet")
    assert len(backends.calls) == 2
