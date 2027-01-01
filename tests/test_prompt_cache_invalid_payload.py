"""Malformed prompt payloads must not poison the cache or bypass fallback."""

from __future__ import annotations

import functools
import threading
import time
from typing import Any, Dict

import pytest

import traccia.prompts as prompts_mod
from traccia import client_config
from traccia.prompts import (
    PromptFetchError,
    configure_prompts,
    load_prompt,
    reset_prompt_cache,
)
from traccia.prompts.client import fetch_prompt_runtime

BASE = "http://prompt-backend.test"
KEY = "tr_test_key"

INVALID_PAYLOADS = [
    pytest.param([], id="list"),
    pytest.param(None, id="null"),
    pytest.param("oops", id="string"),
    pytest.param(123, id="number"),
    pytest.param({"name": "p", "type": "text", "body": "not-a-dict"}, id="body_str"),
    pytest.param({"name": "p", "type": "text", "body": ""}, id="body_empty_str"),
    pytest.param({"name": "p", "type": "text", "body": []}, id="body_empty_list"),
    pytest.param({"name": "p", "type": "text", "body": 123}, id="body_int"),
    pytest.param(
        {"name": "p", "type": "text", "body": [["k", "v"]]}, id="body_pairs_list"
    ),
    pytest.param(
        {"name": "p", "type": "text", "body": {"text": "hi"}, "model_config": "bad"},
        id="model_config_str",
    ),
    pytest.param(
        {
            "name": "p",
            "type": "text",
            "body": {"text": "hi"},
            "model_config": [["a", 1]],
        },
        id="model_config_pairs",
    ),
    pytest.param(
        {"name": "p", "type": "text", "body": {"text": "hi"}, "config": "bad"},
        id="config_str",
    ),
    pytest.param(
        {
            "name": "p",
            "type": "text",
            "body": {"text": "hi"},
            "model_config": {},
            "config": "bad",
        },
        id="empty_model_config_bad_config",
    ),
    pytest.param(
        {"name": "p", "type": "chat", "body": {"messages": "not-a-list"}},
        id="chat_messages_str",
    ),
    pytest.param(
        {"name": "p", "type": "chat", "body": {"messages": {"role": "user"}}},
        id="chat_messages_dict",
    ),
]

VALID_TEXT = {
    "name": "p",
    "type": "text",
    "version": 1,
    "version_id": "v1",
    "label": "production",
    "body": {"text": "last good"},
}

FALLBACK = {"type": "text", "text": "safe fallback"}


@pytest.fixture(autouse=True)
def _clean_prompt_state():
    client_config.set_client_config(KEY, f"{BASE}/v1/traces")
    prompts_mod._reset_prompt_backend()
    configure_prompts(cache_ttl_s=60)
    prompts_mod._set_fetch_impl_for_tests(lambda *a, **kw: (VALID_TEXT, None))
    yield
    prompts_mod._reset_fetch_impl_for_tests()
    prompts_mod._reset_prompt_backend()
    configure_prompts(cache_ttl_s=60)
    client_config.clear_client_config()


@pytest.mark.parametrize("bad_payload", INVALID_PAYLOADS)
def test_invalid_payload_uses_fallback_and_leaves_cache_empty(bad_payload: Any):
    prompts_mod._set_fetch_impl_for_tests(lambda *a, **kw: (bad_payload, None))

    loaded = load_prompt("p", fallback=FALLBACK)

    assert loaded.is_fallback is True
    assert loaded.compile() == "safe fallback"
    assert prompts_mod._cache._entries == {}


@pytest.mark.parametrize("bad_payload", INVALID_PAYLOADS)
def test_invalid_payload_without_fallback_raises_prompt_fetch_error(bad_payload: Any):
    prompts_mod._set_fetch_impl_for_tests(lambda *a, **kw: (bad_payload, None))

    with pytest.raises(PromptFetchError, match="Invalid prompt payload"):
        load_prompt("p")

    assert prompts_mod._cache._entries == {}


@pytest.mark.parametrize("bad_payload", INVALID_PAYLOADS)
def test_invalid_force_refresh_preserves_last_good_cache(bad_payload: Any):
    assert load_prompt("p").compile() == "last good"

    prompts_mod._set_fetch_impl_for_tests(lambda *a, **kw: (bad_payload, '"bad"'))
    stale = load_prompt("p", force_refresh=True, fallback=FALLBACK)

    assert stale.is_stale is True
    assert stale.is_fallback is False
    assert stale.compile() == "last good"

    # Subsequent fresh read must still serve the last good entry, not the bad payload.
    again = load_prompt("p")
    assert again.is_stale is False
    assert again.compile() == "last good"


def test_invalid_swr_refresh_does_not_overwrite_last_good_cache(monkeypatch):
    cache = prompts_mod.PromptCache(ttl_seconds=60)
    monkeypatch.setattr(prompts_mod, "_cache", cache)
    started = threading.Event()
    finished = threading.Event()

    def good_fetch(name, **kwargs):
        return VALID_TEXT, '"v1"'

    prompts_mod._set_fetch_impl_for_tests(good_fetch)
    assert load_prompt("p").compile() == "last good"

    with cache._lock:
        for entry in cache._entries.values():
            entry.fetched_at -= 120

    def bad_swr_fetch(name, **kwargs):
        started.set()
        try:
            return {"name": "p", "type": "text", "body": "not-a-dict"}, '"bad"'
        finally:
            finished.set()

    prompts_mod._set_fetch_impl_for_tests(bad_swr_fetch)
    stale = load_prompt("p")
    assert stale.is_stale is True
    assert stale.compile() == "last good"
    assert started.wait(timeout=5)
    assert finished.wait(timeout=5)

    # Wait for the background thread to finish exiting its try/finally.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and cache._refreshing:
        time.sleep(0.01)

    with cache._lock:
        entries = list(cache._entries.values())
    assert len(entries) == 1
    assert entries[0].payload == VALID_TEXT
    assert entries[0].etag == '"v1"'


def test_invalid_http_200_json_response_uses_fallback():
    class _Resp:
        status_code = 200
        headers: Dict[str, str] = {}
        text = "[]"
        reason = "OK"

        def json(self):
            return []

    class _Session:
        def get(self, url, headers=None, timeout=None):  # noqa: ARG002
            return _Resp()

    prompts_mod._set_fetch_impl_for_tests(
        functools.partial(fetch_prompt_runtime, session=_Session())
    )
    loaded = load_prompt("p", fallback=FALLBACK)

    assert loaded.is_fallback is True
    assert loaded.compile() == "safe fallback"
    assert prompts_mod._cache._entries == {}


def test_valid_edge_payloads_still_cache_and_compile():
    payloads = [
        {"name": "p", "type": "text", "body": None},
        {
            "name": "p",
            "type": "text",
            "body": {"text": "ok"},
            "model_config": None,
            "config": None,
        },
        {
            "name": "p",
            "type": "text",
            "body": {"text": "ok"},
            "model_config": {},
            "config": {"temperature": 0.2},
        },
        {
            "name": "p",
            "type": "chat",
            "body": {"messages": [{"role": "user", "content": "hi"}]},
        },
        {"name": "p", "type": "chat", "body": {"messages": None}},
    ]
    for i, payload in enumerate(payloads):
        reset_prompt_cache()
        calls = {"n": 0}

        def fetch(name, _p=payload, _c=calls, **kwargs):
            _c["n"] += 1
            return _p, f'"e{i}"'

        prompts_mod._set_fetch_impl_for_tests(fetch)
        first = load_prompt("p")
        second = load_prompt("p")
        assert calls["n"] == 1
        assert first.is_fallback is False
        assert second.is_stale is False
