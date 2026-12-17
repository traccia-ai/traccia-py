"""Tests for prompt compile parity and load_prompt behavior."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from traccia.prompts import (
    CompileError,
    LoadedPrompt,
    PromptFetchError,
    load_prompt,
    prefetch_prompts,
    reset_prompt_cache,
    configure_prompts,
)
import traccia.prompts as prompts_mod
from traccia.prompts.compile import compile_body
from traccia.processors.redaction_processor import redact_attributes


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "compile-fixtures.json"


@pytest.fixture(autouse=True)
def _clean_cache():
    from traccia import client_config

    reset_prompt_cache()
    prompts_mod._reset_fetch_impl_for_tests()
    configure_prompts(cache_ttl_s=60)
    # Entries are cached per backend, and nothing is cached without credentials
    client_config.set_client_config("test-key", "https://test.example/v1/traces")
    yield
    client_config.clear_client_config()
    reset_prompt_cache()
    prompts_mod._reset_fetch_impl_for_tests()


def test_f49_fixtures_parity():
    data = json.loads(FIXTURES.read_text())
    for case in data["cases"]:
        if case.get("error"):
            with pytest.raises(CompileError) as exc:
                compile_body(case["type"], case["body"], case["variables"])
            assert case["error"] in str(exc.value)
            continue
        out, extras = compile_body(case["type"], case["body"], case["variables"])
        assert out == case["expected"]
        assert list(extras) == list(case.get("warn_extras") or [])


def test_loaded_prompt_compile_text_and_attrs():
    prompt = LoadedPrompt.from_payload(
        {
            "id": "pid-1",
            "name": "greet",
            "type": "text",
            "version": 3,
            "version_id": "vid-1",
            "label": "production",
            "body": {"text": "Hi {{name}}"},
        }
    )
    span = MagicMock()
    with patch("traccia.context.get_current_span", return_value=span):
        assert prompt.compile(name="Ada") == "Hi Ada"
    span.set_attribute.assert_any_call("traccia.prompt.id", "pid-1")
    span.set_attribute.assert_any_call("traccia.prompt.name", "greet")
    span.set_attribute.assert_any_call("traccia.prompt.version", "3")
    span.set_attribute.assert_any_call("traccia.prompt.label", "production")


def test_cache_hit_avoids_second_fetch():
    calls = {"n": 0}
    payload = {
        "name": "support-reply",
        "type": "chat",
        "version": 1,
        "version_id": "v1",
        "label": "production",
        "body": {"messages": [{"role": "system", "content": "hi"}]},
        "model_config": {},
    }

    def fake_fetch(name, **kwargs):
        calls["n"] += 1
        return payload, '"etag"'

    prompts_mod._set_fetch_impl_for_tests(fake_fetch)
    a = load_prompt("support-reply")
    b = load_prompt("support-reply")
    assert calls["n"] == 1
    assert a.version == b.version == 1
    assert not a.is_stale and not b.is_stale


def test_swr_serves_stale_then_refreshes():
    payloads = [
        {
            "name": "p",
            "type": "text",
            "version": 1,
            "version_id": "a",
            "label": "production",
            "body": {"text": "v1"},
        },
        {
            "name": "p",
            "type": "text",
            "version": 2,
            "version_id": "b",
            "label": "production",
            "body": {"text": "v2"},
        },
    ]
    idx = {"i": 0}

    def fake_fetch(name, **kwargs):
        i = min(idx["i"], len(payloads) - 1)
        idx["i"] += 1
        return payloads[i], None

    prompts_mod._set_fetch_impl_for_tests(fake_fetch)
    configure_prompts(cache_ttl_s=0.05)
    first = load_prompt("p")
    assert first.version == 1
    time.sleep(0.06)
    second = load_prompt("p")
    assert second.is_stale is True
    assert second.version == 1
    # After SWR kickoff, restore a normal TTL so the refreshed entry can be fresh
    configure_prompts(cache_ttl_s=60)
    deadline = time.time() + 2
    third = second
    while time.time() < deadline:
        time.sleep(0.05)
        third = load_prompt("p")
        if third.version == 2:
            break
    else:
        pytest.fail("SWR did not refresh cache")
    assert third.version == 2
    assert third.is_stale is False


def test_fallback_and_is_fallback():
    def boom(name, **kwargs):
        raise PromptFetchError("down")

    prompts_mod._set_fetch_impl_for_tests(boom)
    prompt = load_prompt(
        "missing",
        fallback={"type": "chat", "messages": [{"role": "system", "content": "offline"}]},
    )
    assert prompt.is_fallback is True
    assert prompt.messages[0]["content"] == "offline"
    attrs = prompt.span_attributes()
    assert attrs["traccia.prompt.is_fallback"] is True


def test_redaction_preserves_prompt_identity():
    attrs = {
        "gen_ai.prompt": "email me at a@b.com",
        "traccia.prompt.name": "support-reply",
        "traccia.prompt.version": "12",
        "traccia.prompt.label": "production",
        "traccia.prompt.is_fallback": True,
    }
    out = redact_attributes(attrs)
    assert "[REDACTED_EMAIL]" in out["gen_ai.prompt"]
    assert out["traccia.prompt.name"] == "support-reply"
    assert out["traccia.prompt.version"] == "12"
    assert out["traccia.prompt.label"] == "production"
    assert out["traccia.prompt.is_fallback"] is True


def test_prefetch_warms_cache():
    calls = []

    def fake_fetch(name, **kwargs):
        calls.append(name)
        return {
            "name": name,
            "type": "text",
            "version": 1,
            "version_id": name,
            "label": "production",
            "body": {"text": name},
        }, None

    prompts_mod._set_fetch_impl_for_tests(fake_fetch)
    prefetch_prompts(["a", "b"], jitter_s=0)
    assert calls == ["a", "b"]
    reset_calls = list(calls)
    load_prompt("a")
    assert calls == reset_calls  # cache hit


def test_compile_does_not_warn_for_a_used_variable_missing_from_declared():
    import warnings

    prompt = LoadedPrompt.from_payload(
        {
            "id": "pid-extras",
            "name": "greet",
            "type": "text",
            "body": {"text": "Hi {{name}} and {{extra}}"},
            "variables": [{"name": "name"}],
        }
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert prompt.compile(name="Ada", extra="X") == "Hi Ada and X"

    assert [str(w.message) for w in caught] == []


def test_cache_is_not_reused_after_backend_change():
    """Switching workspace/endpoint in init() must not serve the old backend's prompt."""
    from traccia import client_config

    def fake_fetch(name, **kwargs):
        endpoint = client_config.get_client_config().endpoint
        return {
            "name": name,
            "type": "text",
            "version": 1,
            "version_id": "v1",
            "label": "production",
            "body": {"text": f"from {endpoint}"},
        }, None

    prompts_mod._set_fetch_impl_for_tests(fake_fetch)
    try:
        client_config.set_client_config("key-a", "https://a.example/v1/traces")
        first = load_prompt("greeting")
        client_config.set_client_config("key-b", "https://b.example/v1/traces")
        second = load_prompt("greeting")
    finally:
        client_config.clear_client_config()

    assert first.compile() == "from https://a.example/v1/traces"
    assert second.compile() == "from https://b.example/v1/traces"


def test_fetch_in_flight_during_backend_switch_does_not_fill_the_new_backends_cache():
    """A fetch started on workspace A that finishes after init() switched to B stays under A."""
    import threading

    from traccia import client_config

    started = threading.Event()
    release = threading.Event()

    def fake_fetch(name, **kwargs):
        api_key = kwargs["api_key"]
        if api_key == "key-a":
            started.set()
            assert release.wait(5)
        return {
            "name": name,
            "type": "text",
            "version": 1,
            "version_id": "v1",
            "label": "production",
            "body": {"text": f"from {api_key}"},
        }, None

    prompts_mod._set_fetch_impl_for_tests(fake_fetch)
    try:
        client_config.set_client_config("key-a", "https://a.example/v1/traces")
        worker = threading.Thread(target=lambda: load_prompt("greeting"))
        worker.start()
        assert started.wait(5)
        client_config.set_client_config("key-b", "https://b.example/v1/traces")
        assert load_prompt("greeting").compile() == "from key-b"
        release.set()
        worker.join(5)
        assert load_prompt("greeting").compile() == "from key-b"
    finally:
        release.set()
        client_config.clear_client_config()


def test_declared_variables_do_not_hide_template_vars():
    """Declaring variables must not skip the missing-value check for vars in the template."""
    from traccia.prompts.compile import compile_string

    with pytest.raises(CompileError, match=r'Missing required variables: foo'):
        compile_string('{{foo}}', {'bar': 'B'}, required=['bar'])


def test_no_key_skips_cache_and_fetch_even_if_a_key_appears_mid_call(monkeypatch):
    """With no key, load_prompt must not fetch: a key set before the fetcher's own lookup would
    otherwise bring a workspace prompt in under the identity with no key."""
    from traccia import client_config

    monkeypatch.delenv("TRACCIA_API_KEY", raising=False)
    monkeypatch.delenv("TRACCIA_PROMPT_API_BASE", raising=False)
    monkeypatch.setattr("traccia.config.load_config", lambda *a, **k: type(
        "C", (), {"tracing": type("T", (), {"api_key": None, "endpoint": None})()}
    )())
    client_config.clear_client_config()

    real_resolve = prompts_mod.resolve_credentials
    key_appears = [True]

    def resolve_then_set_key(*args, **kwargs):
        try:
            return real_resolve(*args, **kwargs)
        finally:
            if key_appears[0]:
                # The key shows up between load_prompt's lookup and the fetcher's
                key_appears[0] = False
                client_config.set_client_config("key-a", "https://a.example/v1/traces")

    monkeypatch.setattr(prompts_mod, "resolve_credentials", resolve_then_set_key)
    calls = []

    def fake_fetch(name, **kwargs):
        calls.append(kwargs.get("api_key"))
        return {
            "name": name, "type": "text", "version": 1, "version_id": "v1",
            "label": "production", "body": {"text": "workspace prompt"},
        }, None

    prompts_mod._set_fetch_impl_for_tests(fake_fetch)
    fallback = {"type": "chat", "messages": [{"role": "system", "content": "offline"}]}

    prompt = load_prompt("greeting", fallback=fallback)
    assert prompt.is_fallback is True
    assert calls == []

    # The key is in place now: fetched with it and cached under it
    assert load_prompt("greeting").compile() == "workspace prompt"
    assert calls == ["key-a"]

    # Without a key again, nothing cached under key-a is served and nothing is fetched
    client_config.clear_client_config()
    assert load_prompt("greeting", fallback=fallback).is_fallback is True
    with pytest.raises(PromptFetchError, match="API key not found"):
        load_prompt("greeting")
    assert calls == ["key-a"]
