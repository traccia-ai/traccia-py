"""Background prompt refreshes must not undo newer cache writes or resets."""

import threading

import pytest
from traccia import client_config
from traccia import prompts as prompts_mod


def _payload(text):
    return {"name": "p", "type": "text", "body": {"text": text}}


@pytest.mark.parametrize("action", ["force_refresh", "reset"])
def test_background_refresh_does_not_overwrite_newer_state(monkeypatch, action):
    cache = prompts_mod.PromptCache(ttl_seconds=60)
    monkeypatch.setattr(prompts_mod, "_cache", cache)

    started = threading.Event()
    release = threading.Event()
    threads = []
    current = {"text": "initial"}

    def fetch(name, **kwargs):
        text = current["text"]
        if threading.current_thread().name == "traccia-prompt-swr":
            threads.append(threading.current_thread())
            started.set()
            assert release.wait(timeout=5)
        return _payload(text), text

    monkeypatch.setattr(prompts_mod, "_fetch_impl", fetch)
    previous = client_config.get_client_config()
    client_config.set_client_config("test-key", "https://api.example/v1/traces")
    try:
        assert prompts_mod.load_prompt("p").compile() == "initial"
        with cache._lock:
            for entry in cache._entries.values():
                entry.fetched_at -= 120

        current["text"] = "background"
        assert prompts_mod.load_prompt("p").is_stale
        assert started.wait(timeout=5)

        current["text"] = "latest"
        if action == "force_refresh":
            refreshed = prompts_mod.load_prompt("p", force_refresh=True)
            assert refreshed.compile() == "latest"
        else:
            prompts_mod.reset_prompt_cache()

        release.set()
        for thread in threads:
            thread.join(timeout=5)
            assert not thread.is_alive()

        if action == "reset":
            assert cache._entries == {}
        assert prompts_mod.load_prompt("p").compile() == "latest"
    finally:
        release.set()
        for thread in threads:
            thread.join(timeout=5)
        if previous is None:
            client_config.clear_client_config()
        else:
            client_config.set_client_config(previous.api_key, previous.endpoint)
