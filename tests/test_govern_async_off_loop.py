"""Async @govern status checks: off-loop, cache/coalescing, and re-init safety."""

from __future__ import annotations

import asyncio
import importlib
import threading
from unittest.mock import MagicMock, patch

import pytest

from traccia import client_config, runtime_config
from traccia.governance import pep as pep_module
from traccia.governance import policy as policy_module
from traccia.governance.config import gov_config
from traccia.governance.policy import (
    AgentBlockedError,
    AgentStatusCache,
    GovernanceConfigError,
    _InFlightCoalescer,
)

govern_module = importlib.import_module("traccia.governance.govern")


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    policy_module._status_cache = AgentStatusCache()
    policy_module._inflight = _InFlightCoalescer()
    gov_config.status_check_endpoint = None
    gov_config.post_block_endpoint = None
    gov_config.status_cache_ttl_seconds = 60
    client_config.clear_client_config()
    runtime_config.set_agent_id(None)
    monkeypatch.delenv("TRACCIA_API_KEY", raising=False)
    monkeypatch.delenv("TRACCIA_ENDPOINT", raising=False)
    monkeypatch.delenv("TRACCIA_AGENT_ID", raising=False)
    yield
    policy_module._status_cache = AgentStatusCache()
    policy_module._inflight = _InFlightCoalescer()
    client_config.clear_client_config()
    runtime_config.set_agent_id(None)


def _ok_response(status: str = "allowed", status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = {"status": status}
    return resp


def test_govern_async_status_check_runs_in_the_policy_executor():
    calls = []
    sentinel = object()

    def check(agent_id, *, policy_fail_mode):
        calls.append((agent_id, policy_fail_mode, threading.get_ident()))

    async def main():
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()

        @govern_module.govern(agent_id="agent-a", policy_fail_mode="open", name="run")
        async def run():
            return sentinel

        with patch.object(govern_module, "check_agent_status", check):
            with patch.object(loop, "run_in_executor", wraps=loop.run_in_executor) as run_in_executor:
                assert await run() is sentinel

        assert len(calls) == 1
        agent_id, mode, check_thread = calls[0]
        assert (agent_id, mode) == ("agent-a", "open")
        assert check_thread != loop_thread
        assert all(call.args[0] is not None for call in run_in_executor.call_args_list)

    asyncio.run(main())


def test_govern_async_cached_status_skips_worker_queue():
    client_config.set_client_config("key-a", "https://api.traccia.ai/v1/traces")
    status_url = "https://api.traccia.ai/api/v1/agents/agent-a/status"
    policy_module._status_cache.set(policy_module._status_key("key-a", status_url), "allowed", None)

    @govern_module.govern(agent_id="agent-a", name="run")
    async def run():
        return "ok"

    async def main():
        with patch.object(pep_module, "submit_off_loop", side_effect=AssertionError("should not queue worker")), \
                patch.object(govern_module, "run_off_loop", side_effect=AssertionError("should not queue worker")):
            assert await run() == "ok"

    asyncio.run(main())


def test_govern_async_concurrent_misses_share_one_request_and_one_worker():
    client_config.set_client_config("key-a", "https://api.traccia.ai/v1/traces")
    started = threading.Event()
    release = threading.Event()
    http_calls = []

    def fake_get(url, headers=None, timeout=None):
        http_calls.append((url, threading.get_ident()))
        started.set()
        assert release.wait(timeout=5)
        return _ok_response("allowed")

    @govern_module.govern(agent_id="agent-a", name="run")
    async def run(idx: int):
        return idx

    async def main():
        loop_thread = threading.get_ident()
        with patch.object(policy_module._http_session, "get", side_effect=fake_get), \
                patch.object(pep_module, "submit_off_loop", wraps=pep_module.submit_off_loop) as submit_spy:
            tasks = [asyncio.create_task(run(i)) for i in range(5)]
            while not started.is_set():
                await asyncio.sleep(0.01)
            # Yield so all 5 tasks enter check_agent_status_async while the first fetch is in flight.
            await asyncio.sleep(0.02)
            assert submit_spy.call_count == 1
            release.set()
            results = await asyncio.gather(*tasks)

        assert results == [0, 1, 2, 3, 4]
        assert len(http_calls) == 1
        assert http_calls[0][1] != loop_thread

    asyncio.run(main())


def test_govern_async_cancelling_leader_does_not_cancel_followers():
    client_config.set_client_config("key-a", "https://api.traccia.ai/v1/traces")
    started = threading.Event()
    release = threading.Event()

    def fake_get(url, headers=None, timeout=None):
        started.set()
        assert release.wait(timeout=5)
        return _ok_response("allowed")

    @govern_module.govern(agent_id="agent-a", name="run")
    async def run(name: str):
        return name

    async def main():
        with patch.object(policy_module._http_session, "get", side_effect=fake_get):
            leader = asyncio.create_task(run("leader"))
            follower = asyncio.create_task(run("follower"))
            while not started.is_set():
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.02)
            leader.cancel()
            with pytest.raises(asyncio.CancelledError):
                await leader
            release.set()
            assert await follower == "follower"

    asyncio.run(main())


@pytest.mark.parametrize("direct", [False, True])
def test_govern_async_rechecks_and_blocks_when_agent_changes_during_pending_check(direct):
    client_config.set_client_config("key-a", "https://api.traccia.ai/v1/traces")
    runtime_config.set_agent_id("agent-a")
    started = threading.Event()
    release = threading.Event()
    ran = []

    def fake_get(url, headers=None, timeout=None):
        if url.endswith("/agent-a/status"):
            started.set()
            assert release.wait(timeout=5)
            return _ok_response("allowed")
        if url.endswith("/agent-b/status"):
            return _ok_response("hard_block")
        raise AssertionError(f"unexpected url: {url}")

    async def run():
        ran.append(runtime_config.get_agent_id())
        return "ok"

    if direct:
        run = govern_module.govern(run, policy_fail_mode="open", name="run")
    else:
        run = govern_module.govern(name="run")(run)

    async def main():
        with patch.object(policy_module._http_session, "get", side_effect=fake_get):
            task = asyncio.create_task(run())
            while not started.is_set():
                await asyncio.sleep(0.01)
            runtime_config.set_agent_id("agent-b")
            release.set()
            with pytest.raises(AgentBlockedError):
                await task

        assert ran == []

    asyncio.run(main())


def test_govern_async_rechecks_when_credentials_change_during_pending_check():
    client_config.set_client_config("key-a", "https://a.traccia.ai/v1/traces")
    runtime_config.set_agent_id("agent-a")
    started = threading.Event()
    release = threading.Event()
    seen_in_body = []

    def fake_get(url, headers=None, timeout=None):
        auth = (headers or {}).get("Authorization")
        if auth == "Bearer key-a":
            started.set()
            assert release.wait(timeout=5)
            return _ok_response("allowed")
        if auth == "Bearer key-b":
            return _ok_response("allowed")
        raise AssertionError(f"unexpected auth: {auth}")

    @govern_module.govern(name="run")
    async def run():
        seen_in_body.append((runtime_config.get_agent_id(), client_config.resolve_credentials()))
        return "ok"

    async def main():
        with patch.object(policy_module._http_session, "get", side_effect=fake_get) as get_mock:
            task = asyncio.create_task(run())
            while not started.is_set():
                await asyncio.sleep(0.01)
            client_config.set_client_config("key-b", "https://b.traccia.ai/v1/traces")
            runtime_config.set_agent_id("agent-b")
            release.set()
            assert await task == "ok"

        assert get_mock.call_count == 2
        assert seen_in_body == [("agent-b", ("key-b", "https://b.traccia.ai/v1/traces"))]

    asyncio.run(main())


def test_govern_async_stops_when_credentials_cleared_during_pending_check():
    client_config.set_client_config("key-a", "https://api.traccia.ai/v1/traces")
    started = threading.Event()
    release = threading.Event()
    ran = []

    def fake_get(url, headers=None, timeout=None):
        started.set()
        assert release.wait(timeout=5)
        return _ok_response("allowed")

    @govern_module.govern(agent_id="agent-a", name="run")
    async def run():
        ran.append(1)
        return "ok"

    async def main():
        with patch.object(policy_module._http_session, "get", side_effect=fake_get):
            task = asyncio.create_task(run())
            while not started.is_set():
                await asyncio.sleep(0.01)
            client_config.clear_client_config()
            release.set()
            with pytest.raises(GovernanceConfigError):
                await task

        assert ran == []

    asyncio.run(main())


def test_govern_async_stops_after_bounded_reinit_rechecks():
    client_config.set_client_config("key-0", "https://api.traccia.ai/v1/traces")
    counter = {"n": 0}
    ran = []

    def fake_get(url, headers=None, timeout=None):
        counter["n"] += 1
        client_config.set_client_config(f"key-{counter['n']}", "https://api.traccia.ai/v1/traces")
        return _ok_response("allowed")

    @govern_module.govern(agent_id="agent-a", name="run")
    async def run():
        ran.append(1)
        return "ok"

    async def main():
        with patch.object(policy_module._http_session, "get", side_effect=fake_get):
            with pytest.raises(AgentBlockedError) as exc:
                await run()
        assert exc.value.reasons == ["config_changed"]
        assert counter["n"] == govern_module._MAX_REINIT_RECHECKS + 1
        assert ran == []

    asyncio.run(main())
