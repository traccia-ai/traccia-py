"""Tests for runtime governance policy checks."""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from traccia.governance.config import gov_config
from traccia.governance import policy as policy_module
from traccia.governance.policy import (
    AgentBlockedError,
    AgentStatusCache,
    _InFlightCoalescer,
    _block_url,
    _derive_base_url,
    _status_url,
    check_agent_status,
)


@pytest.fixture(autouse=True)
def reset_policy_state():
    policy_module._status_cache = AgentStatusCache()
    policy_module._inflight = _InFlightCoalescer()
    gov_config.status_check_endpoint = None
    gov_config.post_block_endpoint = None
    gov_config.status_cache_ttl_seconds = 60
    yield


def test_derive_base_url():
    assert _derive_base_url("https://api.traccia.ai/v1/traces") == "https://api.traccia.ai"


def test_default_status_url():
    gov_config.status_check_endpoint = None
    assert (
        _status_url("https://api.traccia.ai", "agent-1")
        == "https://api.traccia.ai/api/v1/agents/agent-1/status"
    )


def test_status_url_override():
    gov_config.status_check_endpoint = "https://custom.example/agents/{agent_id}/status"
    assert _status_url("https://api.traccia.ai", "agent-1") == "https://custom.example/agents/agent-1/status"
    gov_config.status_check_endpoint = None


def test_status_url_encodes_reserved_characters():
    assert (
        _status_url("https://api.traccia.ai", "team/refund?bot")
        == "https://api.traccia.ai/api/v1/agents/team%2Frefund%3Fbot/status"
    )


def test_block_url_encodes_reserved_characters():
    assert (
        _block_url("https://api.traccia.ai", "team/refund?bot")
        == "https://api.traccia.ai/api/v1/agents/team%2Frefund%3Fbot/blocks"
    )


def test_cache_hit():
    cache = AgentStatusCache(ttl_seconds=60)
    cache.set("a1", "allowed")
    assert cache.get("a1") == ("allowed", None, {})


def test_cache_expiry():
    cache = AgentStatusCache(ttl_seconds=0)
    cache.set("a1", "allowed")
    time.sleep(0.01)
    assert cache.get("a1") is None


def test_cache_expiry_drops_sent_at():
    cache = AgentStatusCache(ttl_seconds=0)
    cache.set("a1", "allowed")
    assert cache.get("a1") is None
    assert cache._sent_at == {}


@patch("traccia.governance.policy._http_session")
@patch("traccia.governance.policy.client_config.resolve_credentials")
def test_check_agent_status_allowed(mock_credentials, mock_session):
    gov_config.status_check_endpoint = None
    mock_credentials.return_value = ("key", "https://api.traccia.ai/v1/traces")
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"status": "allowed"}
    mock_session.get.return_value = mock_response

    check_agent_status("agent-1")
    mock_session.get.assert_called_once()
    args, kwargs = mock_session.get.call_args
    assert args[0] == "https://api.traccia.ai/api/v1/agents/agent-1/status"
    mock_session.post.assert_not_called()


@patch("traccia.governance.policy._http_session")
@patch("traccia.governance.policy.client_config.resolve_credentials")
def test_check_agent_status_hard_block(mock_credentials, mock_session):
    gov_config.status_check_endpoint = None
    mock_credentials.return_value = ("key", "https://api.traccia.ai/v1/traces")
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"status": "hard_block", "policy_id": "pol-1"}
    mock_session.get.return_value = mock_response

    with pytest.raises(AgentBlockedError):
        check_agent_status("agent-1", policy_fail_mode="open")    # a block beats the override


@patch("traccia.governance.policy._http_session")
@patch("traccia.governance.policy.client_config.resolve_credentials")
def test_check_agent_status_open_override_on_http_error(mock_credentials, mock_session):
    gov_config.status_check_endpoint = None
    mock_credentials.return_value = ("key", "https://api.traccia.ai/v1/traces")
    mock_session.get.side_effect = TimeoutError("timeout")

    check_agent_status("agent-1", policy_fail_mode="open")


@patch("traccia.governance.policy._http_session")
@patch("traccia.governance.policy.client_config.resolve_credentials")
def test_check_agent_status_blocks_on_http_error_by_default(mock_credentials, mock_session):
    gov_config.status_check_endpoint = None
    mock_credentials.return_value = ("key", "https://api.traccia.ai/v1/traces")
    mock_session.get.side_effect = TimeoutError("timeout")

    with pytest.raises(AgentBlockedError):
        check_agent_status("agent-1")


@patch("traccia.governance.policy.client_config.resolve_credentials",
       return_value=("key", "https://api.traccia.ai/v1/traces"))
@patch("traccia.governance.policy._fetch_status")
def test_inflight_coalescing(mock_fetch, _credentials):
    call_count = {"n": 0}

    def slow_fetch(api_key, base_url, status_url, agent_id):
        call_count["n"] += 1
        time.sleep(0.2)  # hold the shared fetch open while the second caller arrives
        policy_module._status_cache.set(policy_module._status_key(api_key, status_url), "allowed", None)
        return "ok", {"status": "allowed"}

    mock_fetch.side_effect = slow_fetch

    errors = []

    def worker():
        try:
            check_agent_status("agent-coalesce")
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert not errors
    assert call_count["n"] == 1


_NO_KEY = (None, "https://api.traccia.ai/v1/traces")
_NO_ENDPOINT = ("key", None)


@pytest.mark.parametrize(
    "credentials, message",
    [(_NO_KEY, "API key not found"), (_NO_ENDPOINT, "endpoint not found")],
)
@patch("traccia.governance.policy._http_session")
@patch("traccia.governance.policy.client_config.resolve_credentials")
def test_check_agent_status_without_credentials_is_a_configuration_error(
    mock_credentials, mock_session, credentials, message
):
    from traccia.governance.policy import GovernanceConfigError

    mock_credentials.return_value = credentials

    with pytest.raises(GovernanceConfigError) as exc:
        check_agent_status("agent-1", policy_fail_mode="open")    # no override allows it
    assert message in str(exc.value)
    mock_session.get.assert_not_called()
