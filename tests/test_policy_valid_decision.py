"""valid_decision() rejects malformed fields on non-blocking replies and keeps clear blocks."""

from __future__ import annotations

from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

from traccia import runtime_config
from traccia.governance import fail_mode, pep
from traccia.governance.policy import AgentBlockedError, ApprovalPending

KEY = "tr_test_key"
ENDPOINT = "https://api.traccia.ai/v1/traces"
IDENT = fail_mode.identity(KEY, "https://api.traccia.ai")

MALFORMED_FIELDS = [
    pytest.param({"remaining_budget_usd": "bad"}, id="budget_str"),
    pytest.param({"remaining_budget_usd": True}, id="budget_bool"),
    pytest.param({"remaining_budget_usd": float("nan")}, id="budget_nan"),
    pytest.param({"remaining_budget_usd": float("inf")}, id="budget_inf"),
    pytest.param({"remaining_budget_usd": []}, id="budget_list"),
    pytest.param({"obligations": "bad"}, id="obligations_str"),
    pytest.param({"obligations": []}, id="obligations_list"),
    pytest.param({"obligations": 123}, id="obligations_int"),
    pytest.param({"reasons": "over cap"}, id="reasons_str"),
    pytest.param({"reasons": 123}, id="reasons_int"),
    pytest.param({"reasons": {"msg": "nope"}}, id="reasons_dict"),
]

NON_BLOCKING_SHAPES = [
    pytest.param({"effect": "allow", "would_have": False}, id="allow"),
    pytest.param({"effect": "reshape", "would_have": False}, id="reshape"),
    pytest.param({"effect": "deny", "would_have": True}, id="deny_would_have"),
    pytest.param({"effect": "queue", "would_have": True}, id="queue_would_have"),
]


def _check(body: Dict[str, Any], *, mode: str):
    session = MagicMock()
    session.post.return_value = MagicMock(status_code=200, json=lambda: body, text="")
    with (
        patch("traccia.governance.pep._http_session", session),
        patch("traccia.governance.pep._credentials", return_value=(KEY, ENDPOINT)),
        runtime_config.run_identity(
            agent_id="support", pep_enabled=True, pep_fail_mode=mode
        ),
    ):
        return pep.check_policy(action={"type": "llm_call", "name": "llm_call"})


@pytest.fixture(autouse=True)
def _clean_state():
    fail_mode.clear_for_tests()
    pep._remaining_budget.clear()
    yield
    fail_mode.clear_for_tests()
    pep._remaining_budget.clear()


@pytest.mark.parametrize("shape", NON_BLOCKING_SHAPES)
@pytest.mark.parametrize("bad_field", MALFORMED_FIELDS)
def test_malformed_non_blocking_decision_fails_open_without_learning_setting(
    shape, bad_field
):
    decision = {**shape, **bad_field, "fail_mode": "closed", "fail_mode_version": 9}
    assert pep.valid_decision(decision) is False

    result = _check(decision, mode="open")

    assert result == {
        "effect": "allow",
        "would_have": False,
        "reasons": ["check_error"],
    }
    assert fail_mode.customer_mode(IDENT) is None
    assert pep.cached_remaining_budget("support") is None


@pytest.mark.parametrize("bad_field", MALFORMED_FIELDS)
def test_malformed_non_blocking_decision_blocks_when_closed(bad_field):
    with pytest.raises(AgentBlockedError, match="invalid decision"):
        _check({"effect": "allow", "would_have": False, **bad_field}, mode="closed")


@pytest.mark.parametrize("bad_field", MALFORMED_FIELDS)
def test_deny_with_malformed_field_still_blocks_under_open_mode(bad_field):
    decision = {"effect": "deny", "would_have": False, **bad_field}
    assert pep.valid_decision(decision) is True

    with pytest.raises(AgentBlockedError) as exc_info:
        _check(decision, mode="open")

    exc = exc_info.value
    assert "invalid decision" not in str(exc)
    if "reasons" in bad_field:
        assert exc.reasons == []
        assert str(exc) == "policy denied this call"
    if "remaining_budget_usd" in bad_field:
        assert exc.remaining_budget_usd is None
        assert "remaining budget" not in str(exc)
    assert pep.cached_remaining_budget("support") is None


@pytest.mark.parametrize("bad_field", MALFORMED_FIELDS)
def test_queue_with_malformed_field_still_holds_under_open_mode(bad_field):
    decision = {
        "effect": "queue",
        "would_have": False,
        "approval_id": "apr-1",
        **bad_field,
    }
    assert pep.valid_decision(decision) is True

    with pytest.raises(ApprovalPending) as exc_info:
        _check(decision, mode="open")

    assert exc_info.value.approval_id == "apr-1"
    assert pep.cached_remaining_budget("support") is None


def test_stamp_span_ignores_malformed_reasons_on_deny():
    span = MagicMock()
    span._ended = False
    with patch("traccia.context.get_current_span", return_value=span):
        pep._stamp_span({"effect": "deny", "would_have": False, "reasons": "over cap"})
    stamped_keys = [call.args[0] for call in span.set_attribute.call_args_list]
    assert "traccia.policy.reason" not in stamped_keys
    assert "traccia.policy.effect" in stamped_keys


@pytest.mark.parametrize(
    "body",
    [
        {"effect": "allow", "would_have": False},
        {
            "effect": "allow",
            "would_have": False,
            "remaining_budget_usd": None,
            "obligations": None,
            "reasons": None,
        },
        {
            "effect": "allow",
            "would_have": False,
            "remaining_budget_usd": 0,
            "obligations": {},
            "reasons": [],
        },
        {
            "effect": "allow",
            "would_have": False,
            "remaining_budget_usd": -0.5,
            "obligations": {"reserved_usd": 0.1},
            "reasons": ["note"],
        },
    ],
)
def test_valid_decision_accepts_expected_field_shapes(body):
    assert pep.valid_decision(body) is True
