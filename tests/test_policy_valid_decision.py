"""valid_decision() must reject malformed decision fields so fail mode applies cleanly."""

from __future__ import annotations

from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

from traccia import runtime_config
from traccia.governance import fail_mode, pep
from traccia.governance.policy import AgentBlockedError

KEY = "tr_test_key"
ENDPOINT = "https://api.traccia.ai/v1/traces"
IDENT = fail_mode.identity(KEY, "https://api.traccia.ai")

MALFORMED_DECISIONS = [
    pytest.param(
        {"effect": "allow", "would_have": False, "remaining_budget_usd": "bad"},
        id="budget_str",
    ),
    pytest.param(
        {"effect": "allow", "would_have": False, "remaining_budget_usd": True},
        id="budget_bool",
    ),
    pytest.param(
        {"effect": "allow", "would_have": False, "remaining_budget_usd": float("nan")},
        id="budget_nan",
    ),
    pytest.param(
        {"effect": "allow", "would_have": False, "remaining_budget_usd": float("inf")},
        id="budget_inf",
    ),
    pytest.param(
        {"effect": "allow", "would_have": False, "remaining_budget_usd": []},
        id="budget_list",
    ),
    pytest.param(
        {"effect": "allow", "would_have": False, "obligations": "bad"},
        id="obligations_str",
    ),
    pytest.param(
        {"effect": "allow", "would_have": False, "obligations": []},
        id="obligations_list",
    ),
    pytest.param(
        {"effect": "allow", "would_have": False, "obligations": 123},
        id="obligations_int",
    ),
    pytest.param(
        {"effect": "deny", "would_have": False, "reasons": "policy denied"},
        id="reasons_str",
    ),
    pytest.param(
        {"effect": "deny", "would_have": False, "reasons": 123},
        id="reasons_int",
    ),
    pytest.param(
        {"effect": "deny", "would_have": False, "reasons": {"msg": "nope"}},
        id="reasons_dict",
    ),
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


@pytest.mark.parametrize("body", MALFORMED_DECISIONS)
def test_malformed_decision_fields_fail_open_without_learning_setting(body):
    decision = {**body, "fail_mode": "closed", "fail_mode_version": 9}
    assert pep.valid_decision(decision) is False

    result = _check(decision, mode="open")

    assert result == {
        "effect": "allow",
        "would_have": False,
        "reasons": ["check_error"],
    }
    assert fail_mode.customer_mode(IDENT) is None
    assert pep.cached_remaining_budget("support") is None


@pytest.mark.parametrize("body", MALFORMED_DECISIONS)
def test_malformed_decision_fields_block_when_closed(body):
    with pytest.raises(AgentBlockedError, match="invalid decision"):
        _check(body, mode="closed")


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
