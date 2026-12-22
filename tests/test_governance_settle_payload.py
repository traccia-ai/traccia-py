"""
Spend Cap settlement payloads and prompt estimates in traccia.governance.pep, used by the
Groq integration: what the SDK sends so the server charges a call instead of releasing its
reservation, and how settles run in the background.
"""

from unittest.mock import MagicMock, patch

import pytest

from traccia import runtime_config
from traccia.governance.pep import enforce_llm_call, finish_llm_call, reserved_usd, settle_policy

CREDENTIALS = ("key", "https://app.traccia.ai/v1/traces")


class PolicyServer:
    def __init__(self, decision=None):
        self.decision = decision or {"effect": "allow", "would_have": False, "obligations": {"reserved_usd": 0.25}}
        self.checks = []
        self._settles = []
        self.session = MagicMock()
        self.session.post.side_effect = self._post

    @property
    def settles(self):
        """Settles received, after waiting for those still running in the background."""
        from traccia.governance.pep import flush_pending_settles

        flush_pending_settles()
        return self._settles

    def _post(self, url, **kwargs):
        response = MagicMock(status_code=200)
        if url.endswith("/check"):
            self.checks.append(kwargs["json"])
            response.json.return_value = self.decision
        else:
            self._settles.append(kwargs["json"])
            response.json.return_value = {}
        return response


def pep_flush():
    from traccia.governance.pep import flush_pending_settles

    flush_pending_settles()


@pytest.fixture
def server():
    server = PolicyServer()
    with patch("traccia.governance.pep._credentials", return_value=CREDENTIALS):
        with patch("traccia.governance.pep._http_session", server.session):
            with runtime_config.run_identity(agent_id="support", pep_enabled=True):
                yield server
            # Settles still in the background go to this server, not the next test's.
            pep_flush()


# -- pep ---------------------------------------------------------------------------


def test_settle_sends_model_vendor_and_token_counts(server):
    settle_policy(
        {"obligations": {"reserved_usd": 0.25}},
        model="openai/gpt-oss-120b",
        vendor="groq",
        input_tokens=11,
        output_tokens=5,
    )
    [body] = server.settles
    assert body["reserved_usd"] == 0.25
    assert body["release"] is False
    assert body["actual_usd"] is None
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["vendor"] == "groq"
    assert body["input_tokens"] == 11
    assert body["output_tokens"] == 5


def test_finish_llm_call_passes_everything_through(server):
    finish_llm_call(
        {"obligations": {"reserved_usd": 0.25}},
        actual_usd=0.01,
        model="m",
        vendor="groq",
        input_tokens=1,
        output_tokens=2,
    )
    body = server.settles[0]
    assert (body["actual_usd"], body["model"], body["vendor"], body["input_tokens"], body["output_tokens"]) == (
        0.01,
        "m",
        "groq",
        1,
        2,
    )


def test_settle_without_usage_keeps_the_old_payload(server):
    finish_llm_call({"obligations": {"reserved_usd": 0.25}}, release=True)
    body = server.settles[0]
    assert body["release"] is True
    assert body["input_tokens"] is None and body["output_tokens"] is None


RESERVED = {"obligations": {"reserved_usd": 0.25, "reservation_id": "rid-signed-token"}}


@pytest.mark.parametrize(
    "settle",
    [
        pytest.param(lambda: finish_llm_call(RESERVED, actual_usd=0.01), id="success"),
        pytest.param(lambda: finish_llm_call(RESERVED, model="m", vendor="groq", input_tokens=3, output_tokens=0), id="estimate"),
        pytest.param(lambda: finish_llm_call(RESERVED, release=True), id="release"),
        pytest.param(lambda: settle_policy(RESERVED, release=True, target=(*CREDENTIALS, "support")), id="cancelled-or-shutdown"),
    ],
)
def test_every_settle_sends_the_checks_reservation_id(server, settle):
    # The server settles exactly the counters the check charged, even if a policy or the key's
    # environment changed while the call ran. reserved_usd stays for older servers.
    settle()
    [body] = server.settles
    assert body["reservation_id"] == "rid-signed-token"
    assert body["reserved_usd"] == 0.25


def test_a_check_from_an_older_server_settles_without_a_reservation_id(server):
    finish_llm_call({"obligations": {"reserved_usd": 0.25}}, actual_usd=0.01)
    [body] = server.settles
    assert "reservation_id" not in body
    assert body["reserved_usd"] == 0.25


def test_enforce_sends_the_vendor_only_when_given(server):
    enforce_llm_call({"model": "llama-3.3-70b-versatile"}, vendor="groq")
    enforce_llm_call({"model": "gpt-4o-mini"})
    assert server.checks[0]["context"]["vendor"] == "groq"
    assert "vendor" not in server.checks[1]["context"]


def test_settle_goes_to_the_target_of_the_policy_check(server):
    # Taken when the check ran; the credentials can be gone (stop_tracing()) by the settle.
    target = pep_mod.settle_target()
    assert target == (*CREDENTIALS, "support")
    with patch("traccia.governance.pep._credentials", return_value=(None, None)):
        with runtime_config.run_identity(agent_id="other"):
            settle_policy({"obligations": {"reserved_usd": 0.25}}, actual_usd=0.01, target=target)
    [body] = server.settles
    assert body["agent_id"] == "support"
    url, kwargs = server.session.post.call_args
    assert url[0] == "https://app.traccia.ai/api/v1/policy/settle"
    assert kwargs["headers"]["Authorization"] == "Bearer key"


def test_settle_target_is_none_when_checks_are_off():
    with runtime_config.run_identity(pep_enabled=False):
        assert pep_mod.settle_target() is None


@pytest.mark.parametrize(
    "decision,expected",
    [
        ({"obligations": {"reserved_usd": 0.25}}, 0.25),
        ({"obligations": {"reserved_usd": 1}}, 1),
        ({"obligations": {}}, None),
        ({"obligations": {"reserved_usd": True}}, None),
        ({}, None),
        (None, None),
    ],
)
def test_reserved_usd(decision, expected):
    assert reserved_usd(decision) == expected


# -- prompt estimate sent with the policy check -------------------------------------


from traccia.governance import pep as pep_mod  # noqa: E402
from traccia.governance.pep import (  # noqa: E402
    IMAGE_PROMPT_TOKENS,
    estimate_prompt_tokens,
    finish_llm_call_in_background,
    flush_pending_settles,
)


def test_estimate_counts_text_parts_not_their_repr():
    text = "word " * 2000
    as_string = estimate_prompt_tokens({"messages": [{"role": "user", "content": text}]})
    as_parts = estimate_prompt_tokens({"messages": [{"role": "user", "content": [{"type": "text", "text": text}]}]})
    assert as_parts == as_string


def test_estimate_counts_an_image_at_a_fixed_allowance_not_by_its_url():
    huge_data_url = "data:image/png;base64," + "A" * 500_000
    content = [{"type": "image_url", "image_url": {"url": huge_data_url}}]
    assert estimate_prompt_tokens({"messages": [{"role": "user", "content": content}]}) == IMAGE_PROMPT_TOKENS


def test_estimate_without_tiktoken_never_counts_unspaced_text_as_a_few_tokens(monkeypatch):
    import traccia.processors.token_counter as tc

    monkeypatch.setattr(tc, "_count_with_tiktoken", lambda text, model=None: None)
    blob = '{"a":' + "1" * 3995 + "}"  # 4,001 characters, no whitespace
    assert estimate_prompt_tokens({"messages": [{"role": "user", "content": blob}]}) == 1000


def test_estimate_counts_tool_call_arguments():
    message = {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "f", "arguments": "x" * 400}}]}
    assert estimate_prompt_tokens({"messages": [message]}) >= 100


def test_estimate_is_none_for_an_empty_prompt():
    assert estimate_prompt_tokens({"messages": [{"role": "user", "content": None}]}) is None


# -- background settles ---------------------------------------------------------------


def test_background_settle_runs_as_the_calling_agent(server):
    finish_llm_call_in_background({"obligations": {"reserved_usd": 0.25}}, actual_usd=0.01)
    flush_pending_settles()
    [body] = server.settles
    assert body["agent_id"] == "support"
    assert body["actual_usd"] == 0.01


def test_background_settle_skips_calls_with_nothing_reserved(server, monkeypatch):
    submitted = []
    monkeypatch.setattr(pep_mod, "_settle_pool", lambda: submitted.append(1))
    finish_llm_call_in_background(None)
    finish_llm_call_in_background({"obligations": {}})
    assert submitted == []


def test_flush_waits_for_a_slow_settle(server, monkeypatch):
    import threading

    gate = threading.Event()
    original = pep_mod.finish_llm_call

    def slow(*args, **kwargs):
        gate.wait(5)
        original(*args, **kwargs)

    monkeypatch.setattr(pep_mod, "finish_llm_call", slow)
    finish_llm_call_in_background({"obligations": {"reserved_usd": 0.25}}, release=True)
    assert server._settles == []  # still running
    threading.Timer(0.05, gate.set).start()
    flush_pending_settles()
    assert len(server.settles) == 1


def _run_with_timeout(fn, timeout=5.0):
    """Run fn on a thread, in this context; True when it returned within timeout (False: it
    deadlocked)."""
    import contextvars
    import threading

    ctx = contextvars.copy_context()
    done = threading.Event()
    threading.Thread(target=lambda: (ctx.run(fn), done.set()), daemon=True).start()
    return done.wait(timeout)


def test_a_settle_started_while_the_settle_lock_is_held_does_not_deadlock(server):
    # A garbage-collected stream settles from its finalizer, which can run on a thread that
    # is inside the settle lock (flush_pending_settles, _settle_pool, _settle_done).
    def settle_inside_the_lock():
        with pep_mod._settle_lock:
            finish_llm_call_in_background({"obligations": {"reserved_usd": 0.25}}, actual_usd=0.01)

    assert _run_with_timeout(settle_inside_the_lock)
    assert len(server.settles) == 1


def test_a_settle_at_interpreter_exit_runs_on_the_calling_thread(server, monkeypatch):
    # After interpreter shutdown starts, the pool refuses new work; a stream finalized at exit
    # must still settle rather than drop its reservation.
    from concurrent.futures import ThreadPoolExecutor

    closed = ThreadPoolExecutor(max_workers=1)
    closed.shutdown()
    monkeypatch.setattr(pep_mod, "_settle_pool", lambda: closed)
    finish_llm_call_in_background({"obligations": {"reserved_usd": 0.25}}, actual_usd=0.01)
    [body] = server._settles  # already sent: no background work to wait for
    assert body["actual_usd"] == 0.01
    assert body["agent_id"] == "support"
