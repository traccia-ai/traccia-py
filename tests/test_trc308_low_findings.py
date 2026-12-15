"""Regression tests for the TRC-308 review's low-severity findings (traccia-py#73)."""

import asyncio
from datetime import datetime, timezone

import pytest

from traccia import DefiniteFailure, idempotency_key, observe
from traccia.governance.govern import govern
from traccia.governance.idempotency import Unkeyable, canonical_json, derive_key

from .test_governance_pep import _identity, idem_server, idem_tool  # noqa: F401 - idem_server is a fixture


def _idem_outcomes(server):
    return [s["idempotency"]["outcome"] for s in server.settles if s.get("idempotency")]


def test_datetimes_microseconds_apart_key_differently():
    a = datetime(2026, 1, 2, 3, 4, 5, 100, tzinfo=timezone.utc)
    b = datetime(2026, 1, 2, 3, 4, 5, 500, tzinfo=timezone.utc)
    assert derive_key("a1", "t", {"at": a}) != derive_key("a1", "t", {"at": b})


def test_a_whole_millisecond_datetime_keys_as_node_writes_a_date():
    # new Date(Date.UTC(2026, 0, 2, 3, 4, 5, 123)).toISOString()
    assert canonical_json(datetime(2026, 1, 2, 3, 4, 5, 123000, tzinfo=timezone.utc)) == '"2026-01-02T03:04:05.123Z"'
    assert canonical_json(datetime(2026, 1, 2, 3, 4, 5, 123400, tzinfo=timezone.utc)) == '"2026-01-02T03:04:05.123400Z"'
    assert canonical_json(datetime(2026, 1, 2, 3, 4, 5, 123400)) == '"2026-01-02T03:04:05.123400"'


@pytest.mark.parametrize("wait", [float("inf"), float("nan"), -1])
def test_in_flight_wait_must_be_finite_and_not_negative(wait):
    def charge(amount):
        return None

    with pytest.raises(ValueError):
        govern(name="charge", as_type="tool", idempotent=True, in_flight_wait_s=wait)(charge)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_definite_failure_through_a_non_idempotent_inner_tool_releases_the_outer_key(idem_server, is_async):
    if is_async:
        @observe(name="lookup", as_type="tool")
        async def lookup(order):
            raise DefiniteFailure("not found")

        @idem_tool("checkout")
        async def checkout(order):
            await lookup(order)
    else:
        @observe(name="lookup", as_type="tool")
        def lookup(order):
            raise DefiniteFailure("not found")

        @idem_tool("checkout")
        def checkout(order):
            lookup(order)

    with _identity(), pytest.raises(DefiniteFailure):
        asyncio.run(checkout("o1")) if is_async else checkout("o1")
    assert _idem_outcomes(idem_server) == ["release"]


def test_a_definite_failure_through_an_idempotent_inner_tool_still_holds_the_outer_key(idem_server):
    # The inner tool's DefiniteFailure vouches for its own call only: the outer one stays unconfirmed.
    @idem_tool("lookup")
    def lookup(order):
        raise DefiniteFailure("not found")

    @idem_tool("checkout")
    def checkout(order):
        lookup(order)

    with _identity(), pytest.raises(DefiniteFailure):
        checkout("o1")
    assert _idem_outcomes(idem_server) == ["release", "unconfirmed"]


def test_an_unkeyable_reason_names_no_dict_key_from_the_arguments(idem_server):
    email = "alice@example.com"
    seen = {}

    @idem_tool("notify")
    def notify(recipients):
        try:
            idempotency_key()
        except Unkeyable as exc:
            seen["message"] = str(exc)

    with _identity():
        notify({email: object()})
    [check] = idem_server.checks
    reason = check["context"]["idempotency"]["unkeyable"]
    assert email not in reason and email not in seen["message"]
    assert reason.startswith("recipients"), "the reason no longer names the argument"


def test_a_generator_function_is_refused_when_decorated():
    with pytest.raises(TypeError, match="cannot be generators"):
        @idem_tool("send_batch")
        def send_batch(batch):
            yield from batch


def test_a_plain_function_that_returned_a_generator_stays_unconfirmed(idem_server):
    # Its body ran before returning the generator, and may have acted: hold the key.
    @idem_tool("send_batch")
    def send_batch(batch):
        return (item for item in batch)

    with _identity(), pytest.raises(TypeError, match="cannot return generators"):
        send_batch(["a"])
    assert _idem_outcomes(idem_server) == ["unconfirmed"]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_an_error_whose_attribute_lookup_raises_still_settles_unconfirmed(idem_server, is_async):
    # Reading the settlement marker must not replace the tool's error or skip the settle.
    class Hostile(Exception):
        def __getattr__(self, name):
            if name.startswith("__"):  # Python and pytest internals (pytest < 3.11 reads __notes__ unguarded)
                raise AttributeError(name)
            raise RuntimeError(f"no {name} here")

    if is_async:
        @idem_tool("pay")
        async def pay(order):
            raise Hostile("gateway timed out")
    else:
        @idem_tool("pay")
        def pay(order):
            raise Hostile("gateway timed out")

    with _identity(), pytest.raises(Hostile):
        asyncio.run(pay("o1")) if is_async else pay("o1")
    assert _idem_outcomes(idem_server) == ["unconfirmed"]


def test_an_args_tool_keys_like_a_node_positional_call_and_apart_from_a_named_args(idem_server):
    # Node keys transfer("A", 10) as {"args": [...]} marked positional; a Python *args tool must match
    # it, while a parameter that happens to be named args keys like one Node object argument.
    @idem_tool("transfer")
    def by_position(*args):
        return "ok"

    @idem_tool("transfer")
    def by_name(args):
        return "ok"

    with _identity():
        by_position("A", 10)
        by_name(args=["A", 10])
    positional, named = [s["idempotency"]["key"] for s in idem_server.settles if s.get("idempotency")]
    assert positional == derive_key("a1", "transfer", {"args": ["A", 10]}, positional="args")
    assert named == derive_key("a1", "transfer", {"args": ["A", 10]})
    assert positional != named
