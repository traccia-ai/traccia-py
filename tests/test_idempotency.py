"""Canonical idempotency keys and the unconfirmed-error classifier.

The shared vector file pins the keys both SDKs derive; the tests here cover what it cannot hold:
Python-only values, reasons, the key accessor and is_unconfirmed().
"""

import asyncio
import dataclasses
import enum
import functools
import hashlib
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, List, Optional
from uuid import UUID

import pytest

import traccia
from traccia.governance.idempotency import (
    Unkeyable,
    bound_key,
    canonical_json,
    coerce_key_types,
    derive_key,
    idempotency_key,
    is_unconfirmed,
)

VECTOR_FILE = Path(__file__).parent / "fixtures" / "idempotency_vectors.json"
VECTORS = json.loads(VECTOR_FILE.read_text(encoding="utf-8"))
CASES = VECTORS["cases"]


def _native(value: Any) -> Any:
    """Turn the vector file's `$tag` objects into native Python values."""
    if isinstance(value, list):
        return [_native(v) for v in value]
    if not isinstance(value, dict):
        return value
    if len(value) == 1:
        (tag, raw), = value.items()
        if tag in ("$datetime", "$naive_datetime"):
            return datetime.fromisoformat(raw)
        if tag == "$decimal":
            return Decimal(raw)
        if tag == "$uuid":
            return UUID(raw)
        if tag == "$set":
            return set(raw)
        if tag == "$bigint":
            return int(raw)
        if tag == "$float":
            return float(raw)
    return {k: _native(v) for k, v in value.items()}


def _numpy():
    return pytest.importorskip("numpy")


# --- shared vectors ------------------------------------------------------------------------------


def test_vector_file():
    """The file is shared with the Node SDK; both pin the same LF-normalised hash."""
    digest = hashlib.sha256(VECTOR_FILE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert digest == "7aba88e8ff7ed466ea0495c52bf10c2667fa1d7bfb4e7edc0859ee18dd4d2b1f"
    assert VECTORS["version"] == 1
    names = [c["name"] for c in CASES]
    assert len(names) == len(set(names))
    for case in CASES:
        assert ("canonical" in case) != bool(case.get("unkeyable"))
        if "canonical" in case:
            assert json.loads(case["canonical"])["v"] == 1


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_shared_vectors(case):
    args = _native(case["args"])
    if "key_types" in case:
        args = coerce_key_types(args, case["key_types"])
    extra = {"extra": _native(case["extra"])} if "extra" in case else {}
    if case.get("positional"):
        extra["positional"] = "args"  # a *args parameter named args
    if case.get("unkeyable"):
        with pytest.raises(Unkeyable):
            derive_key(case["agent"], case["tool"], args, case.get("key_fields"), **extra)
        return
    expected = "idk1_" + hashlib.sha256(case["canonical"].encode("utf-8")).hexdigest()
    assert derive_key(case["agent"], case["tool"], args, case.get("key_fields"), **extra) == expected


# --- canonical form of Python-only values --------------------------------------------------------


class _Color(enum.Enum):
    RED = "r"


@pytest.mark.parametrize("value, canonical", [
    # A Python int is arbitrary precision, so it keys by its exact digits (as a Node bigint).
    pytest.param(10 ** 30, "1000000000000000000000000000000", id="int beyond 2**64"),
    # A float beyond 2**53 keys by the exact digits of the double, as a JS number does.
    pytest.param(2.0 ** 60, "1152921504606846976", id="integral float beyond 2**53"),
    # A Node tool gets money as a JS number: a Decimal keys as the same number.
    pytest.param(Decimal("-1.50"), "-1.5", id="Decimal drops trailing zeros"),
    # Python writes 1e-05 where JS writes 0.00001: both key as plain digits.
    pytest.param(-2.5e-10, "-0.00000000025", id="tiny float in plain digits"),
    # A naive datetime has no zone marker, so it never equals an aware one (those end in Z).
    pytest.param(datetime(2026, 1, 2, 3, 4, 5, 678000), '"2026-01-02T03:04:05.678"', id="naive datetime"),
    pytest.param(datetime(2026, 1, 2, 3, 4, 5, 678000, tzinfo=timezone.utc), '"2026-01-02T03:04:05.678Z"',
                 id="aware datetime"),
    pytest.param(_Color.RED, '"r"', id="enum by value"),
])
def test_canonical_json(value, canonical):
    assert canonical_json(value) == canonical


@dataclasses.dataclass
class _Mail:
    to: str
    tags: List[str]
    cc: Optional[str] = None


@dataclasses.dataclass
class _Charge:
    """An InitVar sets an attribute that is not a field: Charge(5, "usd") and Charge(5, "jpy")
    would share a key."""

    amount: int
    currency: dataclasses.InitVar[str]

    def __post_init__(self, currency):
        self.cents_per_unit = 1 if currency == "jpy" else 100


@dataclasses.dataclass(frozen=True)
class _Line:
    sku: str
    qty: int

    @functools.cached_property
    def total(self):
        return self.qty * 5


def _read(value, attribute):
    getattr(value, attribute)  # caches the property in the instance __dict__
    return value


def _pydantic_mail():
    pydantic = pytest.importorskip("pydantic")

    class Mail(pydantic.BaseModel):
        to: str
        tags: List[str]
        cc: Optional[str] = None

    return Mail(to="a@x", tags=["x", "y"])


def _pydantic_hidden(kind):
    pydantic = pytest.importorskip("pydantic")

    class Payment(pydantic.BaseModel):
        amount: int
        card: str = pydantic.Field(exclude=True)

    class Transfer(pydantic.BaseModel):
        amount: int
        _dest: str = pydantic.PrivateAttr()

    if kind == "exclude":
        return Payment(amount=1, card="c")
    transfer = Transfer(amount=1)
    transfer._dest = "acct"
    return transfer


@pytest.mark.parametrize("make_args, reason", [
    # Paths are relative to the arguments, never the internal material ("args.").
    pytest.param(lambda: {"client": object()}, "client is object", id="object"),
    pytest.param(lambda: {"s": "a" + chr(0xD800)}, "s has a lone surrogate", id="lone surrogate"),
    # the reason never repeats the surrogate itself
    pytest.param(lambda: {"m": {chr(0xE9): 1, "e" + chr(0x301): 2}},
                 "m has two keys that are equal after NFC normalization", id="NFC key collision"),
    pytest.param(lambda: {"x": float("inf")}, "x is inf", id="infinite float"),
    pytest.param(lambda: {"at": datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=5)))},
                 "at is a datetime outside the UTC range", id="datetime outside the UTC range"),
    # Decimal("1E+200000000") would be written out as a 200 MB string.
    pytest.param(lambda: {"a": Decimal("1E+401")}, "a is a Decimal beyond 1e400", id="Decimal beyond 1e400"),
    pytest.param(lambda: {"amount": 10 ** 5000}, "amount is an int too long to write out", id="int too long"),
    pytest.param(lambda: {"c": _Charge(5, "usd")}, "c is _Charge with attribute 'cents_per_unit' that is not a field",
                 id="dataclass attribute that is not a field"),
    pytest.param(lambda: {"p": _pydantic_hidden("exclude")}, "p is Payment with attribute 'card' that model_dump() leaves out",
                 id="pydantic excluded field"),
])
def test_unkeyable(make_args, reason):
    with pytest.raises(Unkeyable) as info:
        derive_key("a1", "t", make_args())
    assert str(info.value) == reason


@pytest.mark.parametrize("make_pair, same", [
    pytest.param(lambda: ({"amt": Decimal("10.50")}, {"amt": 10.5}), True, id="Decimal and float"),
    pytest.param(lambda: ({"amt": Decimal("10.5")}, {"amt": "10.5"}), False, id="a number and a string differ"),
    pytest.param(lambda: ({"mail": _Mail("a@x", ["x", "y"])}, {"mail": {"to": "a@x", "tags": ["x", "y"], "cc": None}}),
                 True, id="dataclass by its fields"),
    pytest.param(lambda: ({"mail": _pydantic_mail()}, {"mail": {"to": "a@x", "tags": ["x", "y"], "cc": None}}),
                 True, id="pydantic model by its fields"),
    # Reading a cached property stores it in __dict__: keying must not depend on read order.
    pytest.param(lambda: ({"l": _read(_Line("s", 2), "total")}, {"l": _Line("s", 2)}), True,
                 id="functools.cached_property read or not"),
    pytest.param(lambda: ({"n": _numpy().int64(7)}, {"n": 7}), True, id="numpy int"),
])
def test_same_key(make_pair, same):
    left, right = make_pair()
    assert (derive_key("a1", "t", left) == derive_key("a1", "t", right)) is same


# --- the key accessor ----------------------------------------------------------------------------


def _traceback_depth(exc):
    tb, n = exc.__traceback__, 0
    while tb is not None:
        tb, n = tb.tb_next, n + 1
    return n


def test_idempotency_key_accessor():
    with pytest.raises(RuntimeError, match="outside an idempotent tool"):
        idempotency_key()
    with bound_key("outer"):
        assert idempotency_key() == "outer"
        with bound_key("inner"):
            assert idempotency_key() == "inner"
        assert idempotency_key() == "outer"
        with pytest.raises(ValueError):
            with bound_key("boom"):
                raise ValueError("x")
        assert idempotency_key() == "outer"
        bad = Unkeyable("client is object")
        with bound_key(bad):
            depths = []
            for _ in range(3):
                with pytest.raises(Unkeyable, match="client is object") as info:
                    idempotency_key()
                assert info.value is bad
                depths.append(_traceback_depth(info.value))
            assert depths[0] == depths[1] == depths[2]  # tracebacks don't pile up
    with pytest.raises(RuntimeError):
        idempotency_key()


# --- is_unconfirmed ------------------------------------------------------------------------------


def err(name, module="myapp.errors", bases=(Exception,), **attrs):
    """An error of a class named ``name`` from ``module``, carrying ``attrs``."""
    exc = type(name, bases, {"__module__": module})("x")
    for k, v in attrs.items():
        setattr(exc, k, v)
    return exc


class _Declined(Exception):
    pass


class _MaybeSent(Exception):
    pass


def _raised(fn, *args):
    try:
        fn(*args)
    except BaseException as exc:  # noqa: BLE001 - the test inspects any raised error
        return exc
    raise AssertionError("expected an exception")


def _raise_while_handling(first, then, *, chain="context"):
    """``then`` raised while handling ``first``: implicitly, ``from first`` or ``from None``."""
    def run():
        try:
            raise first
        except BaseException as exc:  # noqa: BLE001
            if chain == "cause":
                raise then from exc
            if chain == "none":
                raise then from None
            raise then
    return _raised(run)


def _eg(message, errors):
    try:
        return ExceptionGroup(message, errors)  # noqa: F821 - Python 3.11+
    except NameError:
        pytest.skip("ExceptionGroup needs Python 3.11")


@pytest.mark.parametrize("make, expected", [
    # held unless the tool says the failure is definite: an error describes only the last request
    pytest.param(lambda: ValueError("bad input"), True, id="the tool's own error"),
    pytest.param(lambda: err("RateLimitError", "openai", status_code=429), True, id="a 429"),
    pytest.param(lambda: TimeoutError("read timed out"), True, id="a timeout"),
    pytest.param(KeyboardInterrupt, True, id="KeyboardInterrupt"),
    # the author's say
    pytest.param(lambda: traccia.DefiniteFailure("card declined"), False, id="DefiniteFailure"),
    pytest.param(lambda: _raise_while_handling(TimeoutError("read"), traccia.DefiniteFailure("declined"), chain="cause"),
                 False, id="DefiniteFailure vouches for what is below it"),
    # an error raised below the author's say does not count: only the error the tool raised does
    pytest.param(lambda: _raise_while_handling(traccia.DefiniteFailure("x"), ValueError("then")), True,
                 id="an error raised while handling a DefiniteFailure"),
    # a group is judged as itself: a task group leaves out the siblings it cancelled
    pytest.param(lambda: _eg("fan-out", [traccia.DefiniteFailure("a"), traccia.DefiniteFailure("b")]), True,
                 id="a group of DefiniteFailures"),
])
def test_is_unconfirmed(make, expected):
    assert is_unconfirmed(make()) is expected


def test_release_on_and_unconfirmed_on():
    assert is_unconfirmed(_Declined("x"), release_on=(_Declined,)) is False
    assert is_unconfirmed(_Declined("x"), release_on=(_MaybeSent,)) is True
    assert is_unconfirmed(err("Sub", bases=(_Declined,)), release_on=(_Declined,)) is False  # subclasses count
    # unconfirmed_on wins, on the error itself or anywhere below it
    assert is_unconfirmed(_Declined("x"), unconfirmed_on=(_Declined,), release_on=(_Declined,)) is True
    below = [
        _raise_while_handling(_MaybeSent("sent"), traccia.DefiniteFailure("x"), chain="cause"),
        _raise_while_handling(_MaybeSent("sent"), traccia.DefiniteFailure("x")),
        _raise_while_handling(_MaybeSent("sent"), traccia.DefiniteFailure("x"), chain="none"),
    ]
    for exc in below:
        assert is_unconfirmed(exc, unconfirmed_on=(_MaybeSent,)) is True
        assert is_unconfirmed(exc) is False
    group = _eg("fan-out", [_Declined("a"), _MaybeSent("b")])
    group_type = type(group)
    assert is_unconfirmed(group, release_on=(group_type,)) is False  # the author's say on the group
    assert is_unconfirmed(group, unconfirmed_on=(_MaybeSent,), release_on=(group_type,)) is True


# --- the options belong to @govern ------------------------------------------------------------------


def test_observe_rejects_idempotency_options():
    for option, value in [("idempotent", True), ("key_fields", ["to"]), ("unconfirmed_on", [TimeoutError]),
                          ("release_on", [ValueError]), ("release_unconfirmed", True),
                          ("idempotency_scope", "workspace"), ("key_extra", lambda *a: None),
                          ("in_flight_wait_s", 5), ("key_types", {"to": "string"})]:
        with pytest.raises(TypeError):
            traccia.observe(as_type="tool", name="t", **{option: value})


# --- settings from the dashboard (UI) -----------------------------------------------------------------

UI_KEY, UI_ENDPOINT = "key", "https://app.traccia.ai/v1/traces"


class _UiServer:
    """Traccia whose status answer carries ``tools`` (or ``tools_by_agent[agent]``) as
    ``idempotency_tools``; a check allows and reserves any key it is sent. Like the dashboard, a
    check of a tool ``cold_tools`` lists, sent unmarked by an SDK with the idempotency_tools
    capability, is answered with that tool's settings."""

    def __init__(self):
        self.tools, self.tools_by_agent, self.status_code, self.cold_tools = {}, {}, 200, {}
        self.always_settings = False  # a broken server: every check of a cold tool gets settings
        self.gets, self.checks, self.settles, self.check_caps = [], [], [], []

    def get(self, url, headers=None, timeout=None):
        self.gets.append({"url": url, "headers": dict(headers or {})})
        agent = url.rsplit("/", 2)[-2]
        body = {"status": "allowed", "idempotency_tools": self.tools_by_agent.get(agent, self.tools)}
        return _response(self.status_code, body)

    def post(self, url, headers=None, json=None, timeout=None):
        if url.endswith("/check"):
            self.checks.append(json)
            caps = (headers or {}).get("X-Traccia-Caps")
            self.check_caps.append(caps)
            name = json["action"]["name"]
            asked = caps == "idempotency_tools" and not json["action"].get("idempotent")
            if name in self.cold_tools and (asked or self.always_settings):
                return _response(200, {
                    "id": "s", "effect": "deny", "would_have": False, "reasons": ["idempotency_settings"],
                    "obligations": {"idempotency_denied": "idempotency_settings",
                                    "idempotency_settings": {name: self.cold_tools[name]}}})
            idem = (json.get("context") or {}).get("idempotency") or {}
            obligations = {"idempotency": {"key": idem["key"], "token": "t", "window_s": 3600}} if idem.get("key") else {}
            return _response(200, {"id": "d", "effect": "allow", "would_have": False, "reasons": [],
                                   "obligations": obligations})
        self.settles.append(json)
        return _response(200, {"ok": True})

    def idempotency(self):
        """The idempotency field of each check, None for a check that is not idempotent."""
        return [(c["context"].get("idempotency") if c["action"].get("idempotent") else None) for c in self.checks]

    def outcomes(self):
        return [s["idempotency"]["outcome"] for s in self.settles]


def _response(status, body):
    from unittest.mock import MagicMock

    return MagicMock(status_code=status, json=lambda: body)


@pytest.fixture
def ui_server(monkeypatch):
    from traccia import get_tracer_provider, set_tracer_provider
    from traccia.governance import idempotency as idem
    from traccia.governance import policy
    from traccia.governance.config import gov_config
    from traccia.tracer.provider import TracerProvider

    server = _UiServer()
    monkeypatch.setattr(policy, "_status_cache", policy.AgentStatusCache())
    monkeypatch.setattr(policy, "_inflight", policy._InFlightCoalescer())
    monkeypatch.setattr(policy, "_http_session", server)
    monkeypatch.setattr(policy.client_config, "resolve_credentials", lambda: (UI_KEY, UI_ENDPOINT))
    monkeypatch.setattr("traccia.governance.pep._http_session", server)
    monkeypatch.setattr("traccia.governance.pep._credentials", lambda: (UI_KEY, UI_ENDPOINT))
    monkeypatch.setattr(gov_config, "status_check_endpoint", None)
    monkeypatch.setattr(gov_config, "status_cache_ttl_seconds", 60)
    idem._warned_ui.clear()  # warned once per tool: start from none
    previous = get_tracer_provider()
    set_tracer_provider(TracerProvider())
    yield server
    set_tracer_provider(previous)


def _in_run(tool, *args, agent="a1", policy_fail_mode=None, **kwargs):
    """``tool`` called inside a governed run of ``agent``."""
    @traccia.govern(agent_id=agent, name="run", policy_fail_mode=policy_fail_mode)
    def run():
        return tool(*args, **kwargs)

    return run()


def _key_or_reason():
    try:
        return idempotency_key()
    except Unkeyable as exc:
        return f"unkeyable: {exc}"


def test_ui_settings_mark_unmarked_tool_idempotent(ui_server):
    ui_server.tools = {" Refund ": {}}  # matched trimmed, ignoring case

    @traccia.govern(name="refund", as_type="tool")
    def refund(order_id):
        return _key_or_reason()

    key = _in_run(refund, "o1")
    [sent] = ui_server.idempotency()
    assert sent["key"] == derive_key("a1", "refund", {"order_id": "o1"})
    assert sent["source"] == "ui"
    assert key.startswith("idk1_")
    assert ui_server.outcomes() == ["commit"]


def test_ui_settings_reach_an_async_run(ui_server):
    """An async run checks its status off the event loop; the answer's settings still reach the run."""
    import asyncio

    ui_server.tools = {"refund": {}}

    @traccia.govern(name="refund", as_type="tool")
    def refund(order_id):
        return _key_or_reason()

    @traccia.govern(agent_id="a1", name="run")
    async def run():
        return refund("o1")

    key = asyncio.run(run())
    [sent] = ui_server.idempotency()
    assert sent["key"] == derive_key("a1", "refund", {"order_id": "o1"})
    assert sent["source"] == "ui"
    assert key.startswith("idk1_")


@pytest.mark.parametrize("ui, code, agent, args, extra, scope", [
    pytest.param({"key_fields": ["amount"]}, {"idempotent": True, "key_fields": ["order_id"]}, "a1", {"amount": 5},
                 None, None, id="key_fields override code"),
    # a workspace key leaves the agent out; the code key_fields still apply (the UI did not set them)
    pytest.param({"scope": "workspace"}, {"idempotent": True, "key_fields": ["order_id"]}, None, {"order_id": "o1"},
                 None, "workspace", id="scope overrides code"),
    pytest.param({"key_fields": ["order_id"]}, {"idempotent": True, "key_extra": lambda order_id, amount: "tenant-1"},
                 "a1", {"order_id": "o1"}, "tenant-1", None, id="code key_extra kept"),
    pytest.param({"key_fields": []}, {}, "a1", {"order_id": "o1", "amount": 5}, None, None,
                 id="empty key_fields means all arguments"),
])
def test_ui_settings_key(ui_server, ui, code, agent, args, extra, scope):
    ui_server.tools = {"refund_ui": ui}

    @traccia.govern(name="refund_ui", as_type="tool", **code)
    def refund(order_id, amount):
        return None

    _in_run(refund, "o1", 5)
    [check] = ui_server.checks
    assert check["context"]["idempotency"]["key"] == derive_key(agent, "refund_ui", args, extra=extra)
    assert check["context"]["idempotency"]["source"] == "ui"
    assert check["action"].get("idempotency_scope") == scope


def test_no_settings_when_status_unanswered(ui_server):
    ui_server.status_code = 503
    ui_server.tools = {"refund_na": {"key_fields": ["amount"]}, "lookup_na": {}}

    @traccia.govern(name="refund_na", as_type="tool", idempotent=True, key_fields=["order_id"])
    def refund(order_id, amount):
        return lookup("o1")

    @traccia.govern(name="lookup_na", as_type="tool")
    def lookup(order_id):
        return None

    _in_run(refund, "o1", 5, policy_fail_mode="open")
    code, unmarked = ui_server.idempotency()
    assert code == {"key": code["key"], "fallback_key": code["fallback_key"], "source": "code", "in_code": True}
    assert code["key"] == derive_key("a1", "refund_na", {"order_id": "o1"})
    assert unmarked is None  # the UI listing never arrived: not idempotent


def test_status_settings_are_requested_and_cached(ui_server):
    from traccia.governance.policy import AgentStatusCache

    cache = AgentStatusCache(ttl_seconds=60)
    cache.set("k", "allowed", "p1", idempotency_tools={"refund": {"scope": "workspace"}})
    assert cache.get("k") == ("allowed", "p1", {"refund": {"scope": "workspace"}})
    cache.set("k2", "allowed")
    assert cache.get("k2") == ("allowed", None, {})

    ui_server.tools = {"refund_ch": {}}

    @traccia.govern(name="refund_ch", as_type="tool")
    def refund(order_id):
        return None

    _in_run(refund, "o1")
    _in_run(refund, "o2")
    [get] = ui_server.gets  # the second run used the cached status
    assert get["headers"]["X-Traccia-Caps"] == "idempotency_tools"
    assert get["headers"]["Authorization"] == f"Bearer {UI_KEY}"
    assert [s["source"] for s in ui_server.idempotency()] == ["ui", "ui"]


def test_ui_settings_belong_to_the_run_agent(ui_server):
    """A nested governed agent uses its own settings, and the outer run's come back after it; a
    public status check of another agent does not change them."""
    from traccia.governance.policy import check_agent_status

    ui_server.tools_by_agent = {"a1": {"refund_ag": {}}, "a2": {}}

    @traccia.govern(name="refund_ag", as_type="tool")
    def refund(order_id):
        return None

    @traccia.govern(agent_id="a2", name="sub_agent")
    def sub_agent():
        return refund("o2")

    def outer():
        check_agent_status("a2")
        refund("o1")
        sub_agent()
        refund("o3")

    _in_run(outer)
    sent = ui_server.idempotency()
    assert [s and s["source"] for s in sent] == ["ui", None, "ui"]


def test_idempotency_source_on_checks_and_spans(ui_server):
    """The UI's settings win (source "ui"), but in_code still tells rules with no tool list to judge
    a tool marked in code."""
    from traccia.context import get_current_span

    ui_server.tools = {"ui_sp": {}, "both_sp": {}}
    seen = {}

    def tool(name, **opts):
        @traccia.govern(name=name, as_type="tool", **opts)
        def fn():
            seen[name] = dict(get_current_span().attributes)
        return fn

    tools = [tool("ui_sp"), tool("code_sp", idempotent=True), tool("both_sp", idempotent=True), tool("plain_sp")]
    _in_run(lambda: [t() for t in tools])
    ui, code, both, plain = ui_server.idempotency()
    assert (ui["source"], code["source"], both["source"], plain) == ("ui", "code", "ui", None)
    assert ("in_code" in ui, code.get("in_code"), both.get("in_code")) == (False, True, True)
    attrs = ("tool.idempotent", "tool.idempotency_source", "tool.idempotent_in_code")
    assert [tuple(seen[n].get(a) for a in attrs) for n in ("ui_sp", "code_sp", "both_sp", "plain_sp")] == [
        (True, "ui", None), (True, "code", True), (True, "ui", True), (None, None, None)]


def test_ui_key_field_the_tool_lacks_is_unkeyable(ui_server):
    ui_server.tools = {"refund_cr": {"key_fields": ["order"]}}

    @traccia.govern(name="refund_cr", as_type="tool")
    def refund(order_id):
        return _key_or_reason()

    reason = _in_run(refund, "o1")
    [sent] = ui_server.idempotency()
    assert sent["source"] == "ui" and "key" not in sent and "'order'" in sent["unkeyable"]
    assert reason == f"unkeyable: {sent['unkeyable']}"  # it ran, unkeyed
    assert ui_server.settles == []  # nothing was reserved


def test_a_dashboard_idempotent_tool_keeps_its_settings_when_the_status_goes_unanswered(ui_server, monkeypatch):
    # The dashboard marked the tool idempotent in an earlier answer; the next status check goes
    # unanswered. The tool keeps the last settings Traccia gave, so it is still checked as idempotent.
    from traccia.governance.config import gov_config
    from traccia.governance.policy import AgentBlockedError

    ui_server.tools = {"refund_r3": {}}

    @traccia.govern(name="refund_r3", as_type="tool")
    def refund(order_id):
        return order_id

    _in_run(refund, "o1", policy_fail_mode="open")
    assert ui_server.checks[-1]["action"].get("idempotent")
    monkeypatch.setattr(gov_config, "status_cache_ttl_seconds", 0)  # the cached answer has expired
    ui_server.status_code = 503
    try:
        _in_run(refund, "o2", policy_fail_mode="open")
    except AgentBlockedError:
        pass
    assert len(ui_server.gets) == 2
    assert ui_server.checks[-1]["action"].get("idempotent")


def test_a_dashboard_idempotent_tool_keys_only_the_arguments_passed(ui_server):
    # As for a tool marked in code (and in Node): a default the call left out is not keyed.
    ui_server.tools = {"refund": {}}

    @traccia.govern(name="refund", as_type="tool")
    def refund(order_id, currency="usd"):
        return order_id

    _in_run(refund, "o1")
    _in_run(refund, "o1", currency="usd")
    assert [i["key"] for i in ui_server.idempotency()] == [
        derive_key("a1", "refund", {"order_id": "o1"}),
        derive_key("a1", "refund", {"order_id": "o1", "currency": "usd"}),
    ]


# --- cold start: the check answers a listed tool sent unmarked with its settings ----------------


def _cold(ui_server, settings):
    ui_server.status_code = 503  # no settings from the status: a cold start
    ui_server.cold_tools = {"refund": settings}


def _refund_tool():
    @traccia.govern(name="refund", as_type="tool")
    def refund(order_id, amount=1):
        return _key_or_reason()

    return refund


def test_a_cold_start_keys_the_call_with_the_settings_the_check_sends(ui_server):
    _cold(ui_server, {"key_fields": ["order_id"]})
    key = _in_run(_refund_tool(), "o1", amount=5, policy_fail_mode="open")
    warm = derive_key("a1", "refund", {"order_id": "o1", "amount": 5}, ["order_id"])
    first, second = ui_server.checks
    assert "idempotent" not in first["action"] and ui_server.check_caps[0] == "idempotency_tools"
    assert second["action"]["idempotent"] is True and ui_server.check_caps[1] is None
    assert second["context"]["idempotency"]["key"] == warm  # the key a warm process sends
    assert second["context"]["idempotency"]["source"] == "ui" and "recheck" not in second["context"]["idempotency"]
    assert key.startswith("idk1_") and ui_server.outcomes() == ["commit"]


def test_a_cold_start_keeps_the_settings_for_the_rest_of_the_run(ui_server):
    _cold(ui_server, {})
    refund = _refund_tool()

    @traccia.govern(agent_id="a1", name="run", policy_fail_mode="open")
    def run():
        return refund("o1"), refund("o2")

    run()
    assert [bool(c["action"].get("idempotent")) for c in ui_server.checks] == [False, True, True]


def test_a_cold_start_async_tool_keys_the_call_alike(ui_server):
    _cold(ui_server, {"key_fields": ["order_id"]})

    @traccia.govern(name="refund", as_type="tool")
    async def refund(order_id):
        return _key_or_reason()

    @traccia.govern(agent_id="a1", name="run", policy_fail_mode="open")
    async def run():
        return await refund("o1")

    asyncio.run(run())
    assert ui_server.idempotency()[-1]["key"] == derive_key("a1", "refund", {"order_id": "o1"}, ["order_id"])


def test_a_cold_start_call_the_settings_cannot_key_is_checked_as_unkeyable(ui_server):
    _cold(ui_server, {"key_fields": ["order_ref"]})
    reason = _in_run(_refund_tool(), "o1", policy_fail_mode="open")
    sent = ui_server.idempotency()[-1]
    assert "order_ref" in sent["unkeyable"] and reason == f"unkeyable: {sent['unkeyable']}"


def test_a_raw_policy_check_never_asks_for_settings(ui_server):
    from traccia.governance.pep import check_policy

    with traccia.runtime_config.run_identity(agent_id="a1"):
        check_policy(action={"type": "tool_call", "name": "refund"})
    assert ui_server.check_caps == [None]


def test_a_cold_start_leaves_only_the_real_decision_on_the_span(ui_server):
    from traccia.context import get_current_span

    _cold(ui_server, {})

    @traccia.govern(name="refund", as_type="tool")
    def refund(order_id):
        return dict(get_current_span().attributes)

    attrs = _in_run(refund, "o1", policy_fail_mode="open")
    assert attrs["traccia.policy.decision_id"] == "d" and attrs["traccia.policy.effect"] == "allow"
    assert "traccia.policy.reason" not in attrs  # not the settings answer's reason


def test_a_cold_start_asks_for_settings_once(ui_server):
    _cold(ui_server, {})
    ui_server.always_settings = True
    ran = []

    @traccia.govern(name="refund", as_type="tool")
    def refund(order_id):
        ran.append(order_id)

    from traccia.governance.policy import AgentBlockedError, ToolSettingsReply

    with pytest.raises(AgentBlockedError) as blocked:
        _in_run(refund, "o1", policy_fail_mode="open")
    assert not isinstance(blocked.value, ToolSettingsReply)
    assert len(ui_server.checks) == 2 and ran == []
