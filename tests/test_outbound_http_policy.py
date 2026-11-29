"""TRC-307: outbound HTTP requests under @govern are checked, one check per hop."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from traccia import runtime_config
from traccia.governance import outbound_http
from traccia.governance.policy import AgentBlockedError, ApprovalPending

PROD_URL = "https://api.prod.example.com/admin"
TRACCIA = ("key", "https://app.traccia.ai/v2/traces")


@pytest.fixture(autouse=True)
def outbound_on():
    outbound_http.patch_outbound_http()
    runtime_config.set_config_value(outbound_http.CONFIG_KEY, True)
    yield
    runtime_config.set_config_value(outbound_http.CONFIG_KEY, None)


def _decision(effect="allow"):
    return {"id": "d", "effect": effect, "would_have": False, "reasons": ["boundary"], "obligations": {}}


class _Checks:
    """Answers policy checks without the network, records what was checked."""

    def __init__(self, deny_hosts=(), queue_hosts=()):
        self.seen = []
        self.deny_hosts, self.queue_hosts = deny_hosts, queue_hosts

    def __call__(self, *, action, context=None, resource=None):
        url = context["input"]["url"]
        self.seen.append((action["type"], action["method"], url))
        if any(h in url for h in self.queue_hosts):
            raise ApprovalPending("held", approval_id="a1")
        if any(h in url for h in self.deny_hosts):
            raise AgentBlockedError("denied by Environment Boundary")
        return _decision()


def _governed():
    return runtime_config.run_identity(agent_id="support", pep_enabled=True)


def test_off_by_default_and_outside_govern():
    runtime_config.set_config_value(outbound_http.CONFIG_KEY, None)
    with patch.dict("os.environ", {"TRACCIA_CHECK_OUTBOUND_HTTP": ""}):
        assert outbound_http.enabled() is False
    with patch.dict("os.environ", {"TRACCIA_CHECK_OUTBOUND_HTTP": "1"}):
        assert outbound_http.enabled() is True
    runtime_config.set_config_value(outbound_http.CONFIG_KEY, True)
    # Not inside @govern: nothing is checked.
    assert outbound_http.should_check(PROD_URL) is False


def test_traccia_itself_is_never_checked():
    with _governed(), patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        assert outbound_http.should_check("https://app.traccia.ai/api/v1/policy/check") is False
        assert outbound_http.should_check(PROD_URL) is True


def test_requests_checks_before_sending_and_denies():
    requests = pytest.importorskip("requests")

    checks = _Checks(deny_hosts=("prod.example.com",))
    with _governed(), patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        with pytest.raises(AgentBlockedError):
            requests.get(PROD_URL, timeout=1)
    assert checks.seen == [("http_request", "GET", PROD_URL)]


def _redirecting_adapter(requests, hops):
    """A transport adapter that answers each URL from *hops* without the network."""
    from requests.adapters import BaseAdapter
    from requests.models import Response

    class Adapter(BaseAdapter):
        sent = []

        def send(self, request, **kwargs):
            self.sent.append(request.url)
            response = Response()
            response.request = request
            response.url = request.url
            target = hops.get(request.url)
            if target:
                response.status_code = 302
                response.headers["Location"] = target
            else:
                response.status_code = 200
            response._content = b"ok"
            return response

        def close(self):
            pass

    return Adapter()


def test_requests_checks_every_redirect_hop():
    requests = pytest.importorskip("requests")
    session = requests.Session()
    adapter = _redirecting_adapter(requests, {"https://safe.example.com/start": PROD_URL})
    session.mount("https://", adapter)
    checks = _Checks(deny_hosts=("prod.example.com",))
    with _governed(), patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        with pytest.raises(AgentBlockedError):
            session.get("https://safe.example.com/start")
    assert [url for _, _, url in checks.seen] == ["https://safe.example.com/start", PROD_URL]
    # The production hop was never sent.
    assert adapter.sent == ["https://safe.example.com/start"]


def test_requests_without_a_match_go_out():
    requests = pytest.importorskip("requests")
    session = requests.Session()
    adapter = _redirecting_adapter(requests, {})
    session.mount("https://", adapter)
    checks = _Checks()
    with _governed(), patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        assert session.post("https://safe.example.com/x").status_code == 200
    assert checks.seen == [("http_request", "POST", "https://safe.example.com/x")]


def test_policy_check_traffic_does_not_recurse():
    from unittest.mock import MagicMock

    from traccia.governance import pep

    calls = []

    def fake_post(url, **kwargs):
        calls.append(url)
        return MagicMock(status_code=200, json=lambda: _decision())

    with _governed(), patch("traccia.governance.pep._credentials", return_value=("key", "https://checks.internal.example/v2/traces")), \
            patch("traccia.client_config.resolve_credentials", return_value=("key", "https://other.example/v2/traces")), \
            patch.object(pep._http_session, "post", side_effect=fake_post):
        outbound_http.check_request("GET", "https://safe.example.com/")
    assert calls == ["https://checks.internal.example/api/v1/policy/check"]


def test_approval_pending_stops_the_request():
    requests = pytest.importorskip("requests")
    session = requests.Session()
    adapter = _redirecting_adapter(requests, {})
    session.mount("https://", adapter)
    with _governed(), patch("traccia.governance.pep.check_policy", _Checks(queue_hosts=("prod.example.com",))), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        with pytest.raises(ApprovalPending):
            session.get(PROD_URL)
    assert adapter.sent == []


def _httpx_transport(httpx, hops):
    sent = []

    def handler(request):
        sent.append(str(request.url))
        target = hops.get(str(request.url))
        if target:
            return httpx.Response(302, headers={"Location": target})
        return httpx.Response(200, text="ok")

    return httpx.MockTransport(handler), sent


def test_httpx_checks_every_redirect_hop():
    httpx = pytest.importorskip("httpx")
    transport, sent = _httpx_transport(httpx, {"https://safe.example.com/start": PROD_URL})
    checks = _Checks(deny_hosts=("prod.example.com",))
    with _governed(), patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        with httpx.Client(transport=transport, follow_redirects=True) as client:
            with pytest.raises(AgentBlockedError):
                client.get("https://safe.example.com/start")
    assert [url for _, _, url in checks.seen] == ["https://safe.example.com/start", PROD_URL]
    assert sent == ["https://safe.example.com/start"]


def test_httpx_async_checks_every_redirect_hop():
    httpx = pytest.importorskip("httpx")
    transport, sent = _httpx_transport(httpx, {"https://safe.example.com/start": PROD_URL})
    checks = _Checks(deny_hosts=("prod.example.com",))

    async def run():
        async with httpx.AsyncClient(transport=transport, follow_redirects=True) as client:
            await client.get("https://safe.example.com/start")

    with _governed(), patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        with pytest.raises(AgentBlockedError):
            asyncio.run(run())
    assert [url for _, _, url in checks.seen] == ["https://safe.example.com/start", PROD_URL]
    assert sent == ["https://safe.example.com/start"]


def test_patching_twice_is_harmless():
    first = outbound_http.patch_outbound_http()
    second = outbound_http.patch_outbound_http()
    assert first == second


# --- the destination sent for the check carries no credentials ---------------------------

@pytest.mark.parametrize("url, sent", [
    ("https://user:secret@api.prod.example.com:8443/admin/x?token=abc&sig=1#frag",
     "https://api.prod.example.com:8443/admin/x"),
    ("https://api.prod.example.com/admin?X-Amz-Signature=abc", "https://api.prod.example.com/admin"),
    ("http://[2001:db8::1]:8080/p?q=1", "http://[2001:db8::1]:8080/p"),
    ("HTTPS://API.Example.COM", "https://api.example.com"),
    ("not a url", ""),
])
def test_sanitize_destination(url, sent):
    assert outbound_http.sanitize_destination(url) == sent


def test_policy_check_receives_only_the_sanitized_destination():
    checks = _Checks()
    with patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA), _governed():
        outbound_http.check_request("post", "https://bob:pw@api.prod.example.com/admin?token=abc#x")
    assert checks.seen == [("http_request", "POST", "https://api.prod.example.com/admin")]


# --- which clients are actually checked ------------------------------------------------

def test_patch_status_reports_patched_clients():
    outbound_http.patch_outbound_http()
    status = outbound_http.patch_status()
    assert status["requests"] == "patched"
    assert status["httpx"] == "patched"
    from traccia.governance import outbound_http_status

    assert outbound_http_status() == status


def test_unsupported_httpx_is_reported_and_warned(caplog, monkeypatch):
    import httpx

    monkeypatch.setitem(outbound_http._patched, "httpx", False)
    monkeypatch.setattr(outbound_http, "_warned", set())
    monkeypatch.delattr(httpx.Client, "_send_single_request")
    caplog.set_level("WARNING", logger="traccia.governance")
    result = outbound_http.patch_outbound_http()
    assert result["httpx"] is False
    assert outbound_http.patch_status()["httpx"] == "unsupported"
    assert any("NOT checked" in r.getMessage() and "httpx" in r.getMessage() for r in caplog.records)
    # Warned once, not on every call.
    caplog.clear()
    outbound_http.patch_outbound_http()
    assert not caplog.records
    monkeypatch.setitem(outbound_http._status, "httpx", "patched")


# --- request_fingerprint: binds an approval to the exact request ------------------------

import hashlib  # noqa: E402
import hmac  # noqa: E402
import json  # noqa: E402


class _Inputs(_Checks):
    """Records the whole check payload."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.payloads = []

    def __call__(self, *, action, context=None, resource=None):
        self.payloads.append({"action": action, "context": context})
        return super().__call__(action=action, context=context, resource=resource)


def _fingerprint(method, url, body):
    with patch("traccia.governance.pep.check_policy", checks := _Inputs()), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA), _governed():
        outbound_http.check_request(method, url, outbound_http.body_digest(body))
    return checks.payloads[0]["context"]["input"].get("request_fingerprint")


def test_fingerprint_is_the_keyed_hash_of_method_url_and_body():
    body_hash = hashlib.sha256(b'{"a":1}').hexdigest()
    expected = hmac.new(
        b"key", f"POST\nhttps://api.prod.example.com/admin?token=abc\n{body_hash}".encode(), hashlib.sha256
    ).hexdigest()
    assert _fingerprint("post", "https://bob:pw@api.prod.example.com/admin?token=abc#frag", b'{"a":1}') == expected


def test_same_request_same_fingerprint_and_any_change_another():
    base = _fingerprint("POST", "https://api.prod.example.com/admin?id=1", b"x")
    assert base == _fingerprint("POST", "https://api.prod.example.com/admin?id=1", b"x")
    assert base == _fingerprint("POST", "https://api.prod.example.com/admin?id=1#other-fragment", b"x")
    assert base != _fingerprint("POST", "https://api.prod.example.com/admin?id=2", b"x")  # query
    assert base != _fingerprint("POST", "https://api.prod.example.com/admin?id=1", b"y")  # body
    assert base != _fingerprint("PUT", "https://api.prod.example.com/admin?id=1", b"x")  # method
    assert base != _fingerprint("POST", "https://api.prod.example.com/admin?id=1", None)  # no body


def test_body_digest():
    assert outbound_http.body_digest(None) == "none"
    assert outbound_http.body_digest(b"") == "none"
    assert outbound_http.body_digest("é") == hashlib.sha256("é".encode()).hexdigest()
    assert outbound_http.body_digest(iter([b"a"])) == "unhashed"


def test_the_payload_carries_no_query_or_credentials_besides_the_fingerprint():
    checks = _Inputs()
    with patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA), _governed():
        outbound_http.check_request("post", "https://bob:pw@api.prod.example.com/admin?token=s3cr3t#x", "none")
    [payload] = checks.payloads
    assert set(payload["context"]["input"]) == {"url", "method", "request_fingerprint"}
    text = json.dumps(payload)
    for secret in ("s3cr3t", "token", "bob", "pw@"):
        assert secret not in text


def test_no_api_key_no_fingerprint():
    checks = _Inputs()
    with patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=(None, "https://app.traccia.ai/v2/traces")), \
            _governed():
        outbound_http.check_request("get", "https://api.prod.example.com/admin", "none")
    assert "request_fingerprint" not in checks.payloads[0]["context"]["input"]


def test_requests_fingerprints_the_body_it_sends():
    requests = pytest.importorskip("requests")
    from requests.adapters import BaseAdapter

    class Ok(BaseAdapter):
        def send(self, request, **kwargs):
            response = requests.Response()
            response.status_code, response._content, response.url = 200, b"ok", request.url
            return response

        def close(self):
            pass

    checks = _Inputs()
    with _governed(), patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        session = requests.Session()
        session.mount("https://", Ok())
        session.post("https://api.example.com/x?q=1", data=b"payload")
    expected = outbound_http.request_fingerprint(
        "POST", "https://api.example.com/x?q=1", hashlib.sha256(b"payload").hexdigest(), "key"
    )
    assert checks.payloads[0]["context"]["input"]["request_fingerprint"] == expected


def test_httpx_fingerprints_each_hop_and_leaves_a_stream_unread():
    httpx = pytest.importorskip("httpx")
    transport, sent = _httpx_transport(httpx, {"https://safe.example.com/start": "https://safe.example.com/next"})
    checks = _Inputs()
    with _governed(), patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        with httpx.Client(transport=transport, follow_redirects=True) as client:
            client.get("https://safe.example.com/start")
            client.post("https://safe.example.com/upload", content=(chunk for chunk in [b"a", b"b"]))
    prints = [p["context"]["input"]["request_fingerprint"] for p in checks.payloads]
    assert prints[0] == outbound_http.request_fingerprint("GET", "https://safe.example.com/start", "none", "key")
    assert prints[1] == outbound_http.request_fingerprint("GET", "https://safe.example.com/next", "none", "key")
    # A generator body cannot be hashed without consuming it: it is marked, and still sent.
    assert prints[2] == outbound_http.request_fingerprint("POST", "https://safe.example.com/upload", "unhashed", "key")
    assert sent[-1] == "https://safe.example.com/upload"


def test_httpx_fingerprints_a_known_body():
    httpx = pytest.importorskip("httpx")
    transport, _sent = _httpx_transport(httpx, {})
    checks = _Inputs()
    with _governed(), patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        with httpx.Client(transport=transport) as client:
            client.post("https://safe.example.com/x", json={"a": 1})
    body = json.dumps({"a": 1}, separators=(",", ":")).encode()
    fp = checks.payloads[0]["context"]["input"]["request_fingerprint"]
    candidates = {outbound_http.request_fingerprint("POST", "https://safe.example.com/x", hashlib.sha256(b).hexdigest(), "key")
                  for b in (body, json.dumps({"a": 1}).encode())}
    assert fp in candidates
