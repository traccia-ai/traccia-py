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


def test_user_code_to_the_traccia_host_is_checked():
    """No hostname exemption: same origin, another path and another port are all checked."""
    requests = pytest.importorskip("requests")
    urls = [
        "https://app.traccia.ai/api/v1/policy/check",  # same origin as the SDK's own calls
        "https://app.traccia.ai/other/service",  # same host, another route
        "https://app.traccia.ai:8443/admin",  # same host, another port
    ]
    session = requests.Session()
    adapter = _redirecting_adapter(requests, {})
    session.mount("https://", adapter)
    checks = _Checks()
    with _governed(), patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        for url in urls:
            assert outbound_http.should_check(url) is True
            session.get(url)
    assert [url for _, _, url in checks.seen] == urls


def test_sdk_traffic_is_not_checked():
    with _governed(), patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        with runtime_config.sdk_traffic():
            assert outbound_http.should_check(PROD_URL) is False
            assert outbound_http.should_check("https://app.traccia.ai/api/v1/policy/check") is False
        assert outbound_http.should_check(PROD_URL) is True


def _fake_network(requests, body=b"{}"):
    """Answer every requests call without the network; record (url, sdk_traffic marker)."""
    sent = []

    def send(self, request, **kwargs):
        sent.append((request.url, runtime_config.is_sdk_traffic()))
        response = requests.Response()
        response.status_code, response._content, response.url = 200, body, request.url
        response.request = request
        response.headers["Content-Type"] = "application/json"
        return response

    return patch("requests.adapters.HTTPAdapter.send", send), sent


def test_sdk_calls_through_patched_requests_are_not_checked():
    """Policy check, settle, status, prompt and eval runtime calls are the SDK's own traffic."""
    requests = pytest.importorskip("requests")
    from traccia.eval import client as eval_client
    from traccia.governance import policy
    from traccia.prompts import client as prompts_client

    network, sent = _fake_network(requests)
    checks = _Checks()
    with _governed(), network, patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        policy._http_session.post("https://app.traccia.ai/api/v1/policy/check", json={})
        policy._http_session.get("https://app.traccia.ai/api/v1/agents/a/status")
        policy._SdkSession().post("https://app.traccia.ai/api/v1/policy/settle", json={})
        try:
            prompts_client.fetch_prompt_runtime("p", api_key="key", prompt_api_base="https://app.traccia.ai")
        except Exception:
            pass  # the fake answer may not be a valid prompt; only the request matters
        eval_client._request("GET", "/api/v1/eval-runtime/datasets/d", api_key="key",
                             prompt_api_base="https://app.traccia.ai")
    assert checks.seen == []
    assert len(sent) == 5 and all(marked for _, marked in sent)


def test_otlp_export_is_sdk_traffic_on_any_thread(monkeypatch):
    """The exporter marks its own sends: a background thread inherits no ContextVar."""
    requests = pytest.importorskip("requests")
    monkeypatch.undo()  # conftest stubs the OTel export; run the real one against a fake network
    import threading

    from opentelemetry.sdk.trace import TracerProvider

    from traccia.exporter.otlp_exporter import OTLPExporter

    exporter = OTLPExporter(endpoint="https://app.traccia.ai/v2/traces", api_key="key")
    span = TracerProvider().get_tracer("t").start_span("work")
    span.end()
    network, sent = _fake_network(requests, body=b"")
    checks = _Checks()
    with network, patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        with _governed():
            exporter._otel_exporter.export([span])  # e.g. a flush on the caller's thread
        thread = threading.Thread(target=exporter._otel_exporter.export, args=([span],))
        thread.start()
        thread.join()
    assert checks.seen == []
    assert [marked for _, marked in sent] == [True, True]


def test_batch_processor_export_is_sdk_traffic():
    from traccia.processors.batch_processor import BatchSpanProcessor

    seen = []

    class Exporter:
        def export(self, spans):
            seen.append(runtime_config.is_sdk_traffic())
            return True

        def shutdown(self):
            pass

    processor = BatchSpanProcessor(Exporter())
    try:
        processor._export([])
    finally:
        processor.shutdown()
    assert seen == [True]


def test_policy_check_to_the_same_host_does_not_recurse():
    """The real check goes out once, through the patched client, and the user call follows."""
    requests = pytest.importorskip("requests")
    from traccia.governance import pep

    network, sent = _fake_network(requests, body=json.dumps(_decision()).encode())
    creds = ("key", "https://app.traccia.ai/v2/traces")
    with _governed(), network, patch("traccia.governance.pep._credentials", return_value=creds), \
            patch("traccia.client_config.resolve_credentials", return_value=creds):
        requests.get("https://app.traccia.ai:8443/admin")
    assert [url for url, _ in sent] == [
        f"https://app.traccia.ai{pep.CHECK_PATH}",
        "https://app.traccia.ai:8443/admin",
    ]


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
    # A generator body cannot be hashed without consuming it: it gets a one-off fingerprint,
    # and is still sent.
    assert prints[2] != outbound_http.request_fingerprint("POST", "https://safe.example.com/upload", "unhashed", "key")
    assert sent[-1] == "https://safe.example.com/upload"


def test_stream_bodies_never_share_a_fingerprint():
    httpx = pytest.importorskip("httpx")
    transport, _sent = _httpx_transport(httpx, {})
    checks = _Inputs()
    with _governed(), patch("traccia.governance.pep.check_policy", checks), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        with httpx.Client(transport=transport) as client:
            for _ in range(2):
                client.post("https://safe.example.com/upload", content=(c for c in [b"same"]))
            for _ in range(2):
                client.post("https://safe.example.com/upload", content=b"same")
    prints = [p["context"]["input"]["request_fingerprint"] for p in checks.payloads]
    assert prints[0] != prints[1]  # stream bodies: never equal, even for the same bytes
    assert prints[2] == prints[3]  # byte bodies: bound to the exact body
    url = "https://safe.example.com/upload"
    assert outbound_http.request_fingerprint("POST", url, "unhashed", "key") != \
        outbound_http.request_fingerprint("POST", url, "unhashed", "key")
    assert outbound_http.request_fingerprint("POST", url, "none", "key") == \
        outbound_http.request_fingerprint("POST", url, "none", "key")


class _ApprovalServer:
    """Simulates Traccia: an approved fingerprint lets that exact request through once more."""

    def __init__(self):
        self.approved, self.pending = set(), []

    def __call__(self, *, action, context=None, resource=None):
        fp = context["input"].get("request_fingerprint")
        if fp in self.approved:
            return _decision()
        self.pending.append(fp)
        raise ApprovalPending("held", approval_id=f"a{len(self.pending)}")

    def approve_last(self):
        self.approved.add(self.pending[-1])


def test_an_approval_is_never_reused_for_a_stream_body():
    httpx = pytest.importorskip("httpx")
    transport, sent = _httpx_transport(httpx, {})
    server = _ApprovalServer()
    url = "https://api.prod.example.com/admin"
    with _governed(), patch("traccia.governance.pep.check_policy", server), \
            patch("traccia.client_config.resolve_credentials", return_value=TRACCIA):
        with httpx.Client(transport=transport) as client:
            # A byte body: approved once, the retry of the same request goes out.
            with pytest.raises(ApprovalPending):
                client.post(url, content=b"refund 10")
            server.approve_last()
            assert client.post(url, content=b"refund 10").status_code == 200
            with pytest.raises(ApprovalPending):  # another body is another request
                client.post(url, content=b"refund 9999")
            # A stream body cannot be verified: its approval never matches a retry.
            with pytest.raises(ApprovalPending):
                client.post(url, content=(c for c in [b"refund 10"]))
            server.approve_last()
            with pytest.raises(ApprovalPending):
                client.post(url, content=(c for c in [b"refund 10"]))
    assert sent == [url]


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
