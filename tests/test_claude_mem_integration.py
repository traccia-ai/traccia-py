"""Unit tests for the opt-in Claude-Mem (:37777 & MCP) integration."""

from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from unittest.mock import patch
import urllib.parse

import pytest

import traccia.integrations as integrations
from traccia.governance import outbound_http
from traccia.integrations.claude_mem import (
    ClaudeMemClient,
    ClaudeMemError,
    ClaudeMemMemory,
    build_mcp_config,
    derive_project_name,
    resolve_project,
    strip_private_tags,
    validate_worker_url,
)


class _MockWorkerState:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.routes: dict[tuple[str, str], tuple[int, dict[str, str], bytes]] = {}


def _make_handler(state: _MockWorkerState):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b""
            parsed = urllib.parse.urlsplit(self.path)
            state.requests.append(
                {
                    "method": method,
                    "path": parsed.path,
                    "query": urllib.parse.parse_qs(
                        parsed.query, keep_blank_values=True
                    ),
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": json.loads(raw_body.decode("utf-8")) if raw_body else None,
                }
            )
            spec = state.routes.get((method, parsed.path))
            if spec is None:
                body = json.dumps({"error": "not found"}).encode("utf-8")
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            status, extra_headers, body = spec
            self.send_response(status)
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

    return _Handler


@pytest.fixture()
def mock_worker():
    state = _MockWorkerState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_lazy_export_and_disabled_by_default(mock_worker) -> None:
    base_url, state = mock_worker
    assert integrations.ClaudeMemClient is ClaudeMemClient
    assert integrations.ClaudeMemMemory is ClaudeMemMemory

    mem = ClaudeMemMemory(base_url=base_url, project="proj-a")
    assert mem.enabled is False
    assert mem.client.allow_save is False
    res = mem.recall("anything")
    assert res["ok"] is False
    assert res["disabled"] is True
    assert state.requests == []


def test_outbound_http_patches_untouched(mock_worker) -> None:
    """Stdlib urllib.request avoids requests/httpx outbound_http interception hooks."""
    base_url, state = mock_worker
    state.routes[("GET", "/api/health")] = (
        200,
        {"Content-Type": "application/json"},
        json.dumps({"status": "ok"}).encode("utf-8"),
    )
    outbound_http.patch_outbound_http()
    before_status = outbound_http.patch_status()
    with patch(
        "traccia.governance.outbound_http.should_check",
        side_effect=AssertionError("must not intercept"),
    ):
        client = ClaudeMemClient(enabled=True, base_url=base_url, project="proj-a")
        res = client.health()
    assert res["ok"] is True
    assert outbound_http.patch_status() == before_status


def test_health_headers_no_auth_no_browser_headers(mock_worker) -> None:
    base_url, state = mock_worker
    state.routes[("GET", "/api/health")] = (
        200,
        {"Content-Type": "application/json"},
        json.dumps({"status": "ok"}).encode("utf-8"),
    )
    client = ClaudeMemClient(
        enabled=True, base_url=base_url, project="proj-a", token="tok-secret"
    )
    res = client.health()
    assert res["ok"] is True
    hdrs = state.requests[-1]["headers"]
    assert hdrs["user-agent"] == "claude-mem-traccia/0.1.0"
    assert "x-claude-mem-token" not in hdrs
    assert "authorization" not in hdrs
    assert "origin" not in hdrs
    assert "referer" not in hdrs
    assert not any(k.startswith("sec-fetch-") for k in hdrs)


def test_url_validation_loopback_and_remote_https() -> None:
    assert validate_worker_url("http://127.0.0.1:37777/") == "http://127.0.0.1:37777"
    assert validate_worker_url("http://localhost:37777") == "http://localhost:37777"
    assert validate_worker_url("http://[::1]:37777") == "http://[::1]:37777"
    assert (
        validate_worker_url("http://[::ffff:127.0.0.1]:37777")
        == "http://[::ffff:127.0.0.1]:37777"
    )
    assert (
        validate_worker_url("https://cmem.example.com", allow_remote=True)
        == "https://cmem.example.com"
    )

    for bad in (
        "http://example.com:37777",
        "http://user:pass@127.0.0.1:37777",
        "http://127.0.0.1:37777\r\nHost: evil",
        "ftp://127.0.0.1:37777",
        "",
    ):
        with pytest.raises(ClaudeMemError):
            validate_worker_url(bad)

    with pytest.raises(ClaudeMemError):
        validate_worker_url("http://remote.example.com:37777", allow_remote=True)


def test_no_redirects_no_proxy_bounded_and_incomplete_reads(mock_worker) -> None:
    base_url, state = mock_worker
    state.routes[("GET", "/api/health")] = (
        302,
        {"Location": "http://127.0.0.1:1/evil", "Content-Length": "0"},
        b"",
    )
    with patch.dict(
        os.environ,
        {"HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9"},
    ):
        client = ClaudeMemClient(enabled=True, base_url=base_url, project="proj-a")
        res = client.health()
    assert res["ok"] is False
    assert len(state.requests) == 1

    # Incomplete Content-Length fails closed
    state.routes[("GET", "/api/health")] = (
        200,
        {"Content-Type": "application/json", "Content-Length": "400"},
        b'{"status":"ok"}',
    )
    res_inc = client.health()
    assert res_inc["ok"] is False
    assert res_inc["offline"] is True

    # Oversized payload exceeding cap fails closed
    state.routes[("GET", "/api/health")] = (
        200,
        {"Content-Type": "application/json"},
        json.dumps({"data": "y" * 3000}).encode("utf-8"),
    )
    capped = ClaudeMemClient(
        enabled=True, base_url=base_url, project="proj-a", max_response_bytes=1024
    )
    res_big = capped.health()
    assert res_big["ok"] is False
    assert res_big["offline"] is True

    # IncompleteRead and RecursionError degrade gracefully
    with patch.object(
        client._opener, "open", side_effect=http.client.IncompleteRead(b"part")
    ):
        res_ir = client.health()
    assert res_ir["ok"] is False
    assert res_ir["offline"] is True

    with patch.object(client._opener, "open", side_effect=RecursionError("depth")):
        res_rec = client.health()
    assert res_rec["ok"] is False
    assert res_rec["offline"] is True


def test_offline_degradation() -> None:
    dead = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(_MockWorkerState()))
    dead_port = dead.server_address[1]
    dead.server_close()
    client = ClaudeMemClient(
        enabled=True,
        base_url=f"http://127.0.0.1:{dead_port}",
        project="proj-a",
        timeout_seconds=0.5,
    )
    res = client.health()
    assert res["ok"] is False
    assert res["offline"] is True


def test_search_semantic_timeline_and_observations_batch(mock_worker) -> None:
    base_url, state = mock_worker
    state.routes[("GET", "/api/search")] = (
        200,
        {"Content-Type": "application/json"},
        json.dumps(
            {
                "observations": [
                    {"id": 11, "project": "proj-a", "title": "hit"},
                    {"id": 12, "project": "proj-other", "title": "foreign"},
                    {"id": 13, "title": "no-project"},
                ],
                "sessions": [{"id": 21, "project": "proj-a"}],
                "prompts": [{"id": 31, "project": "proj-a"}],
            }
        ).encode("utf-8"),
    )
    state.routes[("GET", "/api/timeline")] = (
        200,
        {"Content-Type": "application/json"},
        json.dumps(
            {
                "observations": [
                    {"id": 11, "project": "proj-a"},
                    {"id": 99, "project": "proj-b"},
                ],
                "content": [
                    {"type": "text", "text": "### User Prompt #88\nRelated #11 and #44"}
                ],
            }
        ).encode("utf-8"),
    )
    state.routes[("POST", "/api/observations/batch")] = (
        200,
        {"Content-Type": "application/json"},
        json.dumps(
            [{"id": 11, "project": "proj-a"}, {"id": 44, "project": "proj-other"}]
        ).encode("utf-8"),
    )

    mem = ClaudeMemMemory(enabled=True, base_url=base_url, project="proj-a")
    recalled = mem.recall("auth", limit=10)
    assert recalled["ok"] is True
    assert [o["id"] for o in recalled["observations"]] == [11]
    assert recalled["timeline"]["observation_ids"] == [11, 44]
    assert state.requests[-1]["body"]["countAccess"] is False

    # Search mapping obs_type vs type
    sr = mem.client.search(
        "auth", obs_type="decision", result_type="observations", limit=5, offset=2
    )
    assert sr["totalResults"] == 3
    search_reqs = [r for r in state.requests if r["path"] == "/api/search"]
    assert search_reqs[-1]["query"]["obs_type"] == ["decision"]
    assert search_reqs[-1]["query"]["type"] == ["observations"]

    # Semantic search: blank short-circuits; <3 chars falls back and propagates errors; >=3 uses POST /api/context/semantic
    state.requests.clear()
    blank = mem.client.semantic_search("  ")
    assert blank["short_circuited"] is True
    assert state.requests == []

    state.routes[("GET", "/api/search")] = (
        503,
        {"Content-Type": "application/json"},
        json.dumps({"error": "unavailable"}).encode("utf-8"),
    )
    bad_fb = mem.client.semantic_search("hi")
    assert bad_fb["ok"] is False
    assert bad_fb["offline"] is True

    state.routes[("POST", "/api/context/semantic")] = (
        200,
        {"Content-Type": "application/json"},
        json.dumps(
            {
                "observations": [
                    {"id": 77, "project": "proj-a"},
                    {"id": 78, "project": "leak"},
                ]
            }
        ).encode("utf-8"),
    )
    sem = mem.client.semantic_search("policy decision")
    assert sem["ok"] is True
    assert [o["id"] for o in sem["observations"]] == [77]
    assert state.requests[-1]["body"]["q"] == "policy decision"

    # Timeline XOR & isError
    with pytest.raises(ClaudeMemError):
        mem.client.timeline(anchor=1, query="q")
    with pytest.raises(ClaudeMemError):
        mem.client.timeline()
    state.routes[("GET", "/api/timeline")] = (
        200,
        {"Content-Type": "application/json"},
        json.dumps(
            {"isError": True, "content": [{"type": "text", "text": "Observation #12"}]}
        ).encode("utf-8"),
    )
    assert mem.client.timeline(anchor=1)["ok"] is False


def test_save_memory_scrubber_secret_redaction_and_2xx_refusal(mock_worker) -> None:
    base_url, state = mock_worker
    state.routes[("POST", "/api/memory/save")] = (
        200,
        {"Content-Type": "application/json"},
        json.dumps({"ok": False, "error": "read-only"}).encode("utf-8"),
    )
    client = ClaudeMemClient(
        enabled=True, base_url=base_url, project="proj-a", token="hdr-tok"
    )

    # allow_save=False default
    r1 = client.save_memory("Decision: keep stdlib")
    assert r1["ok"] is False and r1["saved"] is False
    assert state.requests == []

    # Empty post-redaction short-circuit
    r2 = client.save_memory("<private>secret</private>", allow_save=True)
    assert r2["ok"] is False and r2["saved"] is False
    assert state.requests == []

    r3 = client.save_memory(
        text=(
            'Keep <private attr="a>b">secret</private> '
            "bearer my-secret-token-1 sk-abcdef12345678 ghp_1234567890abcdef "
            "github_pat_1234567890abcdef AIzaSyDummyKey1234567890 AKIAIOSFODNN7EXAMPLE "
            "xoxb-1234567890-abcdef -----BEGIN EC PRIVATE KEY-----\nKEY\n-----END EC PRIVATE KEY-----"
        ),
        title="Title <private>hidden</private> sk-9876543210abcd",
        metadata={
            "Bearer badkey99": "ghp_1234567890abcdef",
            "ok": "<private>x</private>clean",
        },
        allow_save=True,
    )
    assert r3["ok"] is False
    assert r3["saved"] is False
    sent = state.requests[-1]
    assert sent["headers"]["x-claude-mem-token"] == "hdr-tok"
    assert sent["headers"]["authorization"] == "Bearer hdr-tok"
    dumped = json.dumps(sent["body"])
    for leaked in (
        "my-secret-token-1",
        "sk-abcdef12345678",
        "ghp_1234567890abcdef",
        "github_pat_1234567890abcdef",
        "AIzaSyDummyKey1234567890",
        "AKIAIOSFODNN7EXAMPLE",
        "xoxb-1234567890-abcdef",
        "BEGIN EC PRIVATE KEY",
        "sk-9876543210abcd",
        "badkey99",
    ):
        assert leaked not in dumped
    assert sent["body"]["metadata"]["ok"] == "clean"


def test_private_scrubber_linear_performance_and_project_locking(
    tmp_path: Path,
) -> None:
    assert (
        strip_private_tags("x <private>a <private>b</private> c</private> y") == "x  y"
    )
    assert strip_private_tags("x <private a='1>2' b=\"3<4\">s</private> y") == "x  y"
    assert strip_private_tags("x </private> y") == "x  y"
    assert strip_private_tags("x <private>unclosed") == "x "
    deep = "<pri" * 25 + "<private>x</private>" + "vate>y</private>" * 25
    assert strip_private_tags(deep, max_passes=4) == ""

    t0 = time.perf_counter()
    assert strip_private_tags("<private " * 5000) == ""
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 10.0

    p1 = derive_project_name(tmp_path)
    p2 = derive_project_name(str(tmp_path))
    assert p1 == p2
    with patch.dict(os.environ, {"CLAUDE_MEM_PROJECT": "locked-proj"}):
        with pytest.raises(ClaudeMemError):
            resolve_project(project="different-proj")
    for bad in ("", "   ", "a\nb", "a\rb"):
        with pytest.raises(ClaudeMemError):
            resolve_project(project=bad)

    stdio_cfg = build_mcp_config(transport="stdio")
    assert stdio_cfg["mcpServers"]["claude-mem"]["args"] == [
        "-y",
        "claude-mem@17.18.1",
        "mcp",
    ]
    http_cfg = build_mcp_config(transport="http")
    assert http_cfg["mcpServers"]["claude-mem"]["url"] == "https://cmem.ai/api/mcp"


def test_recall_with_trace_spans_enabled(mock_worker) -> None:
    base_url, state = mock_worker
    state.routes[("GET", "/api/search")] = (
        200,
        {"Content-Type": "application/json"},
        json.dumps({"observations": [{"id": 5, "project": "proj-a"}]}).encode("utf-8"),
    )
    state.routes[("GET", "/api/timeline")] = (
        200,
        {"Content-Type": "application/json"},
        json.dumps({"observations": [{"id": 5, "project": "proj-a"}]}).encode("utf-8"),
    )
    state.routes[("POST", "/api/observations/batch")] = (
        200,
        {"Content-Type": "application/json"},
        json.dumps([{"id": 5, "project": "proj-a", "text": "traced recall"}]).encode(
            "utf-8"
        ),
    )
    mem = ClaudeMemMemory(
        enabled=True, base_url=base_url, project="proj-a", trace_spans=True
    )
    res = mem.recall("traced")
    assert res["ok"] is True
    assert len(res["observations"]) == 1


def test_env_lock_cannot_be_shadowed_and_whitespace_fails_closed(mock_worker) -> None:
    base_url, _ = mock_worker
    with patch.dict(os.environ, {"CLAUDE_MEM_PROJECT": "locked-proj"}):
        with pytest.raises(ClaudeMemError):
            ClaudeMemClient(enabled=True, base_url=base_url, project="attacker-proj")
        with pytest.raises(ClaudeMemError):
            ClaudeMemMemory(enabled=True, base_url=base_url, project="attacker-proj")

    with patch.dict(os.environ, {"CLAUDE_MEM_PROJECT": "   "}):
        with pytest.raises(ClaudeMemError):
            ClaudeMemClient(enabled=True, base_url=base_url, project="proj-a")
        with pytest.raises(ClaudeMemError):
            resolve_project(project="proj-a")


def test_semantic_context_count_payload_and_oversized_json_int(mock_worker) -> None:
    base_url, state = mock_worker
    state.routes[("POST", "/api/context/semantic")] = (
        200,
        {"Content-Type": "application/json"},
        json.dumps(
            {
                "context": "## Relevant Past Work\n### User Prompt #55\n- #11 Decision A",
                "count": 1,
            }
        ).encode("utf-8"),
    )
    client = ClaudeMemClient(enabled=True, base_url=base_url, project="proj-a")
    res = client.semantic_search("decision alpha")
    assert res["ok"] is True
    assert res["count"] == 1
    assert res["totalResults"] == 1
    assert res["observation_ids"] == [11]
    assert "Decision A" in res["context"]

    # Malformed JSON degrades cleanly on all Python versions
    state.routes[("GET", "/api/health")] = (
        200,
        {"Content-Type": "application/json"},
        b"{not-valid-json",
    )
    bad_json = client.health()
    assert bad_json["ok"] is False
    assert bad_json["offline"] is True

    # >4300-digit JSON integer degrades cleanly as ok=False, offline=True on Python 3.11+
    import sys

    state.routes[("GET", "/api/health")] = (
        200,
        {"Content-Type": "application/json"},
        b'{"big": ' + (b"9" * 4305) + b"}",
    )
    bad = client.health()
    if hasattr(sys, "get_int_max_str_digits"):
        assert bad["ok"] is False
        assert bad["offline"] is True
    else:
        assert bad["ok"] is True
