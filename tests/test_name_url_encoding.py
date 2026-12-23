"""Prompt, dataset and scorer names reach the server as given, whatever characters they hold."""

from __future__ import annotations

from urllib.parse import parse_qs, unquote, urlsplit

import pytest
import requests

from traccia.eval import client as eval_client
from traccia.prompts.client import fetch_prompt_runtime

BASE = "http://backend.test"
CRED = {"api_key": "key", "prompt_api_base": BASE}
NAMES = ["C# review", "is it safe?", "team/greet", "100% coverage", "a&b=c+d", "café", "greet"]


@pytest.fixture
def sent(monkeypatch):
    """Answer every request with ``{}`` and collect the URLs as ``requests`` sends them."""
    urls = []

    def send(self, request, **kwargs):  # noqa: ARG001
        urls.append(urlsplit(request.url))
        response = requests.Response()
        response.status_code = 200
        response._content = b"{}"
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    return urls


@pytest.mark.parametrize("name", NAMES)
def test_prompt_name_and_version_reach_the_server(sent, name):
    fetch_prompt_runtime(name, version=3, **CRED)

    (url,) = sent
    prefix, _, last = url.path.rpartition("/")
    assert prefix == "/api/v1/prompt-runtime/prompts"
    assert unquote(last) == name
    assert parse_qs(url.query) == {"version": ["3"]}


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "fetch,kind",
    [(eval_client.fetch_dataset, "datasets"), (eval_client.fetch_scorer, "scorers")],
    ids=["dataset", "scorer"],
)
def test_dataset_and_scorer_names_reach_the_server(sent, fetch, kind, name):
    fetch(name, **CRED)

    (url,) = sent
    prefix, _, last = url.path.rpartition("/")
    assert prefix == f"/api/v1/eval-runtime/{kind}"
    assert unquote(last) == name
    assert url.query == ""
