"""Name-or-id path segments stay one segment when they hold URL-reserved characters."""

from __future__ import annotations

import pytest

from traccia.eval import client as eval_client

BASE = "https://api.example"


class _StubResponse:
    status_code = 200
    content = b"{}"

    def json(self):
        return {}


@pytest.fixture
def sent(monkeypatch):
    """Capture the URL handed to requests.request."""
    urls = []

    def request(method, url, **kwargs):  # noqa: ARG001
        urls.append(url)
        return _StubResponse()

    monkeypatch.setattr(eval_client, "resolve_credentials", lambda **_kwargs: ("k", BASE))
    monkeypatch.setattr(eval_client.requests, "request", request)
    return urls


@pytest.mark.parametrize(
    "fetch, value, path",
    [
        (eval_client.fetch_dataset, "golden?v2", "/datasets/golden%3Fv2"),
        (eval_client.fetch_dataset_items_payload, "golden?v2", "/datasets/golden%3Fv2/items"),
        (eval_client.fetch_scorer, "Is it correct?", "/scorers/Is%20it%20correct%3F"),
        (eval_client.fetch_experiment, "exp#1", "/experiments/exp%231"),
    ],
    ids=["dataset", "dataset-items", "scorer", "experiment"],
)
def test_name_or_id_stays_one_path_segment(sent, fetch, value, path):
    fetch(value)

    assert sent == [f"{BASE}/api/v1/eval-runtime{path}"]


@pytest.mark.parametrize(
    "value, segment",
    [("a/b", "a%2Fb"), ("100%", "100%25"), ("café", "caf%C3%A9"), ("plain-id", "plain-id")],
)
@pytest.mark.parametrize(
    "fetch, kind, suffix",
    [
        (eval_client.fetch_dataset_items_payload, "datasets", "/items"),
        (eval_client.fetch_experiment, "experiments", ""),
    ],
    ids=["dataset-items", "experiment"],
)
def test_ids_with_reserved_characters_are_encoded(sent, fetch, kind, suffix, value, segment):
    fetch(value)

    assert sent == [f"{BASE}/api/v1/eval-runtime/{kind}/{segment}{suffix}"]
