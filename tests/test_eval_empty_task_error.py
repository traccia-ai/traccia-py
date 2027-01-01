"""Empty-message task exceptions must still be recorded as evaluation errors."""

from __future__ import annotations

import importlib
import json
from concurrent.futures import Future
from unittest.mock import patch

import pytest

from traccia.cli import main
from traccia.eval import evaluate

evaluate_module = importlib.import_module("traccia.eval.evaluate")


class _SilentError(Exception):
    def __str__(self) -> str:
        return ""


@pytest.mark.parametrize(
    ("exc", "expected_error"),
    [
        pytest.param(RuntimeError(), "RuntimeError", id="runtime_error"),
        pytest.param(AssertionError(), "AssertionError", id="assertion_error"),
        pytest.param(TimeoutError(), "TimeoutError", id="timeout_error"),
        pytest.param(_SilentError(), "_SilentError", id="custom_empty_str"),
        pytest.param(ValueError("boom"), "boom", id="message_preserved"),
    ],
)
def test_task_exception_is_always_counted_in_errors(
    exc: Exception, expected_error: str
):
    def task(input):  # noqa: A002
        if input["fail"]:
            raise exc
        return "ok"

    result = evaluate(
        "empty-error",
        data=[
            {"id": "ok-1", "input": {"fail": False}},
            {"id": "bad-1", "input": {"fail": True}},
        ],
        task=task,
        scorers=[],
        persist=False,
        progress=False,
    )

    assert len(result.errors) == 1
    assert result.errors[0] == {"item_id": "bad-1", "error": expected_error}
    assert result.aggregates["error_count"] == 1
    assert result.rows[0]["panels"][0]["error"] is None
    assert result.rows[0]["panels"][0]["output"] == "ok"
    assert result.rows[1]["panels"][0]["error"] == expected_error
    assert result.rows[1]["panels"][0]["passed"] is False


def test_cli_eval_fails_on_empty_message_task_error_without_scorers(tmp_path):
    script = tmp_path / "task.py"
    script.write_text(
        "def task(item):\n    raise AssertionError()\n",
        encoding="utf-8",
    )
    out = tmp_path / "summary.json"
    dataset = {
        "id": "ds-1",
        "items": [{"id": "item-1", "input": {"q": "hi"}}],
        "dataset_snapshot_token": "tok",
        "dataset_fingerprint": "fp",
    }
    with (
        patch.object(
            evaluate_module.eval_client, "fetch_dataset", return_value=dataset
        ),
        patch.object(
            evaluate_module.eval_client,
            "fetch_dataset_items_payload",
            return_value={
                "items": [{"id": "item-1", "input": {"q": "hi"}}],
                "dataset_snapshot_token": "tok",
                "dataset_fingerprint": "fp",
            },
        ),
        patch.object(
            evaluate_module.eval_client,
            "create_experiment",
            return_value={"id": "exp-1"},
        ),
        patch(
            "traccia.client_config.resolve_credentials",
            return_value=("test-key", "http://eval.test/v1/traces"),
        ),
    ):
        code = main(["eval", str(script), "--output", str(out), "--dataset", "demo"])

    assert code == 3
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["exit_code"] == 3
    assert summary["code"] == "task_error"


def test_future_result_exception_with_empty_message_is_counted(monkeypatch):
    class _ImmediatePool:
        def __init__(self, max_workers):  # noqa: ARG002
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, *args, **kwargs):  # noqa: ARG002
            fut: Future = Future()
            fut.set_exception(RuntimeError())
            return fut

    monkeypatch.setattr(evaluate_module, "ThreadPoolExecutor", _ImmediatePool)
    result = evaluate(
        "empty-future-error",
        data=[{"id": "bad-fut", "input": {"q": 1}}],
        task=lambda _: "unreachable",
        scorers=[],
        persist=False,
        progress=False,
    )

    assert result.errors == [{"item_id": "bad-fut", "error": "RuntimeError"}]
    assert result.aggregates["error_count"] == 1
    assert result.rows[0]["panels"][0]["error"] == "RuntimeError"
    assert result.rows[0]["panels"][0]["passed"] is False
