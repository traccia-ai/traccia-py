"""Regression test for awaitable callable scorers in evaluate() worker threads."""

from __future__ import annotations

import importlib
from concurrent.futures import ThreadPoolExecutor

# traccia.eval re-exports evaluate(), so import the module explicitly.
evaluate_module = importlib.import_module("traccia.eval.evaluate")


async def async_scorer(**kwargs):
    return {"passed": True, "score": 1.0}


def test_async_callable_scorer_runs_in_worker_thread():
    # evaluate() calls _run_scorer from a ThreadPoolExecutor, where no event
    # loop is set for the worker thread.
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            evaluate_module._run_scorer,
            async_scorer,
            row={"input": {}, "expected_output": None, "metadata": None},
            output="hello",
            provider_keys=None,
            scorer_cache={},
            cred={},
        )
        scored = future.result()

    assert scored["status"] == "judged"
    assert scored["passed"] is True
