"""Tests for the pricing snapshot build script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_SCRIPT = (
    Path(__file__).resolve().parent.parent / "scripts" / "build_pricing_snapshot.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("build_pricing_snapshot", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resolve_ref_strips_trailing_newline_without_lookup(monkeypatch):
    module = _load_module()
    calls = []

    def fake_get(url, accept=None):
        calls.append(url)
        return b"a" * 40

    monkeypatch.setattr(module, "_get", fake_get)
    assert module.resolve_ref("a" * 40 + "\n") == "a" * 40
    assert not calls


def test_a_new_cost_field_is_listed_as_a_change_to_or_from_zero():
    summarize = _load_module().summarize
    result = summarize(
        {"gpt-4o": {"prompt": 0.0025, "completion": 0.01, "cached_prompt": 0.00025}},
        {"gpt-4o": {"prompt": 0.0025, "completion": 0.01}},
        "https://example/prices.json",
        [],
    )
    assert "| `gpt-4o` | cached_prompt | 0.0 | 0.00025 |" in result


def test_an_absent_field_equal_to_zero_is_not_a_change():
    summarize = _load_module().summarize
    previous = {"m": {"prompt": 1.0, "completion": 2.0}}
    current = {"m": {"prompt": 1.0, "completion": 2.0, "cached_prompt": 0.0}}
    result = summarize(current, previous, "u", [])
    assert "Models with a changed price (any field): 0" in result

    import pricing_normalizer

    assert pricing_normalizer.diff_models(previous, current) == set()


def test_build_lists_removed_cache_rate_and_keeps_snapshot_sparse(tmp_path):
    module = _load_module()
    from pricing_normalizer import MIN_MODELS, REQUIRED_MODELS

    names = list(REQUIRED_MODELS) + [f"model-{i}" for i in range(MIN_MODELS)]
    source = tmp_path / "rates.json"
    output = tmp_path / "snapshot.json"
    summary = tmp_path / "summary.md"
    raw = {
        name: {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}
        for name in names
    }
    model = names[0]
    raw[model]["cache_read_input_token_cost"] = 0.0001
    source.write_text(json.dumps(raw))
    assert module.build(url=source.as_uri(), output=output, summary=summary)
    assert json.loads(output.read_text())["models"][model]["cached_prompt"] == 0.1

    del raw[model]["cache_read_input_token_cost"]
    source.write_text(json.dumps(raw))
    assert module.build(url=source.as_uri(), output=output, summary=summary)
    assert f"| `{model}` | cached_prompt | 0.1 | 0.0 |" in summary.read_text()
    assert "cached_prompt" not in json.loads(output.read_text())["models"][model]
    assert not module.build(url=source.as_uri(), output=output, summary=summary)
    assert "Models with a changed price (any field): 0" in summary.read_text()


def test_big_table_prioritizes_nonzero_changes_and_reports_omitted_rows():
    summarize = _load_module().summarize
    previous = {
        f"a-{i:03d}": {"prompt": 0.001, "completion": 0.002}
        for i in range(105)
    }
    previous["z-model"] = {"prompt": 0.001, "completion": 0.002}

    current = {
        f"a-{i:03d}": {"prompt": 0.001, "completion": 0.002, "cached_prompt": 0.0001}
        for i in range(105)
    }
    current["z-model"] = {"prompt": 0.002, "completion": 0.002}

    result = summarize(current, previous, "https://example/prices.json", [])
    rows = [line for line in result.splitlines() if line.startswith("| `")]
    assert len(rows) == 100
    assert rows[0] == "| `z-model` | prompt | 0.001 | 0.002 |"
    assert rows[1] == "| `a-000` | cached_prompt | 0.0 | 0.0001 |"
    assert "… and 6 more rows omitted." in result
