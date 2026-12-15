"""Tests for the new pricing architecture.

Covers:
- Bundled snapshot loading (cost_engine.BUNDLED_PRICING)
- 4-level resolution precedence in pricing_config.load_pricing_with_source
- Staleness logic (snapshot_age_days)
- CostAnnotatingProcessor new span attributes
- CLI pricing subcommand (status, clear)
- Back-compat: AGENT_DASHBOARD_PRICING_JSON still works
- Back-compat: DEFAULT_PRICING alias still importable
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# cost_engine
# ---------------------------------------------------------------------------

class TestCostEngine:
    def test_bundled_pricing_loaded(self):
        from traccia.processors.cost_engine import BUNDLED_PRICING, BUNDLED_PRICING_GENERATED_AT
        # Snapshot must contain popular models
        assert isinstance(BUNDLED_PRICING, dict)
        assert len(BUNDLED_PRICING) > 10, "Expected many models from LiteLLM snapshot"
        assert BUNDLED_PRICING_GENERATED_AT != "unknown", "generated_at should be set"

    def test_default_pricing_alias(self):
        """DEFAULT_PRICING must remain importable as a back-compat alias."""
        from traccia.processors.cost_engine import DEFAULT_PRICING, BUNDLED_PRICING
        assert DEFAULT_PRICING is BUNDLED_PRICING

    def test_compute_cost_exact_match(self):
        from traccia.processors.cost_engine import compute_cost
        table = {"gpt-4": {"prompt": 0.03, "completion": 0.06}}
        cost = compute_cost("gpt-4", 1000, 500, pricing_table=table)
        assert cost == pytest.approx(0.03 + 0.03, rel=1e-5)

    def test_compute_cost_prefix_match(self):
        from traccia.processors.cost_engine import compute_cost
        table = {"gpt-4o": {"prompt": 0.005, "completion": 0.015}}
        cost = compute_cost("gpt-4o-2024-08-06", 1000, 1000, pricing_table=table)
        assert cost is not None

    def test_compute_cost_unknown_model_returns_none(self):
        from traccia.processors.cost_engine import compute_cost
        cost = compute_cost("definitely-not-a-model", 100, 100, pricing_table={})
        assert cost is None

    def test_no_prefix_guess(self):
        """gpt-4o-mini is a different model from gpt-4 and gpt-4o, so it gets no price."""
        from traccia.processors.cost_engine import _lookup_price
        table = {"gpt-4": {"prompt": 0.03, "completion": 0.06},
                 "gpt-4o": {"prompt": 0.005, "completion": 0.015}}
        assert _lookup_price("gpt-4o-mini", table) is None

    def test_provider_prefixed_grok_matches_short_model(self):
        from traccia.processors.cost_engine import _lookup_price
        table = {
            "xai/grok-4.7": {"prompt": 0.002, "completion": 0.01},
            "openrouter/x-ai/grok-4.7": {"prompt": 9.0, "completion": 9.0},
            "grok-4": {"prompt": 0.001, "completion": 0.001},
        }
        key, _ = _lookup_price("grok-4.7", table)
        assert key == "xai/grok-4.7"


# ---------------------------------------------------------------------------
# pricing_config — resolution order
# ---------------------------------------------------------------------------

class TestPricingConfigResolution:
    def test_bundled_is_default(self, tmp_path, monkeypatch):
        monkeypatch.delenv("TRACCIA_PRICING_OVERRIDE_JSON", raising=False)
        monkeypatch.delenv("AGENT_DASHBOARD_PRICING_JSON", raising=False)
        monkeypatch.setenv("TRACCIA_PRICING_CACHE_PATH", str(tmp_path / "no_cache.json"))

        from traccia.pricing_config import load_pricing_with_source
        _, source, generated_at = load_pricing_with_source()
        assert source == "bundled"
        assert generated_at != "unknown"

    def test_local_cache_beats_bundled(self, tmp_path, monkeypatch):
        cache_file = tmp_path / "pricing.json"
        snapshot = {
            "generated_at": "2026-01-01T00:00:00Z",
            "source": "litellm",
            "models": {"test-model": {"prompt": 9.9, "completion": 9.9}},
        }
        cache_file.write_text(json.dumps(snapshot))
        monkeypatch.setenv("TRACCIA_PRICING_CACHE_PATH", str(cache_file))
        monkeypatch.delenv("TRACCIA_PRICING_OVERRIDE_JSON", raising=False)
        monkeypatch.delenv("AGENT_DASHBOARD_PRICING_JSON", raising=False)

        from traccia import pricing_config
        import importlib; importlib.reload(pricing_config)
        _, source, generated_at = pricing_config.load_pricing_with_source()
        assert source == "local_cache"
        assert generated_at == "2026-01-01T00:00:00Z"

    def test_env_override_beats_cache(self, tmp_path, monkeypatch):
        cache_file = tmp_path / "pricing.json"
        cache_file.write_text(json.dumps({
            "generated_at": "2026-01-01T00:00:00Z",
            "source": "litellm",
            "models": {"base-model": {"prompt": 1.0, "completion": 1.0}},
        }))
        monkeypatch.setenv("TRACCIA_PRICING_CACHE_PATH", str(cache_file))
        env_pricing = json.dumps({"env-model": {"prompt": 7.7, "completion": 7.7}})
        monkeypatch.setenv("TRACCIA_PRICING_OVERRIDE_JSON", env_pricing)

        from traccia import pricing_config
        import importlib; importlib.reload(pricing_config)
        table, source, _ = pricing_config.load_pricing_with_source()
        assert source == "env"
        assert "env-model" in table

    def test_programmatic_override_beats_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv(
            "TRACCIA_PRICING_OVERRIDE_JSON",
            json.dumps({"env-model": {"prompt": 7.7, "completion": 7.7}}),
        )
        monkeypatch.setenv("TRACCIA_PRICING_CACHE_PATH", str(tmp_path / "no_cache.json"))

        from traccia import pricing_config
        import importlib; importlib.reload(pricing_config)
        override = {"override-model": {"prompt": 99.0, "completion": 99.0}}
        table, source, _ = pricing_config.load_pricing_with_source(override=override)
        assert source == "override"
        assert "override-model" in table

    def test_deprecated_env_var_alias(self, tmp_path, monkeypatch, caplog):
        monkeypatch.delenv("TRACCIA_PRICING_OVERRIDE_JSON", raising=False)
        monkeypatch.setenv("TRACCIA_PRICING_CACHE_PATH", str(tmp_path / "no_cache.json"))
        env_pricing = json.dumps({"old-env-model": {"prompt": 5.0, "completion": 5.0}})
        monkeypatch.setenv("AGENT_DASHBOARD_PRICING_JSON", env_pricing)

        import logging
        with caplog.at_level(logging.WARNING, logger="traccia.pricing_config"):
            from traccia import pricing_config
            import importlib; importlib.reload(pricing_config)
            table, source, _ = pricing_config.load_pricing_with_source()

        assert source == "env"
        assert "old-env-model" in table
        assert any("deprecated" in r.message.lower() for r in caplog.records)


# ---------------------------------------------------------------------------
# snapshot_age_days
# ---------------------------------------------------------------------------

class TestSnapshotAge:
    def test_recent_snapshot(self):
        from traccia.pricing_config import snapshot_age_days
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        age = snapshot_age_days(ts)
        assert age is not None
        assert age < 1

    def test_old_snapshot(self):
        from traccia.pricing_config import snapshot_age_days
        old = (datetime.now(timezone.utc) - timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%SZ")
        age = snapshot_age_days(old)
        assert age is not None
        assert age > 44

    def test_unknown_returns_none(self):
        from traccia.pricing_config import snapshot_age_days
        assert snapshot_age_days("unknown") is None
        assert snapshot_age_days("") is None


# ---------------------------------------------------------------------------
# CostAnnotatingProcessor — new span attributes
# ---------------------------------------------------------------------------

class _FakeSpan:
    def __init__(self, attrs: dict):
        self.attributes = dict(attrs)
        self._set: dict = {}

    def set_attribute(self, key: str, value) -> None:
        self.attributes[key] = value
        self._set[key] = value


class TestCostAnnotatingProcessor:
    def _make_processor(self, generated_at: str = "2026-01-01T00:00:00Z"):
        from traccia.processors.cost_processor import CostAnnotatingProcessor
        table = {"gpt-4o": {"prompt": 0.005, "completion": 0.015}}
        return CostAnnotatingProcessor(
            pricing_table=table,
            pricing_source="local_cache",
            pricing_generated_at=generated_at,
        )

    def test_cost_is_set(self):
        proc = self._make_processor()
        span = _FakeSpan({
            "llm.model": "gpt-4o",
            "llm.usage.prompt_tokens": 1000,
            "llm.usage.completion_tokens": 500,
        })
        proc.on_end(span)
        assert "llm.cost.usd" in span.attributes

    def test_new_pricing_attributes_set(self):
        proc = self._make_processor()
        span = _FakeSpan({
            "llic.model": "gpt-4o",
            "llm.model": "gpt-4o",
            "llm.usage.prompt_tokens": 1000,
            "llm.usage.completion_tokens": 500,
        })
        proc.on_end(span)
        assert "llm.pricing.generated_at" in span.attributes
        assert "llm.pricing.age_days" in span.attributes
        assert "llm.pricing.snapshot_version" in span.attributes
        assert "llm.pricing.source" in span.attributes
        assert span.attributes["llm.pricing.source"] == "local_cache"

    def test_match_attributes_set(self):
        proc = self._make_processor()
        span = _FakeSpan({
            "llm.model": "gpt-4o-2099-01-01",
            "llm.usage.prompt_tokens": 1000,
            "llm.usage.completion_tokens": 500,
        })
        proc.on_end(span)
        assert span.attributes["llm.pricing.model_key"] == "gpt-4o"
        assert span.attributes["llm.pricing.match_kind"] == "base"

    def test_vendor_selects_provider_price(self):
        from traccia.processors.cost_processor import CostAnnotatingProcessor
        table = {
            "together_ai/openai/gpt-oss-120b": {"prompt": 1.0, "completion": 1.0, "_provider": "together_ai"},
            "groq/openai/gpt-oss-120b": {"prompt": 0.1, "completion": 0.1, "_provider": "groq"},
        }
        proc = CostAnnotatingProcessor(pricing_table=table)
        span = _FakeSpan({
            "llm.vendor": "groq",
            "llm.model": "openai/gpt-oss-120b",
            "llm.usage.prompt_tokens": 1000,
            "llm.usage.completion_tokens": 1000,
        })
        proc.on_end(span)
        assert span.attributes["llm.cost.usd"] == pytest.approx(0.2)
        assert span.attributes["llm.pricing.model_key"] == "groq/openai/gpt-oss-120b"
        assert span.attributes["llm.pricing.provider"] == "groq"

    def test_llm_usage_source_set_and_alias(self):
        proc = self._make_processor()
        span = _FakeSpan({
            "llm.model": "gpt-4o",
            "llm.usage.prompt_tokens": 100,
            "llm.usage.completion_tokens": 50,
            "llm.usage.source": "openai",
        })
        proc.on_end(span)
        # Both new name and old alias must be set
        assert span.attributes.get("llm.usage.source") == "openai"
        assert span.attributes.get("llm.cost.source") == "openai"

    def test_no_double_computation_if_cost_already_set(self):
        proc = self._make_processor()
        span = _FakeSpan({
            "llm.model": "gpt-4o",
            "llm.usage.prompt_tokens": 1000,
            "llm.usage.completion_tokens": 500,
            "llm.cost.usd": 0.99,
        })
        proc.on_end(span)
        # Must not overwrite
        assert span.attributes["llm.cost.usd"] == 0.99

    def test_skips_non_llm_span_type(self):
        proc = self._make_processor()
        span = _FakeSpan({
            "span.type": "span",
            "llm.model": "gpt-4o",
            "llm.usage.prompt_tokens": 1000,
            "llm.usage.completion_tokens": 500,
        })
        proc.on_end(span)
        assert "llm.cost.usd" not in span.attributes

    def test_does_not_skip_llm_span_type_lowercase(self):
        proc = self._make_processor()
        span = _FakeSpan({
            "span.type": "llm",
            "llm.model": "gpt-4o",
            "llm.usage.prompt_tokens": 1000,
            "llm.usage.completion_tokens": 500,
        })
        proc.on_end(span)
        assert "llm.cost.usd" in span.attributes

    def test_does_not_skip_llm_span_type_uppercase(self):
        proc = self._make_processor()
        span = _FakeSpan({
            "span.type": "LLM",
            "llm.model": "gpt-4o",
            "llm.usage.prompt_tokens": 1000,
            "llm.usage.completion_tokens": 500,
        })
        proc.on_end(span)
        assert "llm.cost.usd" in span.attributes

    def test_annotates_span_without_span_type(self):
        proc = self._make_processor()
        span = _FakeSpan({
            "llm.model": "gpt-4o",
            "llm.usage.prompt_tokens": 1000,
            "llm.usage.completion_tokens": 500,
        })
        proc.on_end(span)
        assert "llm.cost.usd" in span.attributes

    def test_update_pricing_table_refreshes_age(self):
        proc = self._make_processor()
        new_table = {"claude-3-opus": {"prompt": 0.015, "completion": 0.075}}
        new_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        proc.update_pricing_table(new_table, pricing_source="platform", pricing_generated_at=new_ts)
        assert proc.pricing_source == "platform"
        assert proc.pricing_generated_at == new_ts

    def test_staleness_warning_fires_once(self, caplog):
        import logging
        from traccia.processors import cost_processor as cp_module

        # Reset the global guard so we can test it cleanly
        cp_module._staleness_warned.clear()

        old_ts = (datetime.now(timezone.utc) - timedelta(days=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
        proc = self._make_processor(generated_at=old_ts)

        with caplog.at_level(logging.WARNING, logger="traccia.processors.cost_processor"):
            for _ in range(3):
                span = _FakeSpan({
                    "llm.model": "gpt-4o",
                    "llm.usage.prompt_tokens": 100,
                    "llm.usage.completion_tokens": 50,
                })
                proc.on_end(span)

        warnings = [r for r in caplog.records if "pricing snapshot" in r.message.lower()]
        assert len(warnings) == 1, "Staleness warning should fire exactly once"
        cp_module._staleness_warned.clear()  # restore


class TestSourceRefAttribute:
    def test_span_records_litellm_commit(self):
        from traccia.processors.cost_processor import CostAnnotatingProcessor
        proc = CostAnnotatingProcessor({"gpt-4o": {"prompt": 0.005, "completion": 0.015}},
                                       pricing_source_ref="a" * 40)
        span = _FakeSpan({"llm.model": "gpt-4o", "llm.usage.prompt_tokens": 1, "llm.usage.completion_tokens": 1})
        proc.on_end(span)
        assert span.attributes["llm.pricing.source_ref"] == "a" * 40

    def test_update_to_unknown_commit_clears_it(self):
        from traccia.processors.cost_processor import CostAnnotatingProcessor
        proc = CostAnnotatingProcessor({}, pricing_source_ref="a" * 40)
        proc.update_pricing_table({}, pricing_source_ref=None)
        assert proc.pricing_source_ref is None
        proc.update_pricing_table({})  # omitted: unchanged
        assert proc.pricing_source_ref is None

    def test_bundled_snapshot_has_litellm_commit(self, tmp_path, monkeypatch):
        from traccia import pricing_config
        monkeypatch.setenv("TRACCIA_PRICING_CACHE_PATH", str(tmp_path / "none.json"))
        ref = pricing_config.active_source_ref()
        assert ref and len(ref) == 40


# ---------------------------------------------------------------------------
# check_snapshot and `traccia pricing refresh`
# ---------------------------------------------------------------------------

def _bundled_snapshot() -> dict:
    from traccia.processors.cost_engine import BUNDLED_PRICING
    return {"generated_at": "2026-11-01T00:00:00Z", "source_ref": "b" * 40,
            "models": {k: dict(v) for k, v in BUNDLED_PRICING.items()}}


class TestCheckSnapshot:
    def test_bundled_snapshot_passes(self):
        from traccia.pricing_normalizer import check_snapshot
        assert check_snapshot(_bundled_snapshot()["models"]) == []

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, True, "0.1", None])
    def test_rejects_invalid_prices(self, bad):
        from traccia.pricing_normalizer import check_snapshot
        models = _bundled_snapshot()["models"]
        models["gpt-4o"]["cached_prompt"] = bad
        problems = check_snapshot(models)
        assert any("not a finite number" in p for p in problems)
        # Invalid prices are rejected in non-strict mode (platform snapshots) too.
        assert check_snapshot(models, strict=False)

    def test_strict_checks(self):
        from traccia.pricing_normalizer import check_snapshot
        problems = check_snapshot({"x": {"prompt": 1.0, "completion": 1.0}}, previous=_bundled_snapshot()["models"])
        assert any("only 1 models" in p for p in problems)
        assert any("model count fell" in p for p in problems)
        assert any("gpt-4o is missing" in p for p in problems)
        assert check_snapshot({"x": {"prompt": 1.0}}, strict=False) == []
        assert check_snapshot({}) == ["no models"]


class _FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body

    def getcode(self):
        return 200

    def getheader(self, name):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestPricingRefresh:
    def _run(self, tmp_path, monkeypatch, responses):
        """Run `traccia pricing refresh --source upstream`; responses maps URL → body."""
        from types import SimpleNamespace
        from traccia import cli
        monkeypatch.setenv("TRACCIA_PRICING_CACHE_PATH", str(tmp_path / "pricing.json"))
        monkeypatch.chdir(tmp_path)

        def fake_urlopen(req, timeout=None):
            url = req.full_url if hasattr(req, "full_url") else req
            if url not in responses:
                raise OSError(f"unreachable: {url}")
            return _FakeResponse(responses[url])

        monkeypatch.setattr(cli.urllib.request, "urlopen", fake_urlopen)
        return cli._pricing_refresh(SimpleNamespace(source="upstream")), tmp_path / "pricing.json"

    def test_downloads_reviewed_snapshot(self, tmp_path, monkeypatch):
        from traccia import cli
        snap = _bundled_snapshot()
        code, cache = self._run(tmp_path, monkeypatch,
                                {cli.TRACCIA_PRICING_SNAPSHOT_URL: json.dumps(snap).encode()})
        assert code == 0
        saved = json.loads(cache.read_text())
        assert saved["source"] == "traccia-py"
        assert saved["source_ref"] == "b" * 40
        assert saved["generated_at"] == snap["generated_at"]
        assert saved["models"] == snap["models"]

    def test_rejects_snapshot_failing_checks(self, tmp_path, monkeypatch):
        from traccia import cli
        snap = _bundled_snapshot()
        snap["models"]["gpt-4o"]["prompt"] = -1
        code, cache = self._run(tmp_path, monkeypatch,
                                {cli.TRACCIA_PRICING_SNAPSHOT_URL: json.dumps(snap).encode()})
        assert code == 1
        assert not cache.exists()

    def test_rejects_nan_in_body(self, tmp_path, monkeypatch):
        from traccia import cli
        body = json.dumps(_bundled_snapshot()).replace('"prompt": 0.0025,', '"prompt": NaN,', 1)
        assert "NaN" in body
        code, cache = self._run(tmp_path, monkeypatch, {cli.TRACCIA_PRICING_SNAPSHOT_URL: body.encode()})
        assert code == 1
        assert not cache.exists()

    def test_invalid_platform_snapshot_falls_back(self, tmp_path, monkeypatch):
        from types import SimpleNamespace
        from traccia import cli
        monkeypatch.setenv("TRACCIA_API_URL", "https://platform.test")
        platform = {"generated_at": "x", "models": {"gpt-4o": {"prompt": float("nan")}}}
        responses = {
            "https://platform.test/v1/pricing/latest": json.dumps(platform).encode(),
            cli.TRACCIA_PRICING_SNAPSHOT_URL: json.dumps(_bundled_snapshot()).encode(),
        }
        self._run(tmp_path, monkeypatch, responses)  # installs the fakes
        assert cli._pricing_refresh(SimpleNamespace(source=None)) == 0
        assert json.loads((tmp_path / "pricing.json").read_text())["source"] == "traccia-py"


# ---------------------------------------------------------------------------
# Platform normalizer
# ---------------------------------------------------------------------------

class TestNormalizer:
    def test_basic_normalization(self):
        from traccia.pricing_normalizer import normalize
        raw = {
            "gpt-4": {
                "input_cost_per_token": 0.00003,
                "output_cost_per_token": 0.00006,
                "litellm_provider": "openai",
                "mode": "chat",
            }
        }
        result = normalize(raw)
        assert "gpt-4" in result
        entry = result["gpt-4"]
        assert abs(entry["prompt"] - 0.03) < 1e-6
        assert abs(entry["completion"] - 0.06) < 1e-6
        assert entry["_provider"] == "openai"

    def test_skips_entries_without_cost(self):
        from traccia.pricing_normalizer import normalize
        raw = {"no-cost-model": {"max_tokens": 4096}}
        result = normalize(raw)
        assert "no-cost-model" not in result

    def test_optional_fields(self):
        from traccia.pricing_normalizer import normalize
        raw = {
            "claude-3": {
                "input_cost_per_token": 0.000003,
                "output_cost_per_token": 0.000015,
                "cache_creation_input_token_cost": 0.00000375,
                "cache_read_input_token_cost": 0.0000003,
                "max_input_tokens": 200000,
                "max_output_tokens": 8192,
            }
        }
        result = normalize(raw)
        entry = result["claude-3"]
        assert "cache_write" in entry
        assert "cached_prompt" in entry
        assert entry["_max_output_tokens"] == 8192

    def test_diff_detects_changed_keys(self):
        from traccia.pricing_normalizer import diff_models
        prev = {"gpt-4": {"prompt": 0.03, "completion": 0.06}}
        curr = {"gpt-4": {"prompt": 0.04, "completion": 0.06}}  # prompt changed
        changed = diff_models(prev, curr)
        assert "gpt-4" in changed

    def test_diff_ignores_metadata(self):
        from traccia.pricing_normalizer import diff_models
        prev = {"gpt-4": {"prompt": 0.03, "completion": 0.06, "_provider": "openai"}}
        curr = {"gpt-4": {"prompt": 0.03, "completion": 0.06, "_provider": "azure"}}
        changed = diff_models(prev, curr)
        assert "gpt-4" not in changed

    def test_diff_catches_new_model(self):
        from traccia.pricing_normalizer import diff_models
        prev = {}
        curr = {"new-model": {"prompt": 0.01, "completion": 0.02}}
        changed = diff_models(prev, curr)
        assert "new-model" in changed


# ---------------------------------------------------------------------------
# CostResolver — shared singleton and trace/metrics parity
# ---------------------------------------------------------------------------

class TestCostResolver:
    def test_resolver_created_with_default_pricing(self, tmp_path, monkeypatch):
        """get_resolver() returns a resolver with a non-empty pricing table."""
        # Reset singleton for isolation
        import traccia.cost_resolver as cr
        cr._resolver = None
        monkeypatch.setenv("TRACCIA_PRICING_CACHE_PATH", str(tmp_path / "no_cache.json"))
        monkeypatch.delenv("TRACCIA_PRICING_OVERRIDE_JSON", raising=False)
        monkeypatch.delenv("AGENT_DASHBOARD_PRICING_JSON", raising=False)

        resolver = cr.get_resolver()
        assert isinstance(resolver.pricing_table, dict)
        assert len(resolver.pricing_table) > 0

    def test_resolver_compute_returns_cost(self):
        """compute() returns a float for known models."""
        from traccia.cost_resolver import CostResolver
        table = {"gpt-4o": {"prompt": 0.005, "completion": 0.015}}
        resolver = CostResolver(table, "test", "2026-01-01T00:00:00Z")
        cost = resolver.compute("gpt-4o", 1000, 500)
        assert cost is not None
        assert cost == pytest.approx(0.005 + 0.0075, rel=1e-5)

    def test_set_resolver_replaces_singleton(self):
        """set_resolver() updates the process-level resolver."""
        import traccia.cost_resolver as cr
        from traccia.cost_resolver import CostResolver, set_resolver, get_resolver
        override_table = {"my-custom-model": {"prompt": 99.0, "completion": 99.0}}
        custom_resolver = CostResolver(override_table, "override", "2026-01-01T00:00:00Z")
        set_resolver(custom_resolver)
        assert get_resolver() is custom_resolver
        assert get_resolver().compute("my-custom-model", 1, 1) is not None
        # Reset
        cr._resolver = None

    def test_resolver_update_changes_table(self):
        """update() replaces the table atomically."""
        from traccia.cost_resolver import CostResolver
        r = CostResolver({"model-a": {"prompt": 1.0, "completion": 1.0}}, "bundled", "2026-01-01T00:00:00Z")
        assert r.compute("model-a", 1000, 0) is not None
        assert r.compute("model-b", 1000, 0) is None

        r.update({"model-b": {"prompt": 2.0, "completion": 2.0}}, "updated", "2026-06-01T00:00:00Z")
        assert r.compute("model-a", 1000, 0) is None
        assert r.compute("model-b", 1000, 0) is not None

    def test_pricing_override_via_set_resolver_is_reflected(self):
        """
        Simulates what start_tracing(pricing_override=...) does:
        set_resolver() is called with the override table, and both
        the span path (CostAnnotatingProcessor) and the metrics path
        (openai agents recorder) read the same resolver.

        This is the trace/metrics parity test.
        """
        import traccia.cost_resolver as cr
        from traccia.cost_resolver import CostResolver, set_resolver, get_resolver

        override = {"custom-llm": {"prompt": 42.0, "completion": 84.0}}
        set_resolver(CostResolver(override, "override", "2026-01-01T00:00:00Z"))

        resolver = get_resolver()
        # Span path: compute cost
        span_cost = resolver.compute("custom-llm", 1, 1)  # 0.042 + 0.084
        assert span_cost is not None

        # Metrics path: same call
        metric_cost = resolver.compute("custom-llm", 1, 1)
        assert span_cost == metric_cost, "Span and metric costs diverged"

        # Reset
        cr._resolver = None

    def test_resolver_thread_safety(self):
        """Concurrent reads and updates should not raise."""
        from traccia.cost_resolver import CostResolver
        import threading, time

        r = CostResolver({"model": {"prompt": 1.0, "completion": 1.0}}, "bundled", "x")
        errors = []

        def reader():
            for _ in range(100):
                try:
                    r.compute("model", 10, 10)
                except Exception as e:
                    errors.append(e)

        def writer():
            for i in range(10):
                try:
                    r.update({"model": {"prompt": float(i), "completion": float(i)}})
                except Exception as e:
                    errors.append(e)

        threads = [threading.Thread(target=reader) for _ in range(4)] + [threading.Thread(target=writer)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == [], f"Thread safety errors: {errors}"


# ---------------------------------------------------------------------------
# Strict vendors: a Groq call is priced only from Groq's own entries
# ---------------------------------------------------------------------------

GROQ_TABLE = {
    "ovhcloud/Qwen3-32B": {"prompt": 0.00008, "completion": 0.00023, "_provider": "ovhcloud"},
    "groq/qwen/qwen3-32b": {"prompt": 0.00029, "completion": 0.00059, "_provider": "groq"},
    "groq/openai/gpt-oss-120b": {"prompt": 0.00015, "completion": 0.0006, "cached_prompt": 0.000075, "_provider": "groq"},
    "groq/openai/gpt-oss-120b-2025-08-05": {"prompt": 0.0001, "completion": 0.0005, "_provider": "groq"},
    "fireworks_ai/accounts/fireworks/models/gemma2-9b-it": {"prompt": 0.0002, "completion": 0.0002, "_provider": "fireworks_ai"},
    "kimi-k2": {"prompt": 0.001, "completion": 0.003, "_provider": "groq"},
}


class TestStrictVendorPricing:
    def test_groq_model_is_priced_at_the_groq_key(self):
        from traccia.processors.cost_engine import compute_cost, match_pricing_model_key

        assert match_pricing_model_key("qwen/qwen3-32b", GROQ_TABLE, "groq") == "groq/qwen/qwen3-32b"
        assert compute_cost("qwen/qwen3-32b", 1000, 1000, GROQ_TABLE, vendor="groq") == pytest.approx(0.00088)

    def test_groq_model_never_takes_another_providers_price(self):
        from traccia.processors.cost_engine import match_pricing_model_key

        assert match_pricing_model_key("gemma2-9b-it", GROQ_TABLE) is not None
        assert match_pricing_model_key("gemma2-9b-it", GROQ_TABLE, "groq") is None

    def test_entry_provider_counts_without_a_key_prefix(self):
        from traccia.processors.cost_engine import match_pricing_model_key

        assert match_pricing_model_key("kimi-k2", GROQ_TABLE, "GROQ") == "kimi-k2"

    def test_base_name_drops_a_date_and_the_exact_dated_key_wins(self):
        from traccia.processors.cost_engine import match_pricing_model_key

        assert match_pricing_model_key("openai/gpt-oss-120b-20250101", GROQ_TABLE, "groq") == "groq/openai/gpt-oss-120b"
        assert (
            match_pricing_model_key("openai/gpt-oss-120b-2025-08-05", GROQ_TABLE, "groq")
            == "groq/openai/gpt-oss-120b-2025-08-05"
        )

    def test_no_name_prefix_match(self):
        from traccia.processors.cost_engine import match_pricing_model_key

        assert match_pricing_model_key("kimi-k2-instruct-0905", GROQ_TABLE, "groq") is None
        assert match_pricing_model_key("openai/gpt-oss-120b-long", GROQ_TABLE, "groq") is None

    def test_other_vendors_are_not_strict(self):
        from traccia.processors.cost_engine import match_pricing_model_key

        assert match_pricing_model_key("kimi-k2", GROQ_TABLE, "openai") == "kimi-k2"
        assert match_pricing_model_key("gemma2-9b-it", GROQ_TABLE, "openai") is not None

    def test_cost_processor_uses_the_span_vendor(self):
        from traccia.processors.cost_processor import CostAnnotatingProcessor

        span = MagicMock()
        span.attributes = {
            "llm.vendor": "groq",
            "llm.model": "openai/gpt-oss-120b",
            "llm.usage.prompt_tokens": 200,
            "llm.usage.cache_read_tokens": 800,
            "llm.usage.completion_tokens": 0,
        }
        span.set_attribute.side_effect = lambda k, v: span.attributes.__setitem__(k, v)
        CostAnnotatingProcessor(pricing_table=GROQ_TABLE).on_end(span)
        assert span.attributes["llm.cost.usd"] == pytest.approx(0.00003 + 0.00006)
        assert span.attributes["llm.pricing.model_key"] == "groq/openai/gpt-oss-120b"

    def test_cost_processor_leaves_an_unpriced_groq_span(self):
        from traccia.processors.cost_processor import CostAnnotatingProcessor

        span = MagicMock()
        span.attributes = {
            "llm.vendor": "groq",
            "llm.model": "gemma2-9b-it",
            "llm.usage.prompt_tokens": 100,
            "llm.usage.completion_tokens": 50,
        }
        span.set_attribute.side_effect = lambda k, v: span.attributes.__setitem__(k, v)
        CostAnnotatingProcessor(pricing_table=GROQ_TABLE).on_end(span)
        assert "llm.cost.usd" not in span.attributes


# ---------------------------------------------------------------------------
# An explicit override wins over a strict vendor's bundled entry
# ---------------------------------------------------------------------------

LLAMA = "llama-3.3-70b-versatile"
LLAMA_OVERRIDE = {LLAMA: {"prompt": 1.0, "completion": 2.0}}  # $3.00 for 1K in + 1K out


class TestOverridesWinForStrictVendors:
    def test_programmatic_override_prices_a_groq_call(self, monkeypatch):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_engine import compute_cost, match_pricing_model_key

        monkeypatch.delenv("TRACCIA_PRICING_OVERRIDE_JSON", raising=False)
        monkeypatch.delenv("AGENT_DASHBOARD_PRICING_JSON", raising=False)
        table, source, _ = load_pricing_with_source(LLAMA_OVERRIDE)
        assert source == "override"
        assert match_pricing_model_key(LLAMA, table, "groq") == LLAMA
        assert compute_cost(LLAMA, 1000, 1000, table, vendor="groq") == pytest.approx(3.0)
        # Groq's own name for the model is the same model.
        assert compute_cost(f"groq/{LLAMA}", 1000, 1000, table, vendor="groq") == pytest.approx(3.0)

    def test_env_override_prices_a_groq_call(self, monkeypatch):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_engine import compute_cost

        monkeypatch.setenv("TRACCIA_PRICING_OVERRIDE_JSON", json.dumps(LLAMA_OVERRIDE))
        table, source, _ = load_pricing_with_source()
        assert source == "env"
        assert compute_cost(LLAMA, 1000, 1000, table, vendor="groq") == pytest.approx(3.0)

    def test_without_an_override_groq_keeps_its_bundled_price(self, monkeypatch):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_engine import compute_cost

        monkeypatch.delenv("TRACCIA_PRICING_OVERRIDE_JSON", raising=False)
        monkeypatch.delenv("AGENT_DASHBOARD_PRICING_JSON", raising=False)
        table, _, _ = load_pricing_with_source()
        assert compute_cost(LLAMA, 1000, 1000, table, vendor="groq") == pytest.approx(0.00138)

    def test_an_override_for_another_model_does_not_leak_into_groq(self, monkeypatch):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_engine import match_pricing_model_key

        monkeypatch.delenv("TRACCIA_PRICING_OVERRIDE_JSON", raising=False)
        monkeypatch.delenv("AGENT_DASHBOARD_PRICING_JSON", raising=False)
        table, _, _ = load_pricing_with_source({"gemma2-9b-it": {"prompt": 1.0, "completion": 1.0}})
        # An explicit override is the user's price for that model name, whoever serves it.
        assert match_pricing_model_key("gemma2-9b-it", table, "groq") == "gemma2-9b-it"
        assert match_pricing_model_key(LLAMA, table, "groq") == f"groq/{LLAMA}"

    def test_an_override_for_another_provider_does_not_price_a_groq_call(self, monkeypatch):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_engine import compute_cost, match_pricing_model_key

        monkeypatch.delenv("TRACCIA_PRICING_OVERRIDE_JSON", raising=False)
        monkeypatch.delenv("AGENT_DASHBOARD_PRICING_JSON", raising=False)
        other = {"prompt": 0.01, "completion": 0.01, "_provider": "together_ai"}
        table, _, _ = load_pricing_with_source({f"together_ai/{LLAMA}": other})
        assert match_pricing_model_key(LLAMA, table, "groq") == f"groq/{LLAMA}"
        assert compute_cost(LLAMA, 1000, 1000, table, vendor="groq") == pytest.approx(0.00138)
        # An override that names Groq, or names no provider, is used.
        table, _, _ = load_pricing_with_source({LLAMA: {"prompt": 1.0, "completion": 2.0, "_provider": "groq"}})
        assert compute_cost(LLAMA, 1000, 1000, table, vendor="groq") == pytest.approx(3.0)

    @pytest.mark.parametrize(
        "model, override_key, used",
        [
            (LLAMA, LLAMA, True),
            (LLAMA, f"groq/{LLAMA}", True),
            (LLAMA, f"together_ai/{LLAMA}", False),  # the provider is only in the key
            ("openai/gpt-oss-120b", "openai/gpt-oss-120b", True),  # "openai" is the model's org
            ("openai/gpt-oss-120b", "gpt-oss-120b", True),
            ("openai/gpt-oss-120b", "groq/openai/gpt-oss-120b", True),
            ("openai/gpt-oss-120b", "together_ai/openai/gpt-oss-120b", False),
        ],
    )
    def test_an_override_key_path_naming_another_provider_is_skipped(self, monkeypatch, model, override_key, used):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_engine import match_pricing_model_key

        monkeypatch.delenv("TRACCIA_PRICING_OVERRIDE_JSON", raising=False)
        monkeypatch.delenv("AGENT_DASHBOARD_PRICING_JSON", raising=False)
        table, _, _ = load_pricing_with_source({override_key: {"prompt": 1.0, "completion": 1.0}})
        assert (match_pricing_model_key(model, table, "groq") == override_key) is used
# An explicit override wins over the vendor's bundled entries
# ---------------------------------------------------------------------------

GPT4O_OVERRIDE = {"gpt-4o": {"prompt": 1.0, "completion": 2.0}}  # $3.00 for 1K in + 1K out


@pytest.fixture
def no_env_override(monkeypatch):
    monkeypatch.delenv("TRACCIA_PRICING_OVERRIDE_JSON", raising=False)
    monkeypatch.delenv("AGENT_DASHBOARD_PRICING_JSON", raising=False)


class TestOverridesWinOverVendorMatching:
    def test_programmatic_override_prices_an_openai_call(self, no_env_override):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_engine import compute_cost, match_pricing_model_key

        table, source, _ = load_pricing_with_source(GPT4O_OVERRIDE)
        assert source == "override"
        assert match_pricing_model_key("gpt-4o", table, "openai") == "gpt-4o"
        assert compute_cost("gpt-4o", 1000, 1000, table, vendor="openai") == pytest.approx(3.0)

    def test_env_override_prices_an_openai_call(self, monkeypatch):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_engine import compute_cost

        monkeypatch.setenv("TRACCIA_PRICING_OVERRIDE_JSON", json.dumps(GPT4O_OVERRIDE))
        table, source, _ = load_pricing_with_source()
        assert source == "env"
        assert compute_cost("gpt-4o", 1000, 1000, table, vendor="openai") == pytest.approx(3.0)

    def test_override_prices_a_groq_call(self, no_env_override):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_engine import compute_cost

        table, _, _ = load_pricing_with_source({"llama-3.3-70b-versatile": {"prompt": 1.0, "completion": 2.0}})
        assert compute_cost("llama-3.3-70b-versatile", 1000, 1000, table, vendor="groq") == pytest.approx(3.0)

    def test_override_for_the_vendors_alias_family_is_used(self, no_env_override):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_engine import compute_cost

        override = {"gemini/gemini-2.0-flash-001": {"prompt": 1.0, "completion": 2.0}}
        table, _, _ = load_pricing_with_source(override)
        assert compute_cost("models/gemini-2.0-flash-001", 1000, 1000, table, vendor="google_gemini") == pytest.approx(3.0)

    def test_without_an_override_the_vendor_price_is_unchanged(self, no_env_override):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_engine import compute_cost

        table, _, _ = load_pricing_with_source()
        assert compute_cost("gpt-4o", 1000, 1000, table, vendor="openai") == pytest.approx(
            compute_cost("gpt-4o", 1000, 1000, None, vendor="openai")
        )
        assert compute_cost("gpt-4o", 1000, 1000, table, vendor="openai") != pytest.approx(3.0)

    def test_override_naming_another_provider_is_skipped(self, no_env_override):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_engine import compute_cost

        bundled = compute_cost("llama-3.3-70b-versatile", 1000, 1000, None, vendor="groq")
        other = {"prompt": 1.0, "completion": 2.0, "_provider": "together_ai"}
        table, _, _ = load_pricing_with_source({"llama-3.3-70b-versatile": other})
        assert compute_cost("llama-3.3-70b-versatile", 1000, 1000, table, vendor="groq") == pytest.approx(bundled)

    @pytest.mark.parametrize(
        "model, vendor, override_key, used",
        [
            ("llama-3.3-70b-versatile", "groq", "llama-3.3-70b-versatile", True),
            ("llama-3.3-70b-versatile", "groq", "groq/llama-3.3-70b-versatile", True),
            ("llama-3.3-70b-versatile", "groq", "together_ai/llama-3.3-70b-versatile", False),
            ("openai/gpt-oss-120b", "groq", "openai/gpt-oss-120b", True),  # "openai" is the model's org
            ("openai/gpt-oss-120b", "groq", "gpt-oss-120b", True),
            ("openai/gpt-oss-120b", "groq", "groq/openai/gpt-oss-120b", True),
            ("openai/gpt-oss-120b", "groq", "together_ai/openai/gpt-oss-120b", False),
            ("gpt-4o", "openai", "azure/gpt-4o", False),
            ("gpt-4o", "azure_openai", "azure/gpt-4o", True),
        ],
    )
    def test_override_key_path(self, no_env_override, model, vendor, override_key, used):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_engine import match_pricing_model_key

        table, _, _ = load_pricing_with_source({override_key: {"prompt": 1.0, "completion": 1.0}})
        assert (match_pricing_model_key(model, table, vendor) == override_key) is used

    def test_cost_processor_records_the_override(self, no_env_override):
        from traccia.pricing_config import load_pricing_with_source
        from traccia.processors.cost_processor import CostAnnotatingProcessor

        table, _, _ = load_pricing_with_source(GPT4O_OVERRIDE)
        span = MagicMock()
        span.attributes = {
            "llm.vendor": "openai",
            "llm.model": "gpt-4o",
            "llm.usage.prompt_tokens": 1000,
            "llm.usage.completion_tokens": 1000,
        }
        span.set_attribute.side_effect = lambda k, v: span.attributes.__setitem__(k, v)
        CostAnnotatingProcessor(pricing_table=table, pricing_source="override").on_end(span)
        assert span.attributes["llm.cost.usd"] == pytest.approx(3.0)
        assert span.attributes["llm.pricing.model_key"] == "gpt-4o"


# ---------------------------------------------------------------------------
# Integration cost helpers price like the span: with the vendor, from the shared table
# ---------------------------------------------------------------------------


@pytest.fixture
def resolver_with_override(monkeypatch, no_env_override):
    """The shared resolver holding a table with a $3.00 gpt-4o and claude-sonnet-4-5 override."""
    import traccia.cost_resolver as cr
    from traccia.pricing_config import load_pricing_with_source

    override = {**GPT4O_OVERRIDE, "claude-sonnet-4-5": {"prompt": 1.0, "completion": 2.0}}
    table, source, generated_at = load_pricing_with_source(override)
    monkeypatch.setattr(cr, "_resolver", cr.CostResolver(table, source, generated_at))


class TestIntegrationCostHelpers:
    def test_gemini_cost_uses_the_gemini_api_rate(self, no_env_override):
        from traccia.instrumentation.gemini import _compute_cost
        from traccia.processors.cost_engine import compute_cost

        expected = compute_cost("gemini-2.0-flash-001", 1_000_000, 1_000_000, vendor="google_gemini")
        assert expected == pytest.approx(0.5)
        assert _compute_cost("gemini-2.0-flash-001", 1_000_000, 1_000_000) == pytest.approx(expected)

    def test_openai_cost_uses_the_shared_table_with_overrides(self, resolver_with_override):
        from traccia.instrumentation.openai import _compute_cost

        assert _compute_cost("gpt-4o", 1000, 1000) == pytest.approx(3.0)

    def test_anthropic_cost_uses_the_shared_table_with_overrides(self, resolver_with_override):
        from traccia.instrumentation.anthropic import _compute_cost

        assert _compute_cost("claude-sonnet-4-5", 1000, 1000) == pytest.approx(3.0)

    def test_agent_enricher_fallback_prices_with_the_span_vendor(self, resolver_with_override):
        from traccia.processors.agent_enricher import AgentEnrichmentProcessor

        span = MagicMock()
        span.attributes = {
            "agent.id": "agent-1",
            "llm.vendor": "openai",
            "llm.model": "gpt-4o",
            "llm.usage.prompt_tokens": 1000,
            "llm.usage.completion_tokens": 1000,
        }
        span.set_attribute.side_effect = lambda k, v: span.attributes.__setitem__(k, v)
        AgentEnrichmentProcessor().on_end(span)
        assert span.attributes["llm.cost.usd"] == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# TRC-285: span, metric and policy-settle costs agree under a pricing override
# ---------------------------------------------------------------------------


@pytest.fixture
def metrics_recorder(monkeypatch):
    """A mock metrics recorder that every integration gets from get_metrics_recorder()."""
    import traccia.metrics.recorder as recorder_mod

    recorder = MagicMock()
    monkeypatch.setattr(recorder_mod, "get_metrics_recorder", lambda: recorder)
    return recorder


def _recorded_cost(recorder) -> float:
    # The integrations swallow every error, so a missing call means the code never got there.
    assert recorder.record_cost.call_count == 1, "no cost metric was recorded"
    return recorder.record_cost.call_args.args[0]


class TestOneEffectivePricing:
    def test_openai_call_prices_span_metric_and_settle_alike(
        self, monkeypatch, no_env_override, metrics_recorder
    ):
        """The ticket's reproduction, through start_tracing(pricing_override=...)."""
        from types import SimpleNamespace

        pytest.importorskip("openai")
        from openai.resources.chat.completions import Completions

        import traccia
        import traccia.cost_resolver as cr
        import traccia.governance.pep as pep
        from traccia.auto import start_tracing, stop_tracing
        from traccia.instrumentation import openai as openai_instr
        from traccia.tracer.provider import TracerProvider

        def fake_create(self, *args, **kwargs):  # noqa: ARG001
            usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=1000, total_tokens=2000)
            return SimpleNamespace(model="gpt-4o", usage=usage, choices=[])

        settles = []
        monkeypatch.setattr(Completions, "create", fake_create)
        monkeypatch.setattr(openai_instr, "_patched", False)
        monkeypatch.setattr(cr, "_resolver", None)  # restored after the test
        monkeypatch.setattr(pep, "enforce_llm_call", lambda kwargs, vendor=None, api=None: {"effect": "allow"})
        monkeypatch.setattr(pep, "finish_llm_call", lambda decision, **kw: settles.append(kw))

        exported = []
        exporter = SimpleNamespace(export=lambda spans: exported.extend(spans) or True, shutdown=lambda: None)
        # A fresh provider and session: start_tracing() keeps a session an earlier test left
        # running, and on main a restart keeps the old cost processor too (fixed by TRC-298).
        stop_tracing()
        monkeypatch.setattr(traccia, "_global_tracer_provider", TracerProvider())
        start_tracing(
            exporter=exporter,
            enable_patching=False,
            load_env=False,
            pricing_override=GPT4O_OVERRIDE,
        )
        try:
            assert openai_instr.patch_openai()
            Completions.create(object(), model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
        finally:
            stop_tracing()

        (span,) = [s for s in exported if "llm.cost.usd" in s.attributes]
        assert span.attributes["llm.pricing.source"] == "override"
        assert span.attributes["llm.cost.usd"] == pytest.approx(3.0)
        assert _recorded_cost(metrics_recorder) == pytest.approx(3.0)
        (settle,) = settles
        assert settle["actual_usd"] == pytest.approx(3.0)

    def test_langchain_metric_cost_uses_the_override(self, resolver_with_override, metrics_recorder):
        pytest.importorskip("langchain_core")
        from uuid import uuid4

        from langchain_core.outputs import LLMResult

        from traccia.integrations.langchain.callback import TracciaCallbackHandler

        span = MagicMock()
        span.attributes = {"llm.vendor": "openai", "llm.model": "gpt-4o"}
        response = LLMResult(
            generations=[[]],
            llm_output={"token_usage": {"prompt_tokens": 1000, "completion_tokens": 1000}},
        )
        TracciaCallbackHandler()._record_langchain_llm_metrics(span, response, uuid4())

        assert _recorded_cost(metrics_recorder) == pytest.approx(3.0)

    def test_langchain_metric_cost_matches_the_span_for_its_vendor(
        self, monkeypatch, no_env_override, metrics_recorder
    ):
        """gemini-2.0-flash-001 is $0.50 at the Gemini API and $0.75 on Vertex: the vendor decides."""
        pytest.importorskip("langchain_core")
        from uuid import uuid4

        from langchain_core.outputs import LLMResult

        import traccia.cost_resolver as cr
        from traccia.integrations.langchain.callback import TracciaCallbackHandler
        from traccia.processors.cost_processor import CostAnnotatingProcessor

        monkeypatch.setattr(cr, "_resolver", None)  # the default table, restored after the test
        attributes = {
            "llm.vendor": "google_gemini",
            "llm.model": "gemini-2.0-flash-001",
            "llm.usage.prompt_tokens": 1_000_000,
            "llm.usage.completion_tokens": 1_000_000,
        }
        span = MagicMock()
        span.attributes = dict(attributes)
        span.set_attribute.side_effect = lambda k, v: span.attributes.__setitem__(k, v)
        CostAnnotatingProcessor(pricing_table=cr.get_resolver().pricing_table).on_end(span)

        response = LLMResult(
            generations=[[]],
            llm_output={"token_usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}},
        )
        TracciaCallbackHandler()._record_langchain_llm_metrics(span, response, uuid4())

        assert span.attributes["llm.cost.usd"] == pytest.approx(0.5)
        assert _recorded_cost(metrics_recorder) == pytest.approx(span.attributes["llm.cost.usd"])

    def test_crewai_metric_cost_uses_the_override(self, resolver_with_override, metrics_recorder):
        from types import SimpleNamespace

        from traccia.integrations.crewai.instrumentation import _create_llm_wrapper

        llm = SimpleNamespace(model="gpt-4o")
        tokens = SimpleNamespace(prompt_tokens=1000, completion_tokens=1000, total_tokens=2000)
        callback = SimpleNamespace(token_cost_process=tokens)
        call = _create_llm_wrapper(lambda self, *a, **kw: "answer", "crewai.llm.call")
        call(llm, [{"role": "user", "content": "hi"}], callbacks=[callback])

        assert _recorded_cost(metrics_recorder) == pytest.approx(3.0)
