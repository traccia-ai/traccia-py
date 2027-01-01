"""Custom redaction key fragments match attribute names case-insensitively."""

import json

import pytest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from traccia.processors.redaction_processor import (
    RedactionSpanProcessor,
    redact_attributes,
)
from traccia.tracer.provider import TracerProvider


@pytest.mark.parametrize("fragment", ["customerEmail", "customeremail"])
def test_custom_fragment_redacts_nested_attributes(fragment):
    fragments = [fragment]
    out = redact_attributes(
        {
            "customerEmail": "alice@example.com",
            "meta": {"CUSTOMEREMAIL": ["bob@example.com"]},
            "unrelated": "public@example.com",
        },
        extra_key_fragments=fragments,
    )
    assert out["customerEmail"] == "[REDACTED_EMAIL]"
    assert out["meta"]["CUSTOMEREMAIL"] == ["[REDACTED_EMAIL]"]
    assert out["unrelated"] == "public@example.com"
    assert fragments == [fragment]


@pytest.mark.parametrize("fragment", ["customerEmail", "customeremail"])
def test_custom_fragment_redacts_exported_attributes_and_events(fragment):
    provider = TracerProvider()
    provider.add_span_processor(RedactionSpanProcessor(extra_key_fragments=[fragment]))
    exporter = InMemorySpanExporter()
    provider._otel_provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")

    with tracer.start_as_current_span("op") as span:
        span.set_attribute("customerEmail", "alice@example.com")
        span.set_attribute("unrelated", "public@example.com")
        span.set_attribute(
            "guardrail.findings", json.dumps([{"customerEmail": "carol@example.com"}])
        )
        span.add_event("custom", {"customerEmail": "bob@example.com"})

    (exported,) = exporter.get_finished_spans()
    assert exported.attributes["customerEmail"] == "[REDACTED_EMAIL]"
    assert exported.attributes["unrelated"] == "public@example.com"
    findings = json.loads(exported.attributes["guardrail.findings"])
    assert findings == [{"customerEmail": "[REDACTED_EMAIL]"}]
    assert dict(exported.events[0].attributes)["customerEmail"] == "[REDACTED_EMAIL]"
