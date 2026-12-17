import hashlib

from traccia.governance import schema as G
from traccia.processors.governance_enrichment import GovernanceEnrichmentProcessor
from traccia.tracer.provider import TracerProvider


def test_integrity_hash_is_set_on_real_span():
    provider = TracerProvider()
    provider.add_span_processor(GovernanceEnrichmentProcessor())

    with provider.get_tracer("test").start_as_current_span("llm") as span:
        pass

    ctx = span.context
    payload = f"{ctx.trace_id}:{ctx.span_id}:inference"
    expected = hashlib.sha256(payload.encode()).hexdigest()
    assert span.attributes[G.INTEGRITY_HASH] == expected
