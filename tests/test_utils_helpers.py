"""Unit tests for traccia.utils.helpers."""

from __future__ import annotations


def test_current_span_and_context_resumes_pre_leak_context():
    import contextvars
    from opentelemetry import baggage, context
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import set_span_in_context

    from traccia.utils.helpers import (
        activate_span,
        current_span_and_context,
        deactivate_span,
    )

    tracer = TracerProvider().get_tracer("test")
    parent = tracer.start_span("parent", context=context.Context())
    leaked = tracer.start_span("leaked", context=context.Context())

    parent_token = context.attach(set_span_in_context(parent))
    activation = activate_span(leaked)
    baggage_token = None
    try:
        # Undoing the activation in a copied Context cannot reset the token there, so the
        # span stays current and is marked with the context to resume once it has ended.
        contextvars.Context().run(deactivate_span, activation)
        leaked.end()

        # Context values added after the leak are not part of the context to resume.
        baggage_token = context.attach(baggage.set_baggage("tenant", "acme"))

        span, parent_context = current_span_and_context()

        assert span is parent
        assert baggage.get_baggage("tenant", parent_context) is None
    finally:
        if baggage_token is not None:
            context.detach(baggage_token)
        context.detach(activation[0])
        context.detach(parent_token)
        parent.end()
