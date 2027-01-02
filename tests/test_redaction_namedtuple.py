"""A namedtuple attribute must not stop redaction of the span."""

from collections import namedtuple

from traccia.processors.redaction_processor import apply_redaction_to_span, redact_value
from traccia.tracer.provider import TracerProvider

Contact = namedtuple("Contact", "name email")


def test_namedtuple_is_redacted_and_keeps_its_type():
    result = redact_value(Contact("Ann", "ann@example.com"), key="user")

    assert result == Contact("Ann", "[REDACTED_EMAIL]")
    assert isinstance(result, Contact)


def test_other_attributes_are_still_redacted():
    span = TracerProvider().get_tracer("test").start_span("span")
    span.set_attribute("user", Contact("Ann", "ann@example.com"))
    span.set_attribute("llm.prompt", "mail bob@example.com")

    apply_redaction_to_span(span)

    assert span.attributes["llm.prompt"] == "mail [REDACTED_EMAIL]"
    assert "ann@example.com" not in str(span.attributes["user"])
    span.end()
