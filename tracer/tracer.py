"""Tracer using OpenTelemetry SDK with Traccia API compatibility."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Set

from opentelemetry.trace import Tracer as OTelTracer
from opentelemetry.trace import set_span_in_context
from opentelemetry import context as context_api

from traccia import runtime_config

_logger = logging.getLogger(__name__)
# (processor class, hook) pairs that have already logged a warning, so a failing
# processor is reported once instead of on every span.
_warned_processor_failures: Set[tuple] = set()


def _report_processor_failure(processor: Any, hook: str) -> None:
    """Log a processor exception: a warning the first time, debug after that.

    Best effort: called from Span.end(), so an exception from logging itself (a
    handler or filter that raises) is swallowed, and the remaining processors and
    the span's export still run.
    """
    try:
        key = (type(processor), hook)
        if key in _warned_processor_failures:
            _logger.debug("Span processor %s.%s failed", type(processor).__name__, hook, exc_info=True)
            return
        _warned_processor_failures.add(key)
        _logger.warning(
            "Span processor %s.%s raised and was skipped for this span. "
            "Further failures from it are logged at DEBUG.",
            type(processor).__name__,
            hook,
            exc_info=True,
        )
    except Exception:
        pass


class Tracer:
    """
    Tracer wrapper that uses OpenTelemetry Tracer internally.
    
    Maintains Traccia API compatibility while using OTel underneath.
    """

    def __init__(self, provider: "TracerProvider", instrumentation_scope: str):
        """
        Initialize tracer with OpenTelemetry Tracer.
        
        Args:
            provider: Traccia TracerProvider instance
            instrumentation_scope: Instrumentation scope name
        """
        self._provider = provider
        self.instrumentation_scope = instrumentation_scope
        
        self._otel_tracer_cache: Optional[OTelTracer] = None
        self._otel_tracer_source: Optional[Any] = None

    @property
    def _otel_tracer(self) -> OTelTracer:
        """
        OTel tracer from the provider's current OTel provider.

        start_tracing() can replace the OTel provider (new resource) after this
        tracer was created, so re-fetch when the provider changes.
        """
        otel_provider = self._provider._otel_provider
        if self._otel_tracer_cache is None or self._otel_tracer_source is not otel_provider:
            self._otel_tracer_cache = otel_provider.get_tracer(self.instrumentation_scope)
            self._otel_tracer_source = otel_provider
        return self._otel_tracer_cache

    def start_span(
        self,
        name: str,
        attributes: Optional[Dict[str, Any]] = None,
        parent: Optional[Any] = None,
        parent_context: Optional[Any] = None,
        start_time_ns: Optional[int] = None,
    ) -> "Span":
        """
        Start a new span.
        
        Args:
            name: Span name
            attributes: Optional attributes dictionary
            parent: Optional parent span
            parent_context: Optional parent span context
            start_time_ns: Optional start time (epoch nanoseconds) for spans that
                record work that began earlier, such as framework callbacks; now if omitted
        
        Returns:
            Traccia Span instance (wraps OTel Span)
        """
        from opentelemetry.trace import get_current_span
        
        # Determine parent context
        otel_parent_context = None
        parent_span_id = None
        
        if parent:
            # Extract parent span ID for Traccia compatibility
            if hasattr(parent, 'context'):
                parent_span_id = parent.context.span_id
            
            # Get OTel span from parent
            if hasattr(parent, '_otel_span'):
                otel_parent_context = set_span_in_context(parent._otel_span)
            elif hasattr(parent, 'get_span_context'):
                # Direct OTel span
                otel_parent_context = set_span_in_context(parent)
                from traccia.utils.helpers import format_span_id
                parent_span_id = format_span_id(parent.get_span_context().span_id)
        
        elif parent_context:
            # Convert Traccia SpanContext to OTel context
            if hasattr(parent_context, 'trace_id'):
                from traccia.utils.helpers import parse_trace_id, parse_span_id
                from opentelemetry.trace import SpanContext as OTelSpanContext, TraceFlags, TraceState, NonRecordingSpan
                
                trace_id = parse_trace_id(parent_context.trace_id)
                span_id = parse_span_id(parent_context.span_id)
                trace_flags = TraceFlags(parent_context.trace_flags)
                
                # Parse trace_state
                trace_state = None
                if parent_context.trace_state:
                    from traccia.context.propagators import parse_tracestate
                    parsed = parse_tracestate(parent_context.trace_state)
                    if parsed:
                        items = [(k, v) for k, v in parsed.items()]
                        trace_state = TraceState(items)
                
                otel_span_context = OTelSpanContext(
                    trace_id=trace_id,
                    span_id=span_id,
                    is_remote=False,
                    trace_flags=trace_flags,
                    trace_state=trace_state or TraceState(),
                )
                otel_parent_context = set_span_in_context(NonRecordingSpan(otel_span_context))
                parent_span_id = parent_context.span_id
        
        # If no parent specified, use current span
        if otel_parent_context is None:
            # Skips spans that ended but stayed current because Traccia could not undo their
            # activation in this context (an auto root or LangChain chain ended from another
            # thread or task): the context before them is used, or a new trace is started.
            from traccia.utils.helpers import current_span_and_context, format_span_id
            current_span, otel_parent_context = current_span_and_context()
            if current_span is not None:
                parent_span_id = format_span_id(current_span.get_span_context().span_id)
        
        # Sampling is decided by the OTel provider's sampler at span creation
        # (see TracerProvider.set_sampler). Unsampled spans are non-recording,
        # carry trace_flags=0, and are never handed to export processors.

        # Debug override: if enabled, force sampling for new traces
        if otel_parent_context is None and runtime_config.get_debug():
            pass  # OTel will handle this
        
        # Check for auto-trace conflict
        self._check_auto_trace_conflict(name, otel_parent_context)
        
        # Start OTel span
        otel_span = self._otel_tracer.start_span(
            name=name,
            attributes=attributes,
            context=otel_parent_context,
            start_time=start_time_ns,
        )
        
        # Wrap in Traccia Span
        from traccia.tracer.span import Span
        return Span(otel_span, self, parent_span_id, name=name, attributes=attributes,
                    start_time_ns=start_time_ns)

    def start_as_current_span(
        self,
        name: str,
        attributes: Optional[Dict[str, Any]] = None,
        parent: Optional[Any] = None,
        parent_context: Optional[Any] = None,
    ) -> "Span":
        """
        Start a span and set it as current (context manager).
        
        Args:
            name: Span name
            attributes: Optional attributes dictionary
            parent: Optional parent span
            parent_context: Optional parent span context
        
        Returns:
            Traccia Span instance (wraps OTel Span)
        """
        return self.start_span(
            name=name,
            attributes=attributes,
            parent=parent,
            parent_context=parent_context,
        )

    def get_current_span(self) -> Optional["Span"]:
        """Get the current span."""
        from traccia.utils.helpers import current_span_and_context
        otel_span, _ = current_span_and_context()
        if otel_span is not None:
            from traccia.tracer.span import Span
            # Unsampled spans keep their attributes only on the original wrapper
            existing = getattr(otel_span, '_traccia_span', None)
            if existing is not None:
                return existing
            return Span(otel_span, self)
        return None
    
    def _check_auto_trace_conflict(self, span_name: str, parent_context: Optional[Any]) -> None:
        """
        Check if user is creating a span with 'root' in name while auto-trace is active.
        
        Logs an informational warning if a conflict is detected.
        
        Args:
            span_name: Name of the span being created
            parent_context: Parent context (if None, this might be a root span)
        """
        # Import here to avoid circular dependency
        from traccia import auto
        
        # Only warn if auto-trace is active
        if not auto._auto_trace_context:
            return
        
        # Only warn if span name is exactly "root" (case-insensitive) to avoid false positives
        # This helps users who might be migrating from manual root span creation
        if span_name.lower() != "root":
            return
        
        # Only warn if this would be a root span (no parent context)
        # Note: If parent_context exists, this is a child span and that's expected
        if parent_context is not None:
            return
        
        import logging
        logger = logging.getLogger(__name__)
        logger.debug(
            f"Auto-started trace '{auto._auto_trace_name}' is active. "
            f"Created span '{span_name}' will be a child of the auto-started trace. "
            f"Use traccia.end_auto_trace() if you want a separate trace."
        )

    def _run_enrichment_processors(self, span: "Span") -> None:
        """
        Run enrichment processors before span ends.
        
        Called by Span.end() before the OTel span is ended.
        
        Args:
            span: Traccia Span instance (still mutable)
        """
        for processor in self._provider._enrichment_processors:
            try:
                processor.on_end(span)
            except Exception:
                # Processors should not crash tracing, but the failure must be visible.
                _report_processor_failure(processor, "on_end")

    def _run_ended_processors(self, span: "Span") -> None:
        """
        Notify enrichment processors once Span.end() has marked the span ended.

        Args:
            span: Traccia Span instance (ended, immutable)
        """
        for processor in self._provider._enrichment_processors:
            on_ended = getattr(processor, "on_ended", None)
            if on_ended is None:
                continue
            try:
                on_ended(span)
            except Exception:
                # Processors should not crash tracing, but the failure must be visible.
                _report_processor_failure(processor, "on_ended")
