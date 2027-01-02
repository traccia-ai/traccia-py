"""Span implementation - minimal wrapper around OpenTelemetry Span."""

from __future__ import annotations

import time
import traceback
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING

from opentelemetry.trace import Span as OTelSpan, Status, StatusCode
from opentelemetry.trace import set_span_in_context
from opentelemetry import context as context_api

if TYPE_CHECKING:
    from traccia.tracer.tracer import Tracer


class SpanStatus(Enum):
    UNSET = 0
    OK = 1
    ERROR = 2


class Span:
    """
    Minimal wrapper around OpenTelemetry Span.
    
    Provides Traccia API compatibility while using OTel span internally.
    """

    def __init__(
        self,
        otel_span: OTelSpan,
        tracer: "Tracer",
        parent_span_id: Optional[str] = None,
        name: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None,
        start_time_ns: Optional[int] = None,
    ) -> None:
        """
        Initialize span wrapper.
        
        Args:
            otel_span: OpenTelemetry Span instance
            tracer: Traccia Tracer instance  
            parent_span_id: Parent span ID (hex string, for compatibility)
            name: Span name as requested at start
            attributes: Attributes requested at start
            start_time_ns: Start time (epoch nanoseconds); now if omitted
        """
        self._otel_span = otel_span
        self.tracer = tracer
        self.parent_span_id = parent_span_id
        self._ended = False
        self._activation_tokens: list[Any] = []
        # Exceptions recorded explicitly on this span (kept by identity, for its lifetime).
        # An exit doesn't record them again: wrappers like @observe record an exception
        # and re-raise it inside the span's `with` block.
        self._recorded_exceptions: list = []
        
        # Store tracer reference on OTel span for context retrieval
        otel_span._traccia_tracer = tracer
        
        # Create Traccia-compatible properties
        from traccia.tracer.span_context import SpanContext
        from traccia.utils.helpers import format_trace_id, format_span_id
        
        otel_context = otel_span.get_span_context()
        self.context = SpanContext(
            trace_id=format_trace_id(otel_context.trace_id),
            span_id=format_span_id(otel_context.span_id),
            trace_flags=1 if otel_context.trace_flags.sampled else 0,
            trace_state=self._format_trace_state(otel_context.trace_state),
        )
        
        # Enrich tracestate with runtime metadata
        self._enrich_tracestate()
        
        # Expose span properties for processor access
        self.name = getattr(otel_span, 'name', 'unknown')
        self.start_time_ns = start_time_ns if start_time_ns is not None else time.time_ns()
        self.end_time_ns: Optional[int] = None
        
        # Status
        self.status = SpanStatus.UNSET
        self.status_description: Optional[str] = None
        
        # Maintain attribute dict for easy access
        # This mirrors OTel span attributes
        self._attributes: Dict[str, Any] = {}

        # Unsampled (non-recording) OTel spans keep neither name nor attributes.
        # Hold them here so enrichment (e.g. cost from model and token counts)
        # works the same at any sample rate; they are still never exported.
        if not otel_span.is_recording():
            if name is not None:
                self.name = name
            if attributes:
                self._attributes.update(attributes)
        # get_current_span() returns the original wrapper, sampled or not, so
        # attributes, status, parent linkage and lifecycle state stay shared.
        try:
            if getattr(otel_span, "_traccia_span", None) is None:
                otel_span._traccia_span = self
        except Exception:
            pass

    def _format_trace_state(self, trace_state) -> Optional[str]:
        """Format OTel TraceState to W3C string format."""
        if not trace_state:
            return None
        items = []
        for key, value in trace_state.items():
            items.append(f"{key}={value}")
        return ",".join(items) if items else None

    def _enrich_tracestate(self) -> None:
        """Enrich tracestate with runtime metadata."""
        try:
            from traccia.context.propagators import format_tracestate, parse_tracestate
            from traccia import runtime_config
            
            base = parse_tracestate(self.context.trace_state or "")
            if runtime_config.get_tenant_id():
                base.setdefault("tenant", runtime_config.get_tenant_id())
            if runtime_config.get_project_id():
                base.setdefault("project", runtime_config.get_project_id())
            if runtime_config.get_debug():
                base.setdefault("dbg", "1")
            
            ts = format_tracestate(base)
            if ts:
                from traccia.tracer.span_context import SpanContext
                self.context = SpanContext(
                    trace_id=self.context.trace_id,
                    span_id=self.context.span_id,
                    trace_flags=self.context.trace_flags,
                    trace_state=ts,
                )
        except Exception:
            pass

    @property
    def attributes(self) -> Dict[str, Any]:
        """
        Get span attributes (read/write).
        
        This property provides direct access to attributes dict.
        Changes are synced to OTel span via set_attribute().
        """
        # Sync from OTel span if available (for processors that read directly)
        if not self._ended and hasattr(self._otel_span, 'attributes'):
            try:
                otel_attrs = getattr(self._otel_span, 'attributes', {})
                if otel_attrs:
                    # Merge OTel attributes into local dict
                    for k, v in otel_attrs.items():
                        if k not in self._attributes:
                            self._attributes[k] = v
            except Exception:
                pass
        return self._attributes

    @property
    def events(self) -> List[Dict[str, Any]]:
        """Get a read-only snapshot of the events recorded on the underlying OTel span."""
        try:
            return [
                {
                    "name": ev.name,
                    "attributes": dict(ev.attributes or {}),
                    "timestamp_ns": ev.timestamp,
                }
                for ev in getattr(self._otel_span, "_events", None) or ()
            ]
        except Exception:
            return []

    def _rewrite_otel_events(
        self, transform: Callable[[Dict[str, Any]], Dict[str, Any]]
    ) -> int:
        """
        Replace the attributes of every event stored on the OTel span (including
        events added via other wrappers or the raw OTel API) with ``transform(attrs)``.

        Events are replaced in place, so OTel's event limits and dropped counts are
        preserved. Must be called before the OTel span ends. Returns events changed.
        """
        otel_span = self._otel_span
        events = getattr(otel_span, "_events", None)
        dq = getattr(events, "_dq", None)
        if dq is None:
            return 0
        try:
            from opentelemetry.sdk.trace import Event
            from opentelemetry.attributes import BoundedAttributes
        except Exception:
            return 0
        limits = getattr(otel_span, "_limits", None)
        changed = 0
        with events._lock:
            for i, ev in enumerate(list(dq)):
                attrs = dict(ev.attributes or {})
                if not attrs:
                    continue
                new_attrs = transform(attrs)
                if new_attrs == attrs:
                    continue
                dq[i] = Event(
                    name=ev.name,
                    attributes=BoundedAttributes(
                        getattr(limits, "max_event_attributes", None),
                        new_attrs,
                        max_value_len=getattr(limits, "max_attribute_length", None),
                        immutable=True,
                    ),
                    timestamp=ev.timestamp,
                )
                changed += 1
        return changed

    def _rewrite_otel_status_description(self, transform: Callable[[str], str]) -> bool:
        """Rewrite the OTel span's status description (set via any wrapper or raw OTel)."""
        status = getattr(self._otel_span, "_status", None)
        description = getattr(status, "description", None)
        if not description:
            return False
        new_description = transform(description)
        if new_description == description:
            return False
        self._otel_span._status = Status(status_code=status.status_code, description=new_description)
        if self.status_description == description:
            self.status_description = new_description
        return True

    @property
    def duration_ns(self) -> Optional[int]:
        """Get span duration in nanoseconds."""
        if self.end_time_ns is None:
            return None
        return self.end_time_ns - self.start_time_ns

    def set_attribute(self, key: str, value: Any) -> None:
        """Set an attribute on the span."""
        if self._ended:
            return
        
        # Store in local dict
        self._attributes[key] = value
        
        # Set on OTel span
        try:
            self._otel_span.set_attribute(key, value)
        except Exception:
            pass

    def add_event(
        self,
        name: str,
        attributes: Optional[Dict[str, Any]] = None,
        timestamp_ns: Optional[int] = None,
    ) -> None:
        """Add an event to the span."""
        if self._ended:
            return
        
        try:
            self._otel_span.add_event(
                name=name,
                attributes=attributes,
                timestamp=timestamp_ns,
            )
        except Exception:
            pass

    def record_exception(self, error: BaseException) -> None:
        """Record an exception event on the span."""
        if self._ended:
            return
        
        try:
            self._otel_span.record_exception(error)
        except Exception:
            pass
        self._recorded_exceptions.append(error)
        
        self.set_status(SpanStatus.ERROR, str(error))

    def record_escaping_exception(self, error: BaseException) -> None:
        """Record an exception leaving the span, unless it was already recorded explicitly.

        Used by every exit path. Explicit ``record_exception`` calls always record, so the
        same exception recorded in two attempts still gives two events.
        """
        if any(seen is error for seen in self._recorded_exceptions):
            self.set_status(SpanStatus.ERROR, str(error))
            return
        self.record_exception(error)

    def set_status(self, status: SpanStatus, description: Optional[str] = None) -> None:
        """Set the span status."""
        if self._ended:
            return
        
        self.status = status
        self.status_description = description
        
        # Convert and set on OTel span
        if status == SpanStatus.OK:
            otel_status = Status(status_code=StatusCode.OK, description=description)
        elif status == SpanStatus.ERROR:
            otel_status = Status(status_code=StatusCode.ERROR, description=description)
        else:
            otel_status = Status(status_code=StatusCode.UNSET, description=description)
        
        try:
            self._otel_span.set_status(otel_status)
        except Exception:
            pass

    def end(self, end_time_ns: Optional[int] = None) -> None:
        """
        End the span.

        Args:
            end_time_ns: End time (epoch nanoseconds) for work that finished earlier,
                such as a framework callback delivered late; now if omitted. Never
                earlier than the span's start.
        
        Enrichment processors run BEFORE span.end() (span is still mutable).
        Export processors run AFTER span.end() (OTel handles this automatically).
        """
        if self._ended:
            return
        
        self.end_time_ns = max(end_time_ns if end_time_ns is not None else time.time_ns(), self.start_time_ns)
        if self.status == SpanStatus.UNSET:
            self.status = SpanStatus.OK
            # Set status on OTel span as well
            try:
                from opentelemetry.trace import Status, StatusCode
                self._otel_span.set_status(Status(status_code=StatusCode.OK))
            except Exception:
                pass
        
        self._end_interrupted = False
        try:
            # 1. Run enrichment processors (span is still mutable)
            self.tracer._run_enrichment_processors(self)

            # 2. End the OTel span (makes it immutable)
            try:
                self._otel_span.end(end_time=self.end_time_ns)
            except Exception:
                pass
        except BaseException:
            # e.g. KeyboardInterrupt: the span is not ended, and processors
            # waiting for it to end (batching at shutdown) stop waiting.
            self._end_interrupted = True
            raise
        
        # 3. OTel export processors run automatically on ReadableSpan
        
        self._ended = True

        # 4. Processors that need the ended span (e.g. batching for export)
        self.tracer._run_ended_processors(self)

        # 5. The run is over once its local root span ends; drop its policy evidence.
        # Ask the OTel span: wrappers from get_current_span() carry no parent_span_id.
        if getattr(self._otel_span, "parent", False) is None:
            try:
                from traccia.governance.evidence import forget_trace

                forget_trace(self.context.trace_id)
            except Exception:
                pass

    # Context manager support
    def __enter__(self) -> "Span":
        """Enter context manager."""
        ctx = set_span_in_context(self._otel_span)
        self._activation_tokens.append(context_api.attach(ctx))
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        """Exit context manager."""
        try:
            if exc is not None:
                self.record_escaping_exception(exc)
            self.end()
        finally:
            if self._activation_tokens:
                token = self._activation_tokens.pop()
                if token:
                    context_api.detach(token)
        return False

    async def __aenter__(self) -> "Span":
        """Enter async context manager."""
        ctx = set_span_in_context(self._otel_span)
        self._activation_tokens.append(context_api.attach(ctx))
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        """Exit async context manager."""
        try:
            if exc is not None:
                self.record_escaping_exception(exc)
            self.end()
        finally:
            if self._activation_tokens:
                token = self._activation_tokens.pop()
                if token:
                    context_api.detach(token)
        return False
