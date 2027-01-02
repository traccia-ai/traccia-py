"""Rate limiting processor for span export."""

from __future__ import annotations

import inspect
import logging
import threading
import time
import weakref
from collections import deque
from typing import Any, Optional

from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor as OTelSpanProcessor

from traccia.errors import RateLimitError
from traccia.utils.fork import reinit_after_fork

logger = logging.getLogger(__name__)


def _accepts_timeout(method) -> bool:
    """Whether method takes a timeout keyword (Traccia's BatchSpanProcessor.shutdown does)."""
    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.name == "timeout" or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters
    )


class RateLimiter:
    """
    Token bucket rate limiter with hybrid blocking/dropping behavior.
    
    Features:
    - Token bucket algorithm for smooth rate limiting
    - Short blocking period before dropping spans
    - Detailed logging of dropped spans
    - Thread-safe implementation
    """
    
    def __init__(
        self,
        max_spans_per_second: Optional[float] = None,
        max_block_ms: int = 100,
    ):
        """
        Initialize rate limiter.
        
        Args:
            max_spans_per_second: Maximum spans per second (None = unlimited)
            max_block_ms: Maximum milliseconds to block before dropping
        """
        self.max_spans_per_second = max_spans_per_second
        self.max_block_ms = max_block_ms
        self.enabled = max_spans_per_second is not None and max_spans_per_second > 0
        
        # Token bucket state
        # A span costs one token, so a rate below 1/s still needs room for one.
        self._max_tokens: float = max(max_spans_per_second, 1.0) if self.enabled else 0
        self._tokens: float = self._max_tokens
        self._last_refill_time: float = time.time()
        self._lock = threading.Lock()
        
        # Stats
        self._total_spans = 0
        self._dropped_spans = 0
        self._blocked_spans = 0
        
        # Recent timestamps for sliding window (backup)
        self._recent_timestamps: deque = deque()
        self._window_seconds = 1.0
        reinit_after_fork(self._at_fork_reinit)
    
    def acquire(self, span: Optional[ReadableSpan] = None) -> bool:
        """
        Try to acquire permission to process a span.
        
        Returns True if span should be processed, False if it should be dropped.
        
        Behavior:
        1. If unlimited (disabled), always return True
        2. Try to acquire a token immediately
        3. If no token, block until the next one if it is due within max_block_ms
        4. Otherwise drop and return False
        
        Args:
            span: Optional span for logging purposes
            
        Returns:
            True if span should be processed, False if dropped
        """
        if not self.enabled:
            return True
        
        self._total_spans += 1
        
        with self._lock:
            # Refill tokens based on elapsed time
            self._refill_tokens()
            
            # Try to acquire immediately
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            
            # No tokens available, try blocking
            if self.max_block_ms > 0:
                block_start = time.time()
                blocked_ms = 0
                # Time until the next token; if it is past max_block_ms, drop now
                wait_ms = (1.0 - self._tokens) / self.max_spans_per_second * 1000
                
                while blocked_ms + wait_ms <= self.max_block_ms:
                    # Release lock while waiting to allow other threads
                    self._lock.release()
                    time.sleep(wait_ms / 1000)
                    self._lock.acquire()
                    
                    # Refill and try again (another thread may have taken the token)
                    self._refill_tokens()
                    if self._tokens >= 1.0:
                        self._tokens -= 1.0
                        self._blocked_spans += 1
                        return True
                    
                    blocked_ms = (time.time() - block_start) * 1000
                    wait_ms = (1.0 - self._tokens) / self.max_spans_per_second * 1000
            
            # Still no tokens after blocking - drop the span
            self._dropped_spans += 1
            
            # Log dropped span
            span_name = span.name if span else "unknown"
            logger.warning(
                f"Rate limit exceeded - dropping span '{span_name}'. "
                f"Total dropped: {self._dropped_spans}/{self._total_spans} "
                f"({self._dropped_spans / self._total_spans * 100:.1f}%)"
            )
            
            return False
    
    def _at_fork_reinit(self) -> None:
        """In a child after os.fork(): the lock may be held by a thread that is gone."""
        self._lock = threading.Lock()

    def _refill_tokens(self) -> None:
        """Refill tokens based on elapsed time (token bucket algorithm)."""
        now = time.time()
        elapsed = now - self._last_refill_time
        
        if self.max_spans_per_second and elapsed > 0:
            # Add tokens based on rate
            new_tokens = elapsed * self.max_spans_per_second
            self._tokens = min(self._max_tokens, self._tokens + new_tokens)
            self._last_refill_time = now
    
    def get_stats(self) -> dict:
        """Get current rate limiter statistics."""
        with self._lock:
            return {
                "enabled": self.enabled,
                "max_spans_per_second": self.max_spans_per_second,
                "total_spans": self._total_spans,
                "admitted_spans": self._total_spans - self._dropped_spans,
                "blocked_spans": self._blocked_spans,
                "dropped_spans": self._dropped_spans,
                "drop_rate_percent": (
                    (self._dropped_spans / self._total_spans * 100)
                    if self._total_spans > 0
                    else 0.0
                ),
            }
    
    def reset_stats(self) -> None:
        """Reset statistics counters."""
        with self._lock:
            self._total_spans = 0
            self._dropped_spans = 0
            self._blocked_spans = 0


class RateLimitingSpanProcessor(OTelSpanProcessor):
    """
    Span processor that enforces rate limiting before passing to next processor.
    
    Can wrap any other span processor (e.g., BatchSpanProcessor).
    If a span exceeds the rate limit, it is dropped and not passed to next processor.
    """
    
    def __init__(
        self,
        next_processor: Any = None,
        max_spans_per_second: Optional[float] = None,
        max_block_ms: int = 100,
    ):
        """
        Initialize rate limiting span processor.
        
        Args:
            next_processor: The downstream processor to pass accepted spans to
            max_spans_per_second: Maximum spans per second (None = unlimited)
            max_block_ms: Maximum milliseconds to block before dropping
        """
        super().__init__()
        self.next_processor = next_processor
        self.rate_limiter = RateLimiter(
            max_spans_per_second=max_spans_per_second,
            max_block_ms=max_block_ms,
        )
        # Per-instance admission tracking so sibling RateLimitingSpanProcessors cannot leak admissions.
        self._admitted: weakref.WeakSet[Any] = weakref.WeakSet()
        self._admitted_lock = threading.Lock()
        reinit_after_fork(self._at_fork_reinit)

    def _at_fork_reinit(self) -> None:
        """In a child after os.fork(): the lock may be held by a thread that is gone."""
        self._admitted_lock = threading.Lock()
        self._admitted = weakref.WeakSet()
    
    def on_start(self, span: Any, parent_context: Optional[Any] = None) -> None:
        """Called when span starts - pass through to next processor."""
        if self.next_processor and hasattr(self.next_processor, 'on_start'):
            self.next_processor.on_start(span, parent_context)

    def _on_ending(self, span: Any) -> None:
        """Called when span is ending - pass through to next processor."""
        if self.next_processor and hasattr(self.next_processor, '_on_ending'):
            self.next_processor._on_ending(span)
    
    def on_end(self, span: Any) -> None:
        """
        Called when span ends - check rate limit before passing to next processor.
        
        If rate limit is exceeded, span is dropped and not passed to next processor.
        """
        # Check rate limit
        if not self.rate_limiter.acquire(span):
            with self._admitted_lock:
                self._admitted.discard(span)
            # Span dropped - don't pass to next processor
            return
        
        # Pass to next processor
        if self.next_processor and hasattr(self.next_processor, 'on_ended'):
            # on_ended() forwards only the spans admitted by this processor instance.
            with self._admitted_lock:
                self._admitted.add(span)
        if self.next_processor and hasattr(self.next_processor, 'on_end'):
            self.next_processor.on_end(span)

    def on_ended(self, span: Any) -> None:
        """Called once a Traccia span is ended - forward it if on_end() admitted it."""
        with self._admitted_lock:
            admitted = span in self._admitted
            if admitted:
                self._admitted.discard(span)
        if admitted and self.next_processor and hasattr(self.next_processor, 'on_ended'):
            self.next_processor.on_ended(span)
    
    def shutdown(self, timeout: Optional[float] = None) -> None:
        """Shutdown processor and log final stats; timeout (seconds) reaches a next processor that accepts it."""
        stats = self.rate_limiter.get_stats()
        if stats["enabled"] and stats["dropped_spans"] > 0:
            logger.info(
                f"Rate limiter shutdown. Final stats: "
                f"{stats['dropped_spans']}/{stats['total_spans']} spans dropped "
                f"({stats['drop_rate_percent']}%)"
            )
        
        if self.next_processor and hasattr(self.next_processor, 'shutdown'):
            if timeout is not None and _accepts_timeout(self.next_processor.shutdown):
                self.next_processor.shutdown(timeout=timeout)
            else:
                self.next_processor.shutdown()
    
    def force_flush(
        self,
        timeout_millis: int = 30000,
        timeout: Optional[float] = None,
    ) -> bool:
        """Force flush - pass through adapting to processor convention."""
        if not self.next_processor or not hasattr(self.next_processor, 'force_flush'):
            return True

        if timeout is not None:
            sec: Optional[float] = float(timeout)
            ms: int = int(sec * 1000)
        elif timeout_millis is not None:
            ms = int(timeout_millis)
            sec = ms / 1000.0
        else:
            ms = 30000
            sec = 30.0

        return self._forward_force_flush(self.next_processor, ms, sec)

    @staticmethod
    def _forward_force_flush(processor: Any, timeout_millis: int, timeout_sec: Optional[float]) -> bool:
        """Forward force_flush adapting timeout argument."""
        try:
            params = inspect.signature(processor.force_flush).parameters
            if "timeout" in params and "timeout_millis" not in params:
                res = processor.force_flush(timeout=timeout_sec)
                return True if res is None else bool(res)
            if "timeout_millis" in params:
                res = processor.force_flush(timeout_millis=timeout_millis)
                return True if res is None else bool(res)
        except (ValueError, TypeError):
            pass

        try:
            res = processor.force_flush(timeout_millis=timeout_millis)
            return True if res is None else bool(res)
        except TypeError:
            try:
                res = processor.force_flush(timeout=timeout_sec)
                return True if res is None else bool(res)
            except TypeError:
                res = processor.force_flush()
                return True if res is None else bool(res)
