"""Initialization helpers for wiring tracer provider, processors, and patches."""

from __future__ import annotations

import atexit
import functools
import inspect
import logging
import os
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple
from urllib.parse import urlparse

from traccia.exporter import ConsoleExporter, FileExporter, OTLPExporter
from traccia.config import DEFAULT_OTLP_TRACE_ENDPOINT
from traccia.instrumentation import patch_anthropic, patch_gemini, patch_groq, patch_openai, patch_requests
from traccia.processors import (
    BatchSpanProcessor,
    Sampler,
    TokenCountingProcessor,
    CostAnnotatingProcessor,
    LoggingSpanProcessor,
    AgentEnrichmentProcessor,
)
from traccia import pricing_config
import threading
import time
from traccia.tracer.provider import TracerProvider
from traccia import config as sdk_config
from traccia import client_config
from traccia import runtime_config
from traccia import auto_instrumentation

# Metrics imports
from traccia.metrics import StandardMetrics, MetricsRecorder
from traccia.metrics.recorder import set_global_recorder

_started = False
_exit_cleanup: Optional[Any] = None  # the exit hook _register_shutdown() registered last
_metrics_shutdown = False
_active_processor: Optional[BatchSpanProcessor] = None
_init_method: Optional[str] = None  # Track how SDK was initialized: "init" or "start_tracing"
_auto_trace_context: Optional[Any] = None  # Context for auto-started trace
_auto_trace_name: str = "root"  # Default name for auto-started trace
# Processors start_tracing() registered, as (provider, processor); stop_tracing() removes them
# so a later start_tracing() does not run them a second time (TRC-298).
_init_processors: List[Tuple[TracerProvider, Any]] = []
# Export processors start_tracing() put straight on the OTel provider (OTLP). Only these, not the
# caller's own processors, are shut down by stop_tracing().
_init_export_processors: List[Any] = []
# The provider's resource before the first start_tracing(), as (provider, OTel attributes, resource
# dict). Each start builds on it, so a setting a later run omits does not carry over.
_resource_before_init: Optional[Tuple[TracerProvider, dict, dict]] = None
# traccia.toml / environment exporter names -> start_tracing() parameter names
_EXPORTER_ALIASES = {"enable_console": "enable_console_exporter", "enable_file": "enable_file_exporter"}


def _configure_governance(config: dict, config_file: Optional[str]) -> None:
    """Apply governance settings from init() and drop them from *config* (start_tracing() does not take them)."""
    from traccia.governance.config import configure_governance

    configure_governance(
        status_check_endpoint=config.pop("status_check_endpoint", None),
        post_block_endpoint=config.pop("post_block_endpoint", None),
        status_cache_ttl_seconds=config.pop("status_cache_ttl_seconds", None),
        policy_fail_mode=config.pop("policy_fail_mode", None),
        config_file=config_file,
    )
    # TRC-307: check outbound HTTP requests under @govern (Environment Boundary).
    check_outbound = config.pop("check_outbound_http", None)
    from traccia.governance import outbound_http

    if check_outbound is not None:
        outbound_http.set_enabled(bool(check_outbound))
    elif outbound_http.enabled():
        outbound_http.patch_outbound_http()
    # Model calls to this gateway URL are recorded and checked by the gateway, not the SDK.
    gateway_url = config.pop("gateway_url", None)
    if gateway_url is not None:
        from traccia.instrumentation import gateway

        runtime_config.set_config_value(gateway.CONFIG_KEY, gateway_url)


def init(
    api_key: Optional[str] = None,
    *,
    auto_start_trace: Optional[bool] = None,
    auto_trace_name: Optional[str] = None,
    config_file: Optional[str] = None,
    **kwargs
) -> TracerProvider:
    """
    Simplified initialization for Traccia SDK with config file support.
    
    Configuration priority (highest to lowest):
    1. Explicit parameters (kwargs)
    2. Environment variables
    3. Config file (./traccia.toml or ~/.traccia/config.toml)
    
    Args:
        api_key: Optional API key (required for SaaS, optional for open-source)
        auto_start_trace: If True, start one root trace that spans started in this thread or task
            (and tasks it starts) join, until exit, stop_tracing() or end_auto_trace() (suits short scripts). Not set: taken from the config
            file or TRACCIA_AUTO_START_TRACE, else False, so each top-level call starts its own trace.
        auto_trace_name: Name for auto-started trace. Not set: taken from the config
            file or TRACCIA_AUTO_TRACE_NAME, else "root".
        config_file: Optional explicit path to config file
        **kwargs: All parameters from start_tracing() can be passed here, plus
            policy_fail_mode ("open" or "closed"): overrides your Traccia setting for
            what @govern policy checks do when Traccia gives no answer. Default: follow
            the setting (Settings -> Policy Enforcement), else block.
            check_outbound_http (bool): check every outbound HTTP request (and each
            redirect hop) sent inside @govern against your policies before it is sent,
            so an Environment Boundary policy can stop a non-production agent calling a
            production URL. Default off; also TRACCIA_CHECK_OUTBOUND_HTTP=1.
            gateway_url (str): URL of a self-hosted Traccia gateway. OpenAI chat and
            Responses calls and Anthropic messages calls to it, or to https://gateway.traccia.ai, are recorded
            and policy-checked by the gateway, not the SDK, which adds trace context so the
            gateway's span joins this trace. Also TRACCIA_GATEWAY_URL.
        
    Returns:
        TracerProvider instance
        
    Example:
        >>> import traccia
        >>> traccia.init(api_key="...")
        >>> # Each top-level @observe/@govern call starts its own trace;
        >>> # group calls with `with traccia.trace("run"):` or init(auto_start_trace=True)
    """
    global _started, _init_method, _auto_trace_context, _auto_trace_name
    
    # Check if already initialized
    if _started:
        if _init_method == "start_tracing":
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(
                "SDK was initialized with start_tracing(). "
                "Calling init() will not re-initialize. "
                "Use stop_tracing() first if you need to re-initialize."
            )
        # Tracing stays as it is, but policy checks start afresh (TRC-342): no
        # remembered fail mode, and this call's policy_fail_mode applies.
        _configure_governance(kwargs, config_file)
        return _get_provider()
    
    # .env first, so its TRACCIA_* values count below (start_tracing() would load it too late)
    if kwargs.get("load_env", True) is not False:
        sdk_config.load_dotenv()

    # Explicit arguments, with the config file's short exporter names mapped to start_tracing()'s.
    # The full name wins when both are passed.
    explicit = {key: value for key, value in kwargs.items() if value is not None}
    if api_key is not None:
        explicit['api_key'] = api_key
    # Named parameters are explicit too, so an invalid file or environment value for them is skipped.
    if auto_start_trace is not None:
        explicit['auto_start_trace'] = auto_start_trace
    if auto_trace_name is not None:
        explicit['auto_trace_name'] = auto_trace_name
    for short_key, full_key in _EXPORTER_ALIASES.items():
        if short_key in explicit:
            value = explicit.pop(short_key)
            explicit.setdefault(full_key, value)
    # project is an alias of project_id; an explicit one must beat TRACCIA_PROJECT_ID, and
    # project_id wins when both are passed.
    if "project" in explicit:
        explicit.setdefault("project_id", explicit.pop("project"))

    # Explicit > environment > config file > start_tracing() default (TRC-296). Only values
    # the environment or file set are taken, so a False or 0 there counts and an unset one
    # does not overwrite an explicit argument.
    explicit_short_names = dict(explicit)
    for short_key, full_key in _EXPORTER_ALIASES.items():
        if full_key in explicit_short_names:
            explicit_short_names[short_key] = explicit_short_names.pop(full_key)
    if explicit.get("exporter") is not None:
        # A custom exporter replaces OTLP, so a use_otlp=false anywhere leaves it as the exporter.
        explicit_short_names["use_otlp"] = True
    merged_config = sdk_config.load_set_config(config_file=config_file, overrides=explicit_short_names)
    for short_key, full_key in _EXPORTER_ALIASES.items():
        if short_key in merged_config:
            merged_config[full_key] = merged_config.pop(short_key)
    merged_config.update(explicit)

    # Handle auto_start_trace and auto_trace_name - these are init() specific, not start_tracing().
    # A value passed to init() wins, then the environment, then the config file.
    config_auto_start = merged_config.pop('auto_start_trace', None)
    if config_auto_start is None:
        config_auto_start = sdk_config.get_env_value('auto_start_trace') or False
    final_auto_start = auto_start_trace if auto_start_trace is not None else config_auto_start
    if isinstance(final_auto_start, str):
        # Convert string to bool if needed
        final_auto_start = final_auto_start.lower() in ('true', '1', 'yes')
    
    # Store auto-trace config before calling start_tracing
    config_trace_name = merged_config.pop('auto_trace_name', None) or sdk_config.get_env_value('auto_trace_name') or "root"
    _auto_trace_name = auto_trace_name if auto_trace_name is not None else config_trace_name

    # Extract rate limiting config to pass separately to start_tracing
    rate_limit_config = {
        'max_spans_per_second': merged_config.pop('max_spans_per_second', None),
        'max_block_ms': merged_config.pop('max_block_ms', 100),
    }
    
    # Add rate limiting config back into merged_config for start_tracing
    merged_config.update(rate_limit_config)

    # Optional advanced governance overrides (defaults derive from tracing endpoint)
    _configure_governance(merged_config, config_file)
    
    # Initialize via start_tracing with full config
    provider = start_tracing(**merged_config)
    _init_method = "init"
    
    # Auto-start trace if requested
    if final_auto_start:
        _auto_trace_context = _start_auto_trace(provider, _auto_trace_name)
        # Registered after this provider and its exit hooks exist, so it runs before them
        # (atexit is last-in, first-out), also after stop_tracing() and a new init().
        atexit.register(_end_auto_trace_at_exit)
    
    return provider


def _start_auto_trace(provider: TracerProvider, name: str = "root") -> Any:
    """
    Start an auto-managed root trace.
    
    Args:
        provider: TracerProvider instance
        name: Name for the root trace span
        
    Returns:
        Span context for cleanup
    """
    import logging
    logger = logging.getLogger(__name__)
    
    try:
        tracer = provider.get_tracer("traccia.auto")
        
        # Create root span and make it current
        span = tracer.start_span(
            name=name,
            attributes={"traccia.auto_started": True}
        )
        
        # Make this span the current span in the context
        from traccia.utils.helpers import activate_span

        activation = activate_span(span._otel_span)
        
        logger.debug(f"Auto-started trace '{name}' created")
        
        return {"span": span, "token": activation[0], "ctx": activation[1], "activation": activation}
    
    except Exception as e:
        logger.error(f"Failed to start auto-trace: {e}")
        return None


def _cleanup_auto_trace() -> None:
    """Cleanup auto-started trace on program exit."""
    global _auto_trace_context
    
    if _auto_trace_context and _auto_trace_context.get("span"):
        import logging
        logger = logging.getLogger(__name__)
        
        try:
            span = _auto_trace_context["span"]
            # Traccia spans have no is_recording(); end() does nothing on a span that already ended.
            span.end()
            logger.debug("Auto-started trace ended")
            
            # Detached only in the context that attached the root, while the root is still its
            # innermost active span. From another thread or task, or under an active child, the
            # ended root stays in that context but is skipped as a parent (deactivate_span()).
            if _auto_trace_context.get("activation"):
                from traccia.utils.helpers import deactivate_span
                deactivate_span(_auto_trace_context["activation"])
        
        except Exception as e:
            logger.error(f"Error cleaning up auto-trace: {e}")
        
        finally:
            _auto_trace_context = None


def _end_auto_trace_at_exit() -> None:
    """Exit hook: settle LLM calls still in flight, then end the auto-started root, as
    stop_tracing() does, so the provider's own exit hook (run after this one) exports both."""
    if not _auto_trace_context:
        return
    if _started:
        try:
            from traccia.governance.pep import settle_open_calls

            settle_open_calls()
        except Exception:
            pass
    _cleanup_auto_trace()


def end_auto_trace() -> None:
    """
    Explicitly end the auto-started trace.
    
    This allows users to end the auto-trace and create their own root traces.
    """
    global _auto_trace_context
    
    if _auto_trace_context:
        _cleanup_auto_trace()


class trace:
    """
    Context manager for explicit trace management.
    
    Ends auto-trace if active and starts a new explicit trace.
    
    Example:
        >>> import traccia
        >>> traccia.init()
        >>> with traccia.trace("custom-trace"):
        ...     # Your code here
        ...     pass
    """
    
    def __init__(self, name: str = "trace", **kwargs):
        """
        Initialize trace context manager.
        
        Args:
            name: Name for the trace span
            **kwargs: Additional span attributes
        """
        self.name = name
        self.kwargs = kwargs
        self.span = None
        self.token = None
    
    def __enter__(self):
        """Start the explicit trace."""
        import logging
        logger = logging.getLogger(__name__)
        
        # End auto-trace if active
        if _auto_trace_context:
            logger.debug("Ending auto-trace to start explicit trace")
            end_auto_trace()
        
        # Start new explicit trace
        try:
            provider = _get_provider()
            tracer = provider.get_tracer("traccia.explicit")
            
            self.span = tracer.start_span(
                name=self.name,
                attributes=self.kwargs
            )
            
            # Make this span the current span
            from opentelemetry import context
            from opentelemetry.trace import set_span_in_context
            
            self.token = context.attach(set_span_in_context(self.span._otel_span))
            
            return self.span
        
        except Exception as e:
            logger.error(f"Failed to start explicit trace: {e}")
            return None
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """End the explicit trace."""
        if self.span:
            try:
                if exc_type:
                    # Record the exception leaving the trace, unless the caller already
                    # recorded it on the span we returned from __enter__.
                    record = getattr(self.span, "record_escaping_exception", self.span.record_exception)
                    record(exc_val)
                    from traccia.tracer.span import SpanStatus
                    self.span.set_status(SpanStatus.ERROR, str(exc_val))
                
                self.span.end()
            except Exception:
                pass
        
        if self.token:
            try:
                from opentelemetry import context
                context.detach(self.token)
            except Exception:
                pass
        
        return False  # Don't suppress exceptions


def _release_exit_callback(otel_provider: Any) -> None:
    """Drop the exit callback the OTel SDK registers for each provider, once it is retired.

    The callback holds the provider, so without this every restart keeps one more provider
    alive, and shuts it down at exit. Not shutting the provider down instead: the caller's
    processors on it now run on the live provider too.
    """
    # shortcut: _atexit_handler is OTel SDK internals (set since shutdown_on_exit was added);
    # if a release renames it, retired providers leak again until this follows it.
    handler = getattr(otel_provider, "_atexit_handler", None)
    if handler is not None:
        atexit.unregister(handler)
        otel_provider._atexit_handler = None


def _undo_failed_start(start):
    """A start_tracing() that raises shuts down what it started, such as a batch worker thread."""

    @functools.wraps(start)
    def wrapper(*args, **kwargs):
        try:
            return start(*args, **kwargs)
        except BaseException:
            if not _started:
                _abort_start()
            raise

    return wrapper


@_undo_failed_start
def start_tracing(
    *,
    api_key: Optional[str] = None,
    endpoint: Optional[str] = None,
    sample_rate: Optional[float] = None,  # Not set: TRACCIA_SAMPLE_RATE, else 1.0
    max_queue_size: int = 5000,
    max_export_batch_size: int = 512,
    schedule_delay_millis: int = 5000,
    exporter: Optional[Any] = None,
    use_otlp: bool = True,  # Use OTLP exporter by default
    transport=None,
    enable_patching: bool = True,
    enable_token_counting: bool = True,
    enable_costs: bool = True,
    pricing_override=None,
    pricing_refresh_seconds: Optional[int] = None,
    enable_console_exporter: bool = False,
    enable_file_exporter: bool = False,
    file_exporter_path: str = "traces.jsonl",
    reset_trace_file: bool = False,
    load_env: bool = True,
    enable_span_logging: bool = False,
    auto_instrument_tools: bool = False,
    tool_include: Optional[list] = None,
    max_tool_spans: int = 100,
    max_span_depth: int = 10,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    project_id: Optional[str] = None,
    project: Optional[str] = None,
    agent_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    env: Optional[str] = None,
    debug: Optional[bool] = None,  # Not set: TRACCIA_DEBUG / AGENT_DASHBOARD_DEBUG, else False
    attr_truncation_limit: Optional[int] = None,
    service_name: Optional[str] = None,
    max_spans_per_second: Optional[float] = None,  # Rate limiting
    max_block_ms: int = 100,  # Rate limiting block time
    openai_agents: Optional[bool] = None,  # Auto-install OpenAI Agents integration
    crewai: Optional[bool] = None,  # Auto-install CrewAI integration
    guardrail_heuristics: Optional[bool] = None,  # Tier C heuristic guardrail detection (default True)
    enable_metrics: Optional[bool] = None,  # Enable metrics
    metrics_endpoint: Optional[str] = None,  # Metrics endpoint
    metrics_sample_rate: Optional[float] = None,  # Metrics sampling rate
    service_role: Optional[str] = None,  # Optional logical role (e.g. orchestrator)
    compliance: Optional[dict] = None,  # e.g. {"frameworks": ["eu_ai_act"], "risk_tier": "high"}
    redact_pii: Optional[bool] = None,  # Mask email/phone/SSN on sensitive span attrs before export
    prompt_cache_ttl_s: Optional[float] = None,  # Client cache TTL for load_prompt (default 60)
    prompt_api_base: Optional[str] = None,  # Override host for prompt-runtime when it differs from traces
) -> TracerProvider:
    """
    Initialize global tracing:
    - Builds OTLP exporter (or uses provided one)
    - Attaches BatchSpanProcessor with sampling and bounded queue
    - Registers monkey patches (OpenAI, Anthropic, requests)
    - Registers atexit shutdown hook
    """
    global _started, _active_processor, _init_method
    if _started:
        if _init_method == "init":
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(
                "SDK was initialized with init(). "
                "Calling start_tracing() will not re-initialize. "
                "Use stop_tracing() first if you need to re-initialize."
            )
        return _get_provider()

    # Left behind only by a start_tracing() that raised partway through.
    _remove_init_processors()

    if load_env:
        sdk_config.load_dotenv()
    
    # Flat dict — nested load_config_from_env() would hide api_key/endpoint
    # under tracing.* and OTLP would export with no Authorization header.
    # Skip overridden variables, including when an explicit rate is zero.
    env_needed = {"api_key", "endpoint"}
    if sample_rate is None:
        env_needed.add("sample_rate")
    if enable_metrics is None:
        env_needed.add("enable_metrics")
    env_cfg = sdk_config.load_config_from_env(flat=True, skip=set(sdk_config.ENV_VAR_MAPPING) - env_needed)
    if enable_metrics is None:
        enable_metrics = env_cfg.get("enable_metrics", True)
    if enable_metrics:
        metrics_needed = set()
        if metrics_sample_rate is None:
            metrics_needed.add("metrics_sample_rate")
        if metrics_endpoint is None:
            metrics_needed.add("metrics_endpoint")
        if metrics_needed:
            metrics_cfg = sdk_config.load_config_from_env(
                flat=True, skip=set(sdk_config.ENV_VAR_MAPPING) - metrics_needed
            )
            if metrics_sample_rate is None:
                metrics_sample_rate = metrics_cfg.get("metrics_sample_rate", 1.0)
            if metrics_endpoint is None:
                metrics_endpoint = metrics_cfg.get("metrics_endpoint")

    # Apply any explicit overrides
    if api_key:
        env_cfg['api_key'] = api_key
    if endpoint:
        env_cfg['endpoint'] = endpoint

    # Resolve agent configuration path automatically if not provided by env.
    agent_cfg_path = _resolve_agent_config_path()
    if agent_cfg_path:
        os.environ.setdefault("AGENT_DASHBOARD_AGENT_CONFIG", agent_cfg_path)

    provider = _get_provider()
    key = env_cfg.get("api_key") or api_key
    endpoint = env_cfg.get("endpoint") or endpoint
    # Policy, prompts and evals use this key/endpoint pair when it has a key.
    client_config.set_client_config(key, endpoint or DEFAULT_OTLP_TRACE_ENDPOINT)
    if sample_rate is None:
        # An explicit rate, 0 included, wins over TRACCIA_SAMPLE_RATE (TRC-296).
        sample_rate = env_cfg.get("sample_rate", 1.0)

    # Prompt runtime cache — configurable via init(prompt_cache_ttl_s=...) or TRACCIA_PROMPT_CACHE_TTL_S
    _prompt_ttl = prompt_cache_ttl_s
    if _prompt_ttl is None:
        _ttl_env = sdk_config.get_env_value("prompt_cache_ttl_s")
        if _ttl_env is not None:
            try:
                _prompt_ttl = float(_ttl_env)
            except (TypeError, ValueError):
                _prompt_ttl = None
    _prompt_base = prompt_api_base or sdk_config.get_env_value("prompt_api_base") or os.environ.get(
        "TRACCIA_PROMPT_API_BASE"
    )
    try:
        from traccia.prompts import configure_prompts

        configure_prompts(
            cache_ttl_s=_prompt_ttl if _prompt_ttl is not None else 60.0,
            prompt_api_base=_prompt_base,
        )
    except Exception:
        pass

    # Validate exporter configuration when OTLP is disabled
    if not use_otlp and not exporter and not (enable_console_exporter or enable_file_exporter):
        from traccia.errors import ConfigError
        raise ConfigError(
            "When use_otlp is false, you must enable either console or file exporter.",
            details={
                "use_otlp": use_otlp,
                "enable_console_exporter": enable_console_exporter,
                "enable_file_exporter": enable_file_exporter,
            },
        )

    # With no API key, nothing is sent to Traccia: the request could not be
    # authenticated, and the spans carry prompt and completion text. A custom
    # endpoint (a local collector, Jaeger) still gets spans without a key.
    if use_otlp and not exporter and not key and _is_traccia_endpoint(endpoint):
        use_otlp = False
        _warn_no_api_key()
    if enable_metrics and not key and _is_traccia_endpoint(metrics_endpoint or endpoint):
        enable_metrics = False

    # Set runtime config for auto-instrumentation
    runtime_config.set_auto_instrument_tools(auto_instrument_tools)
    runtime_config.set_tool_include(tool_include or [])
    runtime_config.set_max_tool_spans(max_tool_spans)
    runtime_config.set_max_span_depth(max_span_depth)
    runtime_config.set_session_id(session_id)
    runtime_config.set_user_id(user_id)
    runtime_config.set_tenant_id(_resolve_tenant_id(tenant_id))
    runtime_config.set_project_id(_resolve_project_id(project_id or project))
    # Resolve agent identity: explicit params > TRACCIA_* env vars
    _agent_id = agent_id or sdk_config.get_env_value("agent_id")
    _agent_name = agent_name or sdk_config.get_env_value("agent_name")
    _env = env or sdk_config.get_env_value("env")
    runtime_config.set_agent_id(_agent_id)
    runtime_config.set_agent_name(_agent_name)
    runtime_config.set_env(_env)
    runtime_config.set_debug(_resolve_debug(debug))
    # Log once which source provided agent identity (for debugging "unknown-agent" issues)
    import logging
    _log = logging.getLogger(__name__)
    if _agent_id or _agent_name or _env:
        _src = "params" if (agent_id or agent_name or env) else "TRACCIA_* env"
        _log.info("Traccia agent identity: id=%s name=%s env=%s (from %s)", _agent_id or "(none)", _agent_name or "(none)", _env or "(none)", _src)
    elif key or endpoint:
        _log.info("Traccia agent identity not set; traces may appear as unknown-agent in the UI. Set agent_id (and optionally env) via init() or TRACCIA_AGENT_ID / TRACCIA_ENV.")
    runtime_config.set_attr_truncation_limit(attr_truncation_limit)

    # Build resource attributes from runtime config
    # This ensures tenant.id, project.id, etc. are included in OTLP exports
    resource_attrs = {}
    
    # Set service.name - required for proper service identification in Tempo/Grafana
    # This prevents "unknown_service" from appearing
    from opentelemetry.semconv.resource import ResourceAttributes
    service_name_value = _resolve_service_name(service_name)
    resource_attrs[ResourceAttributes.SERVICE_NAME] = service_name_value
    
    if runtime_config.get_tenant_id():
        resource_attrs["tenant.id"] = runtime_config.get_tenant_id()
    if runtime_config.get_project_id():
        resource_attrs["project.id"] = runtime_config.get_project_id()
    if runtime_config.get_session_id():
        resource_attrs["session.id"] = runtime_config.get_session_id()
    if runtime_config.get_user_id():
        resource_attrs["user.id"] = runtime_config.get_user_id()
    if runtime_config.get_agent_id():
        resource_attrs["agent.id"] = runtime_config.get_agent_id()
    if runtime_config.get_agent_name():
        resource_attrs["agent.name"] = runtime_config.get_agent_name()
    if runtime_config.get_env():
        resource_attrs["environment"] = runtime_config.get_env()
        resource_attrs["env"] = runtime_config.get_env()
    # Logical service role (e.g. orchestrator / multi-agent portal) can be provided
    # via config/env/kwargs and is emitted as a resource attribute for ingestion.
    if service_role:
        resource_attrs["traccia.service_role"] = service_role
    if runtime_config.get_debug():
        resource_attrs["trace.debug"] = True
    
    global _resource_before_init
    if _resource_before_init is None or _resource_before_init[0] is not provider:
        _resource_before_init = (
            provider, dict(provider._otel_provider.resource.attributes or {}), dict(provider.resource)
        )
    _, base_otel_attrs, base_resource = _resource_before_init

    # Update provider resource dict for exporter compatibility
    provider.resource.clear()
    provider.resource.update(base_resource)
    if resource_attrs:
        provider.resource.update(resource_attrs)
    
    # OTel's Resource is immutable, so every start builds a fresh OTel provider with this run's
    # resource, whatever the export backend: processors the caller registered see the current
    # settings, and the previous run's (shut down) export processors are left behind.
    from opentelemetry.sdk.resources import Resource as OTelResource
    from opentelemetry.sdk.trace import TracerProvider as OTelTracerProvider
    existing_attrs = dict(base_otel_attrs)
    existing_attrs.update(resource_attrs)
    retired = provider._otel_provider
    provider._otel_provider = OTelTracerProvider(
        resource=OTelResource.create(existing_attrs),
        sampler=retired.sampler,
    )
    # Carry over the export processors the caller registered.
    for proc in provider._export_processors:
        provider._otel_provider.add_span_processor(proc)
    _release_exit_callback(retired)

    # Use OTLP exporter by default for network export
    if exporter:
        # The caller owns this exporter; stop_tracing() leaves it open.
        network_exporter = _CallerOwnedExporter(exporter)
    elif use_otlp:
        # Use OTLP exporter (OpenTelemetry standard)
        network_exporter = OTLPExporter(
            endpoint=endpoint or DEFAULT_OTLP_TRACE_ENDPOINT,
            api_key=key,
        )
    else:
        # When use_otlp is False, rely on console/file exporters only
        network_exporter = None

    if enable_console_exporter:
        network_exporter = _combine_exporters(network_exporter, ConsoleExporter())

    if enable_file_exporter:
        # If reset_trace_file is True, clear the file when start_tracing is called
        if reset_trace_file:
            try:
                with open(file_exporter_path, "w", encoding="utf-8") as f:
                    pass  # Truncate file to empty
            except Exception:
                pass  # Silently fail if file cannot be cleared
        network_exporter = _combine_exporters(
            network_exporter,
            FileExporter(file_path=file_exporter_path, reset_on_start=False)
        )

    sampler = Sampler(sample_rate)
    # Applies parent-based head sampling to the OTel provider, so unsampled
    # traces are non-recording at span creation and every export path skips
    # them. The custom BatchSpanProcessor also drops trace_flags=0 spans.
    provider.set_sampler(sampler)

    # Ordering matters: enrich spans before batching/export.
    if enable_token_counting:
        _add_init_processor(provider, TokenCountingProcessor())
    cost_processor = None
    if enable_costs:
        pricing_table, pricing_source, pricing_generated_at = pricing_config.load_pricing_with_source(pricing_override)
        cost_processor = CostAnnotatingProcessor(
            pricing_table=pricing_table,
            pricing_source=pricing_source,
            pricing_generated_at=pricing_generated_at,
            pricing_source_ref=pricing_config.active_source_ref(),
        )
        _add_init_processor(provider, cost_processor)
        # Initialise the process-level resolver so other paths (e.g. the OpenAI
        # Agents integration metric recorder) use the same pricing table.
        try:
            from traccia.cost_resolver import CostResolver, set_resolver
            set_resolver(CostResolver(pricing_table, pricing_source, pricing_generated_at))
        except Exception:
            pass
    # Agent enrichment: use init-time identity as default so span-level overrides win over resource/defaults.
    _add_init_processor(
        provider,
        AgentEnrichmentProcessor(
            agent_config_path=os.getenv("AGENT_DASHBOARD_AGENT_CONFIG"),
            default_agent_id=runtime_config.get_agent_id(),
            default_agent_name=runtime_config.get_agent_name(),
            default_env=runtime_config.get_env(),
        )
    )
    # Guardrail detection: runs automatically for every trace, writes findings
    # onto span attributes so they flow through all exporters without any
    # application-level code changes.
    _gr_heur = guardrail_heuristics
    if _gr_heur is None:
        _gv = sdk_config.get_env_value("guardrail_heuristics")
        if _gv is not None:
            _gr_heur = sdk_config.env_bool(_gv)
    if _gr_heur is None:
        _gr_heur = True
    try:
        from traccia.processors.guardrail_detector import GuardrailDetectorProcessor

        _add_init_processor(
            provider,
            GuardrailDetectorProcessor(heuristics_enabled=_gr_heur)
        )
    except Exception as _gr_exc:
        import logging

        logging.getLogger(__name__).warning(
            "Could not register GuardrailDetectorProcessor: %s",
            _gr_exc,
        )

    # Governance enrichment: default GovernanceEvent attrs on all spans
    _compliance = compliance
    if _compliance is None:
        _comp_env = sdk_config.get_env_value("compliance_frameworks")
        if _comp_env:
            _compliance = {"frameworks": [f.strip() for f in str(_comp_env).split(",") if f.strip()]}
    _eu_tier = None
    _hipaa_enabled = False
    if isinstance(_compliance, dict):
        _frameworks = _compliance.get("frameworks") or []
        if "eu_ai_act" in _frameworks:
            _eu_tier = _compliance.get("risk_tier")
        if "hipaa" in _frameworks:
            _hipaa_enabled = True
    try:
        from traccia.processors.governance_enrichment import GovernanceEnrichmentProcessor

        _add_init_processor(
            provider,
            GovernanceEnrichmentProcessor(eu_risk_tier=_eu_tier, hipaa_enabled=_hipaa_enabled)
        )
    except Exception as _gov_exc:
        import logging

        logging.getLogger(__name__).warning(
            "Could not register GovernanceEnrichmentProcessor: %s",
            _gov_exc,
        )

    _redact_pii = redact_pii
    if _redact_pii is None:
        _redact_env = sdk_config.get_env_value("redact_pii") or sdk_config.get_env_value("TRACCIA_REDACT_PII")
        if _redact_env is not None:
            _redact_pii = sdk_config.env_bool(_redact_env)
    if _hipaa_enabled and _redact_pii is None:
        _redact_pii = True  # recommend on for HIPAA; still not a hard block when False
    if _redact_pii:
        try:
            from traccia.processors.redaction_processor import RedactionSpanProcessor

            _add_init_processor(provider, RedactionSpanProcessor())
        except Exception as _red_exc:
            import logging

            logging.getLogger(__name__).warning(
                "Could not register RedactionSpanProcessor: %s",
                _red_exc,
            )

    # Log after enrichment and redaction so span logs never contain unredacted values.
    if enable_span_logging:
        _add_init_processor(provider, LoggingSpanProcessor())

    # For OTLP exporter, use OTel's BatchSpanProcessor directly
    # For non-OTLP exporters (console/file), use our custom BatchSpanProcessor
    caller_owned_otlp = isinstance(network_exporter, _CallerOwnedExporter) and isinstance(
        network_exporter.exporter, OTLPExporter
    )
    if caller_owned_otlp:
        # OTel's BatchSpanProcessor exports a caller's OTLPExporter directly, as before.
        network_exporter = network_exporter.exporter
    if use_otlp and isinstance(network_exporter, OTLPExporter) and hasattr(network_exporter, '_otel_exporter'):
        # Use OTel's BatchSpanProcessor for OTLP export
        from opentelemetry.sdk.trace.export import BatchSpanProcessor as OTelBatchSpanProcessor
        otel_exporter = network_exporter._otel_exporter
        if caller_owned_otlp:
            # OTel's processor shuts its exporter down; the caller's stays open.
            otel_exporter = _CallerOwnedSpanExporter(otel_exporter)
        otel_processor = OTelBatchSpanProcessor(
            otel_exporter,
            max_queue_size=max_queue_size,
            max_export_batch_size=max_export_batch_size,
            schedule_delay_millis=schedule_delay_millis,
        )
        
        # Wrap with rate limiting if configured
        if max_spans_per_second is not None and max_spans_per_second > 0:
            from traccia.processors.rate_limiter import RateLimitingSpanProcessor
            rate_limited_processor = RateLimitingSpanProcessor(
                next_processor=otel_processor,
                max_spans_per_second=max_spans_per_second,
                max_block_ms=max_block_ms,
            )
            provider._otel_provider.add_span_processor(rate_limited_processor)
            _init_export_processors.append(rate_limited_processor)
        else:
            provider._otel_provider.add_span_processor(otel_processor)
            _init_export_processors.append(otel_processor)
        _active_processor = None  # OTel handles this
    else:
        # Use our custom BatchSpanProcessor for non-OTLP exporters
        processor = BatchSpanProcessor(
            exporter=network_exporter,
            sampler=sampler,
            max_queue_size=max_queue_size,
            max_export_batch_size=max_export_batch_size,
            schedule_delay_millis=schedule_delay_millis,
        )
        
        # Wrap with rate limiting if configured
        if max_spans_per_second is not None and max_spans_per_second > 0:
            from traccia.processors.rate_limiter import RateLimitingSpanProcessor
            rate_limited_processor = RateLimitingSpanProcessor(
                next_processor=processor,
                max_spans_per_second=max_spans_per_second,
                max_block_ms=max_block_ms,
            )
            _add_init_processor(provider, rate_limited_processor)
            _active_processor = rate_limited_processor
        else:
            _add_init_processor(provider, processor)
            _active_processor = processor

    # Also on the OTLP path (no processor of ours): the hook settles calls still in flight and
    # then shuts the provider down, which flushes OTel's batch processor.
    _register_shutdown(provider, _active_processor)
    _start_pricing_refresh(cost_processor, pricing_override, pricing_refresh_seconds)

    # Initialize metrics if enabled
    if enable_metrics:
        _initialize_metrics(
            endpoint=endpoint,
            api_key=key,
            metrics_endpoint=metrics_endpoint,
            metrics_sample_rate=metrics_sample_rate,
            service_name=_resolve_service_name(service_name),
            agent_id=runtime_config.get_agent_id(),
            agent_name=runtime_config.get_agent_name(),
            env=runtime_config.get_env(),
            service_role=service_role,
        )

    # Auto-instrument in-repo functions/tools if enabled
    if auto_instrument_tools and tool_include:
        try:
            auto_instrumentation.instrument_functions(tool_include or [])
        except Exception:
            pass

    if enable_patching:
        try:
            patch_openai()
        except Exception:
            pass
        try:
            patch_anthropic()
        except Exception:
            pass
        try:
            patch_gemini()
        except Exception:
            pass
        try:
            patch_groq()
        except Exception:
            pass
        try:
            patch_requests()
        except Exception:
            pass

    _started = True
    if _init_method is None:
        _init_method = "start_tracing"

    # Auto-install framework integrations (OpenAI Agents, CrewAI, etc.)
    _install_integrations(openai_agents_flag=openai_agents, crewai_flag=crewai)

    return provider


def _flush_and_shutdown_metrics(flush_timeout: Optional[float] = None) -> None:
    """Flush and shutdown the global MeterProvider so token/metrics are exported before process exit. Idempotent."""
    global _metrics_shutdown
    if _metrics_shutdown:
        return
    try:
        from opentelemetry import metrics as otel_metrics
        mp = otel_metrics.get_meter_provider()
        if mp is None:
            return
        # OTel's own exit hook may have shut it down already (it runs before ours);
        # a second shutdown() prints "shutdown can only be called once".
        if getattr(mp, "_shutdown", False):
            _metrics_shutdown = True
            return
        timeout_ms = int((flush_timeout or 2.0) * 1000)
        if hasattr(mp, "force_flush"):
            mp.force_flush(timeout_millis=timeout_ms)
        if hasattr(mp, "shutdown"):
            mp.shutdown()
        _metrics_shutdown = True
    except Exception:
        pass  # don't fail process shutdown


def force_flush(flush_timeout: Optional[float] = None) -> None:
    """
    Flush pending spans (and optionally metrics) without shutting down the tracer provider.
    Safe to call after each run when using init-once for parallel runs. Does not call
    stop_tracing() or shutdown any provider.
    """
    try:
        provider = _get_provider()
        timeout = flush_timeout if flush_timeout is not None else 5.0
        provider.force_flush(timeout=timeout)
    except Exception:
        pass
    try:
        from opentelemetry import metrics as otel_metrics
        mp = otel_metrics.get_meter_provider()
        if mp is not None and hasattr(mp, "force_flush"):
            timeout_ms = int((flush_timeout or 5.0) * 1000)
            mp.force_flush(timeout_millis=timeout_ms)
    except Exception:
        pass


def stop_tracing(flush_timeout: Optional[float] = None) -> None:
    """Force flush and shutdown registered processors and provider."""
    global _started, _init_method, _auto_trace_context, _metrics_shutdown

    # Stop and settle LLM calls still in flight, so their spans end before the flush below.
    try:
        from traccia.governance.pep import settle_open_calls

        settle_open_calls(timeout=flush_timeout if flush_timeout is not None else 10.0)
    except Exception:
        pass

    # End auto-trace if active
    if _auto_trace_context:
        _cleanup_auto_trace()
    
    _stop_pricing_refresh()
    provider = _get_provider()
    if _active_processor:
        # shutdown() exports what is still queued, bounded by flush_timeout when
        # given (0 or None: the processor's own shutdown timeout).
        if flush_timeout:
            _active_processor.shutdown(timeout=flush_timeout)
        else:
            _active_processor.shutdown()
    # Flush everything, then shut down only what start_tracing() added. A processor the caller
    # registered keeps running, so it still exports after a later start_tracing().
    try:
        provider.force_flush(timeout=flush_timeout or None)
    except Exception:
        pass
    _shutdown_init_processors(skip=_active_processor)
    _flush_and_shutdown_metrics(flush_timeout)
    client_config.clear_client_config()
    try:
        from traccia.prompts import _reset_prompt_backend

        _reset_prompt_backend()
    except Exception:
        pass
    _started = False
    _init_method = None
    _metrics_shutdown = True  # ensure flag set even if _flush_and_shutdown_metrics skipped


def _add_init_processor(provider: TracerProvider, processor: Any) -> None:
    provider.add_span_processor(processor)
    _init_processors.append((provider, processor))


def _remove_init_processors() -> None:
    while _init_processors:
        provider, processor = _init_processors.pop()
        provider.remove_span_processor(processor)


def _shutdown_init_processors(skip: Any = None) -> None:
    """Shut down and remove the processors start_tracing() added (``skip`` is already shut down)."""
    owned = [processor for _provider, processor in _init_processors] + _init_export_processors
    _init_export_processors.clear()
    _remove_init_processors()
    for processor in owned:
        if processor is skip:
            continue
        try:
            processor.shutdown()
        except Exception:
            pass


def _abort_start() -> None:
    global _active_processor
    _stop_pricing_refresh()
    _shutdown_init_processors()
    _active_processor = None


def _register_shutdown(provider: TracerProvider, processor: Optional[BatchSpanProcessor]) -> None:
    # Registered again on every start: exit hooks run last-registered first, and each start
    # builds an OTel provider whose own exit hook shuts its export down. This hook must run
    # before it, so calls still in flight end their spans while the export still takes them.
    global _exit_cleanup
    if _exit_cleanup is not None:
        atexit.unregister(_exit_cleanup)

    def _cleanup():
        # As stop_tracing() does: LLM calls still in flight end their spans before the flush.
        # Skipped when stop_tracing() already ran (e.g. from an app finally block).
        if _started:
            try:
                from traccia.governance.pep import settle_open_calls

                settle_open_calls()
            except Exception:
                pass
        try:
            # shutdown() exports what is still queued, bounded by its own timeout. It is
            # idempotent: after stop_tracing() it returns at once, and if shutdown is
            # still under way (an exporter called stop_tracing() from inside an export)
            # it waits for the final flush, so the process does not exit in the middle.
            for proc in {id(p): p for p in (processor, _active_processor) if p}.values():
                proc.shutdown()
        finally:
            # If stop_tracing() was already called (e.g. from app finally block), skip the rest
            if _started:
                provider.shutdown()
                _flush_and_shutdown_metrics(5.0)

    atexit.register(_cleanup)
    _exit_cleanup = _cleanup


def _resolve_service_name(service_name: Optional[str]) -> str:
    """Resolve service.name using override, env, or inferred entrypoint."""
    if service_name:
        return service_name
    env_name = os.getenv("OTEL_SERVICE_NAME") or os.getenv("SERVICE_NAME")
    if env_name:
        return env_name
    # Use current working directory name
    cwd_name = Path.cwd().name
    if cwd_name:
        return cwd_name
    # Infer from entry script if available (e.g., "app.py" -> "app")
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0 and argv0 not in ("-c", "-m"):
        script_name = Path(argv0).name
        if script_name:
            return Path(script_name).stem or script_name
    return "traccia_app"


def _get_provider() -> TracerProvider:
    import traccia

    return traccia.get_tracer_provider()


def _resolve_agent_config_path() -> Optional[str]:
    """
    Locate agent_config.json for users automatically:
      1) Respect AGENT_DASHBOARD_AGENT_CONFIG if set and file exists
      2) Use ./agent_config.json from current working directory if present
      3) Try to find agent_config.json adjacent to the first non-sdk caller
    """
    env_path = os.getenv("AGENT_DASHBOARD_AGENT_CONFIG")
    if env_path:
        path = Path(env_path)
        if path.exists():
            return str(path.resolve())

    cwd_path = Path.cwd() / "agent_config.json"
    if cwd_path.exists():
        return str(cwd_path.resolve())

    try:
        for frame in inspect.stack():
            frame_path = Path(frame.filename)
            # Skip SDK internal files
            if "traccia" in frame_path.parts:
                continue
            candidate = frame_path.parent / "agent_config.json"
            if candidate.exists():
                return str(candidate.resolve())
    except Exception:
        return None
    return None


def _resolve_debug(cli_value: Optional[bool]) -> bool:
    """Explicit > TRACCIA_DEBUG > AGENT_DASHBOARD_DEBUG (legacy) > False."""
    if cli_value is not None:
        return bool(cli_value)
    raw = sdk_config.get_env_value("debug")
    if raw is None:
        return False
    return sdk_config.env_bool(raw)


def _resolve_tenant_id(cli_value: Optional[str]) -> str:
    return (
        cli_value
        or os.getenv("AGENT_DASHBOARD_TENANT_ID")
        or "default-tenant"
    )


def _resolve_project_id(cli_value: Optional[str]) -> str:
    return cli_value or os.getenv("AGENT_DASHBOARD_PROJECT_ID") or "default-project"


def _is_traccia_endpoint(url: Optional[str]) -> bool:
    """True for no endpoint (the Traccia default) or a Traccia-hosted one."""
    if not url:
        return True
    host = (urlparse(url).hostname or "").lower()
    return host == "traccia.ai" or host.endswith(".traccia.ai")


def _warn_no_api_key() -> None:
    logging.getLogger(__name__).warning(
        "Traccia: no API key set, so traces stay on this machine and are not sent to Traccia. "
        "Set TRACCIA_API_KEY (or init(api_key=...)) to send them."
    )


def _combine_exporters(primary, secondary):
    if primary is None:
        return secondary
    if secondary is None:
        return primary

    class _Multi:
        def export(self, spans):
            ok1 = primary.export(spans)
            ok2 = secondary.export(spans)
            return ok1 and ok2

        def shutdown(self):
            for exp in (primary, secondary):
                if hasattr(exp, "shutdown"):
                    try:
                        exp.shutdown()
                    except Exception:
                        import logging
                        logging.getLogger(__name__).exception("Exporter shutdown failed")

    return _Multi()


class _CallerOwnedExporter:
    """An exporter passed to start_tracing(); the caller decides when to shut it down."""

    def __init__(self, exporter) -> None:
        self.exporter = exporter

    def export(self, spans):
        return self.exporter.export(spans)


class _CallerOwnedSpanExporter:
    """The OTel exporter inside a caller's OTLPExporter, as OTel's BatchSpanProcessor sees it."""

    def __init__(self, exporter) -> None:
        self.exporter = exporter

    def export(self, spans):
        return self.exporter.export(spans)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self.exporter.force_flush(timeout_millis)

    def shutdown(self) -> None:
        # The caller decides when to shut it down.
        pass


_pricing_refresh_stop: Optional[threading.Event] = None
_pricing_refresh_thread: Optional[threading.Thread] = None


def _start_pricing_refresh(cost_processor: Optional[CostAnnotatingProcessor], override, interval: Optional[int]) -> None:
    global _pricing_refresh_stop, _pricing_refresh_thread
    if not cost_processor or not interval or interval <= 0:
        return
    _pricing_refresh_stop = threading.Event()

    def _loop():
        while not _pricing_refresh_stop.is_set():
            time.sleep(interval)
            if _pricing_refresh_stop.is_set():
                break
            try:
                table, source, generated_at = pricing_config.load_pricing_with_source(override)
                cost_processor.update_pricing_table(
                    table, pricing_source=source, pricing_generated_at=generated_at,
                    pricing_source_ref=pricing_config.active_source_ref(),
                )
                # Keep the process-level resolver in sync so the OpenAI Agents
                # integration metric path also picks up the refreshed pricing.
                try:
                    from traccia.cost_resolver import get_resolver
                    get_resolver().update(table, source, generated_at)
                except Exception:
                    pass
            except Exception:
                continue

    _pricing_refresh_thread = threading.Thread(target=_loop, daemon=True)
    _pricing_refresh_thread.start()


def _stop_pricing_refresh() -> None:
    if _pricing_refresh_stop:
        _pricing_refresh_stop.set()
    if _pricing_refresh_thread:
        _pricing_refresh_thread.join(timeout=1)


def _initialize_metrics(
    endpoint: Optional[str],
    api_key: Optional[str],
    metrics_endpoint: Optional[str],
    metrics_sample_rate: float,
    service_name: str,
    agent_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    env: Optional[str] = None,
    service_role: Optional[str] = None,
) -> None:
    """Initialize OpenTelemetry MeterProvider and metrics."""
    try:
        from opentelemetry import metrics
        from opentelemetry.sdk.metrics import MeterProvider, Histogram
        from opentelemetry.sdk.metrics.export import (
            PeriodicExportingMetricReader,
            AggregationTemporality,
        )
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.sdk.resources import Resource
    except ImportError:
        import logging
        logging.getLogger(__name__).warning(
            "OpenTelemetry metrics SDK not installed. Metrics disabled. "
            "Install with: pip install opentelemetry-sdk opentelemetry-exporter-otlp-proto-http"
        )
        return

    # Determine metrics endpoint: default to {traces_base}/v2/metrics
    if not metrics_endpoint:
        if endpoint:
            base = endpoint.rstrip("/")
            if base.endswith(("/v1/traces", "/v2/traces")):
                base = base[:-len("/v1/traces")]
            metrics_endpoint = base + "/v2/metrics"
        else:
            # Use default endpoint
            metrics_endpoint = DEFAULT_OTLP_TRACE_ENDPOINT.replace("/v2/traces", "/v2/metrics")

    # Create resource with service.name and agent identity (align with traces).
    # Include traccia.service_role so that the ingestion metrics converter
    # can avoid falling back to service.name as agent_id for orchestrators.
    resource_attrs = {"service.name": service_name}
    if agent_id:
        resource_attrs["agent.id"] = agent_id
    if agent_name:
        resource_attrs["agent.name"] = agent_name
    if env:
        resource_attrs["environment"] = env
        resource_attrs["env"] = env
    if service_role:
        resource_attrs["traccia.service_role"] = service_role
    resource = Resource(attributes=resource_attrs)

    # Create OTLP metric exporter with API key
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Use DELTA temporality for histograms so that each export represents
    # a per-interval delta instead of an ever-growing cumulative sum. This
    # keeps downstream aggregations (e.g. agent_metric_totals) linear in the
    # actual number of operations instead of exploding over time.
    class _SdkOTLPMetricExporter(OTLPMetricExporter):
        """Marks each export as the SDK's own traffic, on the reader's thread too."""

        def export(self, *args, **kwargs):
            with runtime_config.sdk_traffic():
                return super().export(*args, **kwargs)

    metric_exporter = _SdkOTLPMetricExporter(
        endpoint=metrics_endpoint,
        headers=headers,
        preferred_temporality={
            Histogram: AggregationTemporality.DELTA,
        },
    )

    # Create metric reader with periodic export
    metric_reader = PeriodicExportingMetricReader(
        exporter=metric_exporter,
        export_interval_millis=5000  # Export every 5 seconds
    )

    # Create MeterProvider
    meter_provider = MeterProvider(
        resource=resource,
        metric_readers=[metric_reader]
    )
    metrics.set_meter_provider(meter_provider)

    # Create meter and standard metrics
    meter = metrics.get_meter("traccia", "1.0.0")
    standard_metrics = StandardMetrics.create_standard_metrics(meter)

    # Create metrics recorder
    recorder = MetricsRecorder(standard_metrics, sample_rate=metrics_sample_rate)
    recorder._meter = meter  # Store meter for custom metrics
    
    # Set global recorder
    set_global_recorder(recorder)

    import logging
    logging.getLogger(__name__).info(f"Metrics initialized: endpoint={metrics_endpoint}, sample_rate={metrics_sample_rate}")


def _install_integrations(
    openai_agents_flag: Optional[bool],
    crewai_flag: Optional[bool],
) -> None:
    """
    Auto-install framework integrations so that init() and start_tracing()
    behave equivalently with respect to supported frameworks.
    """
    # OpenAI Agents SDK integration
    try:
        from traccia import runtime_config as _rc
    except Exception:
        _rc = None

    # Determine OpenAI Agents enablement: explicit flag > runtime config > default True
    openai_enabled = True
    if _rc is not None:
        openai_enabled = _rc.get_config_value("openai_agents", True)
    if openai_agents_flag is not None:
        openai_enabled = bool(openai_agents_flag)

    if openai_enabled:
        try:
            from traccia.integrations.openai_agents import install as install_openai_agents
            install_openai_agents(enabled=True)
        except Exception:
            # Agents SDK not installed or error during install, skip silently
            pass

    # Determine CrewAI enablement: explicit flag > runtime config > default True
    crewai_enabled = True
    if _rc is not None:
        crewai_enabled = _rc.get_config_value("crewai", True)
    if crewai_flag is not None:
        crewai_enabled = bool(crewai_flag)

    if crewai_enabled:
        try:
            from traccia.integrations.crewai import install as install_crewai
            install_crewai(enabled=True)
        except Exception:
            # CrewAI not installed or error during install, skip silently
            pass
