"""Runtime governance configuration (advanced endpoint overrides)."""

from __future__ import annotations

from typing import Optional

from traccia.config import find_config_file, load_toml_config


class GovernanceConfig:
    """Optional overrides for policy API endpoints and cache behavior."""

    status_check_endpoint: Optional[str] = None
    post_block_endpoint: Optional[str] = None
    status_cache_ttl_seconds: int = 60
    # Local fail mode override for this process (TRC-342): "open", "closed" or None
    # (follow the customer's setting in Traccia). Applies only when Traccia gives no answer.
    policy_fail_mode: Optional[str] = None


gov_config = GovernanceConfig()


def configure_governance(
    *,
    status_check_endpoint: Optional[str] = None,
    post_block_endpoint: Optional[str] = None,
    status_cache_ttl_seconds: Optional[int] = None,
    policy_fail_mode: Optional[str] = None,
    config_file: Optional[str] = None,
) -> None:
    """
    Apply governance settings from init kwargs and optional [governance] in traccia.toml.

    Endpoint overrides are advanced-only. By default, status and block URLs are derived
    from the tracing endpoint base URL.
    """
    toml_path = config_file or find_config_file()
    gov_section = {}
    if toml_path:
        try:
            toml_data = load_toml_config(toml_path)
            gov_section = toml_data.get("governance", {}) or {}
        except Exception:
            pass

    from traccia.governance import fail_mode

    # Reject an invalid override before changing endpoints or forgetting the last answer.
    mode = policy_fail_mode if policy_fail_mode is not None else gov_section.get("policy_fail_mode")
    validated_mode = fail_mode.validate_mode(mode)

    ttl = status_cache_ttl_seconds
    if ttl is None:
        ttl = gov_section.get("status_cache_ttl_seconds")
    converted_ttl = int(ttl) if ttl is not None else None

    if status_check_endpoint is None:
        status_check_endpoint = gov_section.get("status_check_endpoint") or None
    if post_block_endpoint is None:
        post_block_endpoint = gov_section.get("post_block_endpoint") or None

    if status_check_endpoint is not None:
        gov_config.status_check_endpoint = status_check_endpoint
    if post_block_endpoint is not None:
        gov_config.post_block_endpoint = post_block_endpoint
    if converted_ttl is not None:
        gov_config.status_cache_ttl_seconds = converted_ttl

    fail_mode.reset()  # a new init starts without a remembered setting
    gov_config.policy_fail_mode = validated_mode
