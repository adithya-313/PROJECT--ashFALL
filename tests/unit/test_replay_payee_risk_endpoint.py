# File: tests/unit/test_replay_payee_risk_endpoint.py
# Purpose: Level 19d Commit 5: the replay day-close scorer takes its Triton HTTP address from config.
"""
WHAT:
    Checks that config/account_features.yaml carries payee_risk_triton_http_url and that run_replay's
    endpoint choice uses it when no explicit override is given, while an override still wins.

WHY:
    The Triton HTTP port must not be typed into code. The address is published by docker-compose and
    read here through the same production functions the replay driver uses.
"""

import dataclasses

import pytest

from features.account_keys import load_account_features_settings
from replay.runner import payee_risk_triton_endpoint


def test_payee_risk_triton_http_url_loads_from_config() -> None:
    """Verifies the configured Triton HTTP address is loaded from account_features.yaml."""
    settings = load_account_features_settings()

    assert settings.payee_risk_triton_http_url == "localhost:8003"


def test_replay_with_scoring_on_uses_the_configured_address_without_override() -> None:
    """Verifies that scoring-on replay with no override scores against the config address."""
    settings = load_account_features_settings()

    assert payee_risk_triton_endpoint(None, settings) == settings.payee_risk_triton_http_url


def test_an_explicit_endpoint_overrides_the_configured_address() -> None:
    """Verifies an explicitly passed endpoint replaces the configured one."""
    settings = load_account_features_settings()

    assert payee_risk_triton_endpoint("localhost:9999", settings) == "localhost:9999"


def test_no_override_and_no_configured_address_raises() -> None:
    """Verifies an empty address is refused instead of being replaced by a guessed one."""
    settings = dataclasses.replace(
        load_account_features_settings(), payee_risk_triton_http_url=""
    )

    with pytest.raises(ValueError, match="payee_risk_triton_http_url"):
        payee_risk_triton_endpoint(None, settings)
