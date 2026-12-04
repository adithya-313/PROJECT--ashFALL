# File: tests/unit/test_console_switches.py
# Purpose: Proves the committed what-if switch mapping only uses real feature names, and that the decision detail
# surfaces only the switches whose feature the loaded model uses.

import pytest

from api.v1.console_service import load_console_what_if_switches, switches_for_features
from features.feature_log import canonical_feature_names


def test_every_switch_feature_is_canonical() -> None:
    switches = load_console_what_if_switches()
    canonical = set(canonical_feature_names())
    assert switches, "the switch mapping must not be empty"
    for switch in switches:
        assert switch["feature"] in canonical, switch["feature"]


@pytest.mark.needs_dvc
def test_every_switch_feature_is_in_real_feature_order() -> None:
    import yaml

    order = yaml.safe_load(open("config/mule_payment_feature_order.yaml"))["features"]
    order_set = set(order)
    for switch in load_console_what_if_switches():
        assert switch["feature"] in order_set, switch["feature"]


def test_switches_filter_by_scorer_feature_names() -> None:
    all_switches = load_console_what_if_switches()
    assert all_switches, "need at least one switch"
    dropped_feature = all_switches[0]["feature"]
    remaining_features = [s["feature"] for s in all_switches[1:]]
    # A scorer whose feature_names omits the first mapped feature must not offer that switch.
    filtered = switches_for_features(remaining_features)
    filtered_features = {switch.feature for switch in filtered}
    assert dropped_feature not in filtered_features
    for switch in filtered:
        assert switch.feature in remaining_features

