# File: tests/unit/decisions/test_action_config.py
# Purpose: Unit tests for the decision cost loader. They load the committed files once, and then break one
#          rule at a time in a copy of the config, to prove that each check rejects its own mistake.
"""
What these tests check
    decisions.action_config.load_decision_costs joins config/decision_costs.yaml with
    config/legal_actions.yaml. These tests prove two things:

    1. The committed pair loads, and the joined values are the ones the architect ruled on.
    2. Each validation rule really fires. For every rule, a copy of the cost file is changed in the one way
       that breaks that rule, written to a temporary folder, and loaded. The loader must raise a ValueError
       whose message names the broken key.

How to run
    py -3.12 -m pytest tests/unit/decisions/test_action_config.py -q -p no:cacheprovider
"""

from pathlib import Path
from typing import Any

import pytest
import yaml

from decisions.action_config import DecisionCosts, load_decision_costs

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
COSTS_PATH: Path = PROJECT_ROOT / "config" / "decision_costs.yaml"
LEGAL_ACTIONS_PATH: Path = PROJECT_ROOT / "config" / "legal_actions.yaml"


def _costs_data() -> dict[str, Any]:
    """
    Purpose:
        Reads the committed cost file into a plain dictionary that a test may change on purpose.

    Returns:
        The parsed YAML of config/decision_costs.yaml.

    Side effects / errors:
        Raises FileNotFoundError when the committed file is missing, which would itself be a failure.
    """
    with open(COSTS_PATH, "r", encoding="utf-8") as handle:
        data: Any = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{COSTS_PATH} must hold a mapping")
    return data


def _load_broken_costs(broken_data: dict[str, Any], tmp_path: Path) -> DecisionCosts:
    """
    Purpose:
        Writes a broken copy of the cost file into the temporary folder and loads it against the real,
        unchanged legal action file.

    Inputs:
        broken_data: The cost dictionary with exactly one rule broken.
        tmp_path: The pytest temporary folder for this test.

    Returns:
        The loaded DecisionCosts; a working check raises before this is returned.

    Side effects / errors:
        Writes one file inside tmp_path and calls the real loader.
    """
    broken_path = tmp_path / "decision_costs.yaml"
    broken_path.write_text(yaml.dump(broken_data, sort_keys=False), encoding="utf-8")
    return load_decision_costs(broken_path, LEGAL_ACTIONS_PATH)


def test_committed_files_load_and_join() -> None:
    """The committed cost file and legal action file load into one record with the ruled values."""
    costs = load_decision_costs()

    assert sorted(costs.actions) == [
        "full_account_freeze",
        "hold_reported_amount",
        "lien_on_disputed_amount",
        "no_action",
        "pre_payment_warning",
        "short_payment_delay",
        "suspend_digital_services",
        "temporary_debit_hold_rbi_draft",
    ]
    assert sorted(policy.severity_rank for policy in costs.actions.values()) == list(range(8))

    assert costs.fraud_loss_per_rupee == 1.0
    assert costs.restriction_day_cost_paise == 50000
    assert costs.analyst_cost_paise == 30000
    assert costs.segment_weights == {"person": 1.0, "shop": 2.0}
    assert costs.bank_account_type_segments == {"savings": "person", "current": "shop"}

    # The legal facts must come from legal_actions.yaml, not from the cost file.
    freeze = costs.actions["full_account_freeze"]
    assert freeze.scope == "whole_account"
    assert freeze.in_force is True
    assert freeze.legal_approval_value is True

    rbi_draft = costs.actions["temporary_debit_hold_rbi_draft"]
    assert rbi_draft.scope == "amount_only"
    assert rbi_draft.in_force is False
    assert rbi_draft.legal_approval_value is False
    assert rbi_draft.expiry_days == 60

    # "no_action" has no legal entry, so the loader gives it the three values it needs.
    no_action = costs.actions["no_action"]
    assert no_action.scope == "none"
    assert no_action.in_force is True
    assert no_action.legal_approval_value is False
    assert no_action.protected_share == 0.0

    # Hold and lien protect the disputed amount itself, so they carry no fixed share.
    assert costs.actions["hold_reported_amount"].protected_share is None
    assert costs.actions["lien_on_disputed_amount"].protected_share is None
    assert costs.actions["lien_on_disputed_amount"].restriction_days == 30.0

    assert costs.min_complaints_for_suspend == 2
    assert costs.min_complaints_for_freeze == 2
    assert costs.min_mule_probability_for_freeze == 0.9
    assert costs.approval_task_actions == ("temporary_debit_hold_rbi_draft", "full_account_freeze")
    assert costs.shop_allowed_scopes == ("amount_only",)
    assert costs.shop_exempt_actions == ("pre_payment_warning", "short_payment_delay")
    assert costs.payment_actions_on_account_cases_need_no_complaints is True

    # Ruling A' made a warning small but not free.
    assert costs.actions["pre_payment_warning"].restriction_days == 0.01
    assert costs.actions["short_payment_delay"].restriction_days == 0.04


def test_action_set_must_match_legal_actions(tmp_path: Path) -> None:
    """A legal action with no cost entry is refused, and the missing name is in the message."""
    broken_data = _costs_data()
    del broken_data["actions"]["full_account_freeze"]

    with pytest.raises(ValueError) as error_info:
        _load_broken_costs(broken_data, tmp_path)

    assert "full_account_freeze" in str(error_info.value)


def test_severity_ranks_must_be_unique(tmp_path: Path) -> None:
    """Two actions with the same severity rank are refused, because a tie could not be broken."""
    broken_data = _costs_data()
    broken_data["actions"]["suspend_digital_services"]["severity_rank"]["value"] = 0

    with pytest.raises(ValueError) as error_info:
        _load_broken_costs(broken_data, tmp_path)

    assert "severity_rank" in str(error_info.value)


def test_protected_share_must_be_a_share(tmp_path: Path) -> None:
    """A protected share above 1 is refused, because more than all the money cannot be protected."""
    broken_data = _costs_data()
    broken_data["actions"]["suspend_digital_services"]["protected_share"]["value"] = 1.5

    with pytest.raises(ValueError) as error_info:
        _load_broken_costs(broken_data, tmp_path)

    assert "protected_share" in str(error_info.value)


def test_null_share_is_only_allowed_for_hold_and_lien(tmp_path: Path) -> None:
    """A null protected share on a channel action is refused, because its harm needs a number."""
    broken_data = _costs_data()
    broken_data["actions"]["suspend_digital_services"]["protected_share"]["value"] = None

    with pytest.raises(ValueError) as error_info:
        _load_broken_costs(broken_data, tmp_path)

    assert "protected_share" in str(error_info.value)


def test_days_must_not_be_negative(tmp_path: Path) -> None:
    """A negative expiry length is refused, because a decision cannot expire before it is made."""
    broken_data = _costs_data()
    broken_data["actions"]["full_account_freeze"]["expiry_days"]["value"] = -1

    with pytest.raises(ValueError) as error_info:
        _load_broken_costs(broken_data, tmp_path)

    assert "expiry_days" in str(error_info.value)


def test_freeze_probability_must_be_a_probability(tmp_path: Path) -> None:
    """A freeze probability above 1 is refused, because it is not a probability."""
    broken_data = _costs_data()
    broken_data["preconditions"]["min_mule_probability_for_freeze"]["value"] = 1.5

    with pytest.raises(ValueError) as error_info:
        _load_broken_costs(broken_data, tmp_path)

    assert "min_mule_probability_for_freeze" in str(error_info.value)


def test_segment_weight_must_be_above_zero(tmp_path: Path) -> None:
    """A zero segment weight is refused, because it would say the harm to that segment is nothing."""
    broken_data = _costs_data()
    broken_data["segment_weights"]["shop"]["value"] = 0.0

    with pytest.raises(ValueError) as error_info:
        _load_broken_costs(broken_data, tmp_path)

    assert "segment_weights" in str(error_info.value)


def test_bank_account_type_segments_must_name_segment_weight_keys(tmp_path: Path) -> None:
    """An account type mapped to a segment with no harm weight is refused."""
    broken_data = _costs_data()
    broken_data["bank_account_type_segments"]["value"]["current"] = "business"

    with pytest.raises(ValueError) as error_info:
        _load_broken_costs(broken_data, tmp_path)

    assert "bank_account_type_segments" in str(error_info.value)
    assert "business" in str(error_info.value)


def test_approval_task_actions_must_name_known_actions(tmp_path: Path) -> None:
    """An approval task list that names an unknown action is refused."""
    broken_data = _costs_data()
    broken_data["approval_task_actions"] = ["full_account_freeze", "made_up_action"]

    with pytest.raises(ValueError) as error_info:
        _load_broken_costs(broken_data, tmp_path)

    assert "approval_task_actions" in str(error_info.value)
    assert "made_up_action" in str(error_info.value)


def test_shop_allowed_scopes_must_name_known_scopes(tmp_path: Path) -> None:
    """A shop scope list that names a scope the legal file does not use is refused."""
    broken_data = _costs_data()
    broken_data["shop_allowed_scopes"] = ["branch_only"]

    with pytest.raises(ValueError) as error_info:
        _load_broken_costs(broken_data, tmp_path)

    assert "shop_allowed_scopes" in str(error_info.value)
    assert "branch_only" in str(error_info.value)


def test_shop_exempt_actions_must_name_known_actions(tmp_path: Path) -> None:
    """A shop exemption list that names an unknown action is refused."""
    broken_data = _costs_data()
    broken_data["shop_exempt_actions"] = ["pre_payment_warning", "made_up_action"]

    with pytest.raises(ValueError) as error_info:
        _load_broken_costs(broken_data, tmp_path)

    assert "shop_exempt_actions" in str(error_info.value)
    assert "made_up_action" in str(error_info.value)


def test_payment_action_flag_must_be_true_or_false(tmp_path: Path) -> None:
    """A number in the account payment-action flag is refused, because 1 is not the word true."""
    broken_data = _costs_data()
    broken_data["payment_actions_on_account_cases_need_no_complaints"]["value"] = 1

    with pytest.raises(ValueError) as error_info:
        _load_broken_costs(broken_data, tmp_path)

    assert "payment_actions_on_account_cases_need_no_complaints" in str(error_info.value)


def test_rbi_draft_expiry_must_equal_its_legal_maximum(tmp_path: Path) -> None:
    """An RBI draft expiry that differs from max_duration_days 60 is refused."""
    broken_data = _costs_data()
    broken_data["actions"]["temporary_debit_hold_rbi_draft"]["expiry_days"]["value"] = 59

    with pytest.raises(ValueError) as error_info:
        _load_broken_costs(broken_data, tmp_path)

    assert "expiry_days" in str(error_info.value)
    assert "60" in str(error_info.value)
