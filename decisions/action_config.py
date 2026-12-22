# File: decisions/action_config.py
# Purpose: Reads the decision cost policy (config/decision_costs.yaml) and joins it with the legal action list
#          (config/legal_actions.yaml) into one checked, read-only record for the action chooser.
"""
What this file does
    The bank has seven legal actions plus "do nothing". Each one costs something: some protect money that
    fraud might take, all of them hurt an innocent customer for a number of days, and two of them need an
    analyst to approve them. This module reads the prices of that harm from config/decision_costs.yaml,
    reads the legal facts about each action (scope, in force, whether a person must approve) from
    config/legal_actions.yaml, and checks that the two files agree. It then returns one frozen record,
    a DecisionCosts, that the action chooser uses.

Why it is separate from the code that uses it
    Every number in this file comes from a config file, and every one of them is validated here. A typo in
    the config fails at load time with a message that names the bad key, instead of changing a decision
    quietly in the middle of a run.

Who may read the result
    Only code inside the decisions package. This module does not read the world, the evaluation package or
    any truth table; it reads two config files and nothing else.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import yaml

__all__ = [
    "ActionPolicy",
    "DecisionCosts",
    "load_decision_costs",
]

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_COSTS_PATH: Path = PROJECT_ROOT / "config" / "decision_costs.yaml"
DEFAULT_LEGAL_ACTIONS_PATH: Path = PROJECT_ROOT / "config" / "legal_actions.yaml"

# "no_action" is not in legal_actions.yaml, because it is not a legal power; it is the baseline of doing
# nothing. These three values are what the loader gives it when it joins the two files.
NO_ACTION_NAME: str = "no_action"
NO_ACTION_SCOPE: str = "none"

# These two actions protect the disputed amount itself, not a fixed share of the money at risk, so their
# protected_share is null in the config.
AMOUNT_DERIVED_SHARE_ACTIONS: tuple[str, ...] = ("hold_reported_amount", "lien_on_disputed_amount")

# The draft RBI rule is the only action whose expiry must not outlast its legal maximum duration.
RBI_DRAFT_ACTION: str = "temporary_debit_hold_rbi_draft"

# The two account types the bank can see. The persona behind an account is hidden truth and is never used here.
SEGMENT_NAMES: tuple[str, ...] = ("person", "shop")


class _LegalAction(NamedTuple):
    """
    Purpose:
        Holds the three legal facts the loader needs from one entry of config/legal_actions.yaml.

    Fields:
        scope: What the action touches: "amount_only", "channel_only" or "whole_account".
        in_force: True when the rule applies today, False when it is only a draft.
        approval: The requires_human_approval value, True, False, or None when the file says nothing usable.
    """

    scope: str
    in_force: bool
    approval: bool | None


@dataclass(frozen=True)
class ActionPolicy:
    """
    Purpose:
        One action with everything the chooser needs to know about it: its cost numbers from
        config/decision_costs.yaml joined with its legal facts from config/legal_actions.yaml.

    Fields:
        name: The action name, for example "lien_on_disputed_amount".
        severity_rank: Position from 0 (mildest) to the number of actions minus one (severest). Ties in
            expected harm go to the lower rank.
        protected_share: The share of the money at risk that the action keeps safe, from 0 to 1. None means
            the action protects the disputed amount itself, capped at the balance (hold and lien only).
        restriction_days: Days of restriction charged as harm to the customer. A fraction is allowed, for
            example 0.04 for a delay of about one hour.
        expiry_days: How many days the decision stands before it must be looked at again.
        case_kinds: The case kinds the action applies to, drawn from "payment" and "account".
        scope: From legal_actions.yaml: "amount_only", "channel_only" or "whole_account". "no_action" gets
            "none", because doing nothing touches no channel and no amount.
        in_force: From legal_actions.yaml: True when the rule applies today, False for a draft.
        legal_approval_value: From legal_actions.yaml: the requires_human_approval value. "no_action" gets
            False, because doing nothing needs no approval.
    """

    name: str
    severity_rank: int
    protected_share: float | None
    restriction_days: float
    expiry_days: int
    case_kinds: tuple[str, ...]
    scope: str
    in_force: bool
    legal_approval_value: bool | None


@dataclass(frozen=True)
class DecisionCosts:
    """
    Purpose:
        The whole checked cost policy: the three prices, the per-segment weights, one ActionPolicy per
        action, the minimum counts an action needs, and the two lists that limit who may receive what.

    Fields:
        fraud_loss_per_rupee: Harm weight of one rupee lost to fraud. 1.0 keeps both sides of the comparison
            in rupees.
        restriction_day_cost_paise: Cost of one full restriction-day for an innocent customer, in paise.
        analyst_cost_paise: Cost of one analyst approval task, in paise.
        segment_weights: Harm multiplier per account type the bank can see ("person", "shop").
        bank_account_type_segments: Maps the bank's account product type ("savings", "current") to a
            segment_weights key ("person", "shop").
        actions: Every action by name, including "no_action".
        min_complaints_for_suspend: Complaints an account needs before its digital services may be suspended.
        min_complaints_for_freeze: Complaints an account needs before it may be frozen.
        min_mule_probability_for_freeze: Model probability an account needs before it may be frozen.
        approval_task_actions: Actions that create an analyst approval task instead of acting at once.
        shop_allowed_scopes: The most a shop account may receive, as a set of allowed scopes.
        shop_exempt_actions: Actions the A2 shop scope limit does not apply to, because they restrict
            nothing on the customer's use of money.
        payment_actions_on_account_cases_need_no_complaints: True when a payment-level warning or delay may
            answer an account case only if that case has no complaints.

    Constraints:
        Frozen: the chooser may read it and must never change it.
    """

    fraud_loss_per_rupee: float
    restriction_day_cost_paise: int
    analyst_cost_paise: int
    segment_weights: dict[str, float]
    bank_account_type_segments: dict[str, str]
    actions: dict[str, ActionPolicy]
    min_complaints_for_suspend: int
    min_complaints_for_freeze: int
    min_mule_probability_for_freeze: float
    approval_task_actions: tuple[str, ...]
    shop_allowed_scopes: tuple[str, ...]
    shop_exempt_actions: tuple[str, ...]
    payment_actions_on_account_cases_need_no_complaints: bool


def _read_mapping(path: Path, file_name: str) -> dict[str, Any]:
    """
    Purpose:
        Reads one YAML file and returns it as a dictionary, refusing anything that is not a mapping.

    Inputs:
        path: The file to read.
        file_name: The name used in error messages, for example "config/decision_costs.yaml".

    Returns:
        The parsed file as a dictionary.

    Side effects / errors:
        Raises FileNotFoundError when the file does not exist.
        Raises ValueError when the root of the file is not a mapping.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{file_name} not found at {path}")

    with open(path, "r", encoding="utf-8") as handle:
        parsed: Any = yaml.safe_load(handle)

    if not isinstance(parsed, dict):
        raise ValueError(f"{file_name}: the top of the file must be a mapping, got {type(parsed).__name__}")
    return parsed


def _require_mapping(container: dict[str, Any], key: str, file_name: str) -> dict[str, Any]:
    """
    Purpose:
        Returns one block of a config file and refuses anything that is not a mapping.

    Inputs:
        container: The block that should hold the key.
        key: The key to look up, for example "money" or "actions".
        file_name: The name used in error messages.

    Returns:
        The block as a dictionary.

    Side effects / errors:
        Raises ValueError naming the key when it is missing, empty or not a mapping.
    """
    if key not in container:
        raise ValueError(f"{file_name}: missing '{key}' block")
    block = container[key]
    if not isinstance(block, dict) or not block:
        raise ValueError(f"{file_name}: '{key}' must be a non-empty mapping")
    return block


def _labelled_value(blocks: dict[str, Any], key: str, file_name: str) -> Any:
    """
    Purpose:
        Returns the raw "value" of one labelled block and checks that the block carries its label, reason and
        derived_from, so no number can enter the system without saying where it came from.

    Inputs:
        blocks: The dictionary that should hold the labelled block.
        key: The key of the labelled block, for example "restriction_day_cost_paise".
        file_name: The name used in error messages.

    Returns:
        The untouched "value" of the block; the caller decides which types it accepts.

    Side effects / errors:
        Raises ValueError naming the key when the block is missing, when label, reason or derived_from is
        missing or empty, or when the block has no "value".
    """
    if key not in blocks:
        raise ValueError(f"{file_name}: missing '{key}' block")
    block = blocks[key]
    if not isinstance(block, dict):
        raise ValueError(f"{file_name}: '{key}' must be a labelled block with label, value, reason and derived_from")

    for field_name in ("label", "reason", "derived_from"):
        text = block.get(field_name)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{file_name}: '{key}' is missing a non-empty '{field_name}'")
    if "value" not in block:
        raise ValueError(f"{file_name}: '{key}' is missing 'value'")
    return block["value"]


def _number_from_block(blocks: dict[str, Any], key: str, file_name: str) -> float:
    """
    Purpose:
        Reads one labelled number block and returns it as a float. True and False are refused, because the
        loader must never treat a flag as a number.

    Inputs:
        blocks: The dictionary that should hold the labelled block.
        key: The key of the labelled block.
        file_name: The name used in error messages.

    Returns:
        The value as a float.

    Side effects / errors:
        Raises ValueError naming the key when the value is not a real number.
    """
    value = _labelled_value(blocks, key, file_name)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{file_name}: '{key}' must be a number, got {value!r}")
    return float(value)


def _whole_number_from_block(blocks: dict[str, Any], key: str, file_name: str) -> int:
    """
    Purpose:
        Reads one labelled number block that must hold a whole number, such as a rank or a day count.

    Inputs:
        blocks: The dictionary that should hold the labelled block.
        key: The key of the labelled block.
        file_name: The name used in error messages.

    Returns:
        The value as an int.

    Side effects / errors:
        Raises ValueError naming the key when the value is not a whole number.
    """
    value = _labelled_value(blocks, key, file_name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{file_name}: '{key}' must be a whole number, got {value!r}")
    return value


def _flag_from_block(blocks: dict[str, Any], key: str, file_name: str) -> bool:
    """
    Purpose:
        Reads one labelled block whose value must be true or false, such as an on/off policy flag. A number
        is refused, because 1 and 0 are not the same statement as true and false.

    Inputs:
        blocks: The dictionary that should hold the labelled block.
        key: The key of the labelled block.
        file_name: The name used in error messages.

    Returns:
        The value as a bool.

    Side effects / errors:
        Raises ValueError naming the key when the value is not true or false.
    """
    value = _labelled_value(blocks, key, file_name)
    if not isinstance(value, bool):
        raise ValueError(f"{file_name}: '{key}' must be true or false, got {value!r}")
    return value


def _share_from_block(blocks: dict[str, Any], key: str, file_name: str) -> float | None:
    """
    Purpose:
        Reads one protected_share block. A null value means "no fixed share applies" and is returned as None;
        any other value must be a real number.

    Inputs:
        blocks: The dictionary that should hold the `protected_share` block.
        key: The key of the labelled block, normally "protected_share".
        file_name: The name used in error messages.

    Returns:
        The share as a float, or None when the block says the action protects the disputed amount itself.

    Side effects / errors:
        Raises ValueError naming the key when the value is neither null nor a number.
    """
    value = _labelled_value(blocks, key, file_name)
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{file_name}: '{key}' must be a share or null, got {value!r}")
    return float(value)


def _read_case_kinds(blocks: dict[str, Any], file_name: str, action_name: str) -> tuple[str, ...]:
    """
    Purpose:
        Reads the case_kinds list of one action, which says whether the action may be used on a payment or on
        an account.

    Inputs:
        blocks: The dictionary of one action from config/decision_costs.yaml.
        file_name: The name used in error messages.
        action_name: The action name, used to start the message.

    Returns:
        The case kinds as a tuple of strings, in file order.

    Side effects / errors:
        Raises ValueError naming case_kinds when it is missing, empty, or not a list of non-empty strings.
    """
    raw_kinds = blocks.get("case_kinds")
    if not isinstance(raw_kinds, list) or not raw_kinds:
        raise ValueError(f"{file_name}: actions.{action_name}.case_kinds must be a non-empty list")
    kinds: list[str] = []
    for raw_kind in raw_kinds:
        if not isinstance(raw_kind, str) or not raw_kind.strip():
            raise ValueError(f"{file_name}: actions.{action_name}.case_kinds must hold non-empty names")
        kinds.append(raw_kind.strip())
    return tuple(kinds)


def _read_name_list(container: dict[str, Any], key: str, file_name: str) -> tuple[str, ...]:
    """
    Purpose:
        Reads one plain list of names, such as approval_task_actions or shop_allowed_scopes.

    Inputs:
        container: The top-level dictionary of config/decision_costs.yaml.
        key: The key of the list.
        file_name: The name used in error messages.

    Returns:
        The names as a tuple, in file order.

    Side effects / errors:
        Raises ValueError naming the key when it is missing, empty, or not a list of non-empty strings.
    """
    raw_names = container.get(key)
    if not isinstance(raw_names, list) or not raw_names:
        raise ValueError(f"{file_name}: '{key}' must be a non-empty list")
    names: list[str] = []
    for raw_name in raw_names:
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"{file_name}: '{key}' must hold non-empty names")
        names.append(raw_name.strip())
    return tuple(names)


def _read_legal_actions(path: Path) -> dict[str, _LegalAction]:
    """
    Purpose:
        Reads config/legal_actions.yaml and keeps the three facts the chooser joins on: scope, in force, and
        the requires_human_approval value. Every other block in that file stays where it is, because other
        modules pin its shape.

    Inputs:
        path: The path of config/legal_actions.yaml.

    Returns:
        A dictionary from action name to _LegalAction.

    Side effects / errors:
        Raises FileNotFoundError when the file is missing.
        Raises ValueError naming the action and field when scope, in_force or requires_human_approval is
        missing or of the wrong type.
    """
    file_name = "config/legal_actions.yaml"
    raw_legal = _read_mapping(path, file_name)
    raw_actions = _require_mapping(raw_legal, "actions", file_name)

    legal_actions: dict[str, _LegalAction] = {}
    for action_name, entry in raw_actions.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{file_name}: actions.{action_name} must be a mapping")

        scope = entry.get("scope")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError(f"{file_name}: actions.{action_name}.scope is missing or empty")

        in_force = entry.get("in_force")
        if not isinstance(in_force, bool):
            raise ValueError(f"{file_name}: actions.{action_name}.in_force must be true or false")

        approval_block = entry.get("requires_human_approval")
        if not isinstance(approval_block, dict) or "value" not in approval_block:
            raise ValueError(f"{file_name}: actions.{action_name}.requires_human_approval must hold a 'value'")
        raw_approval = approval_block["value"]
        approval: bool | None
        if raw_approval is None:
            approval = None
        elif isinstance(raw_approval, bool):
            approval = raw_approval
        else:
            raise ValueError(
                f"{file_name}: actions.{action_name}.requires_human_approval.value must be true, false or null"
            )

        legal_actions[action_name] = _LegalAction(scope=scope.strip(), in_force=in_force, approval=approval)

    return legal_actions


def _check_action_names(action_names: list[str], legal_action_names: list[str]) -> None:
    """
    Purpose:
        Checks that the actions in config/decision_costs.yaml, minus "no_action", are exactly the actions in
        config/legal_actions.yaml. A missing action would leave a legal power without a cost; an extra action
        would price a power that the law file does not list.

    Inputs:
        action_names: Every action name from config/decision_costs.yaml, including "no_action".
        legal_action_names: Every action name from config/legal_actions.yaml.

    Returns:
        Nothing.

    Side effects / errors:
        Raises ValueError naming every missing and every unexpected action.
    """
    priced_names = {name for name in action_names if name != NO_ACTION_NAME}
    legal_names = set(legal_action_names)
    missing = sorted(legal_names - priced_names)
    unexpected = sorted(priced_names - legal_names)
    if missing or unexpected:
        raise ValueError(
            "config/decision_costs.yaml: actions must match config/legal_actions.yaml exactly; "
            f"missing {missing}, unexpected {unexpected}"
        )


def _check_severity_ranks(actions: dict[str, ActionPolicy]) -> None:
    """
    Purpose:
        Checks that the severity ranks are whole numbers that run from 0 to the number of actions minus one,
        with no repeats. The ranks decide which action wins an exact tie, so a gap or a repeat would make
        that decision undefined.

    Inputs:
        actions: Every ActionPolicy, keyed by name.

    Returns:
        Nothing.

    Side effects / errors:
        Raises ValueError naming severity_rank and the actions that break the range or repeat a rank.
    """
    highest_rank = len(actions) - 1
    seen_ranks: dict[int, str] = {}
    for action_name, policy in actions.items():
        if policy.severity_rank < 0 or policy.severity_rank > highest_rank:
            raise ValueError(
                f"config/decision_costs.yaml: actions.{action_name}.severity_rank is {policy.severity_rank}; "
                f"it must be from 0 to {highest_rank}"
            )
        if policy.severity_rank in seen_ranks:
            other_name = seen_ranks[policy.severity_rank]
            raise ValueError(
                f"config/decision_costs.yaml: actions.{action_name}.severity_rank {policy.severity_rank} "
                f"is already used by {other_name}"
            )
        seen_ranks[policy.severity_rank] = action_name


def _check_protected_shares(actions: dict[str, ActionPolicy]) -> None:
    """
    Purpose:
        Checks that every protected share is between 0 and 1, and that a null share appears only on the two
        actions that protect the disputed amount itself (hold and lien). A null on any other action would
        leave the harm calculation without a number.

    Inputs:
        actions: Every ActionPolicy, keyed by name.

    Returns:
        Nothing.

    Side effects / errors:
        Raises ValueError naming protected_share and the action that breaks the rule.
    """
    for action_name, policy in actions.items():
        share = policy.protected_share
        if share is None:
            if action_name not in AMOUNT_DERIVED_SHARE_ACTIONS:
                raise ValueError(
                    f"config/decision_costs.yaml: actions.{action_name}.protected_share is null; only "
                    f"{list(AMOUNT_DERIVED_SHARE_ACTIONS)} may protect the disputed amount itself"
                )
            continue
        if share < 0.0 or share > 1.0:
            raise ValueError(
                f"config/decision_costs.yaml: actions.{action_name}.protected_share is {share}; it must be "
                "from 0 to 1"
            )


def _check_days(actions: dict[str, ActionPolicy]) -> None:
    """
    Purpose:
        Checks that no action has a negative restriction length or a negative expiry length.

    Inputs:
        actions: Every ActionPolicy, keyed by name.

    Returns:
        Nothing.

    Side effects / errors:
        Raises ValueError naming restriction_days or expiry_days and the action that breaks the rule.
    """
    for action_name, policy in actions.items():
        if policy.restriction_days < 0:
            raise ValueError(
                f"config/decision_costs.yaml: actions.{action_name}.restriction_days is {policy.restriction_days}; "
                "it must be zero or more days"
            )
        if policy.expiry_days < 0:
            raise ValueError(
                f"config/decision_costs.yaml: actions.{action_name}.expiry_days is {policy.expiry_days}; "
                "it must be zero or more days"
            )


def _check_precondition_numbers(
    min_complaints_for_suspend: int,
    min_complaints_for_freeze: int,
    min_mule_probability_for_freeze: float,
) -> None:
    """
    Purpose:
        Checks that the two complaint counts are at least 1, because a precondition of zero complaints would
        make the action always available, and that the freeze probability is a real probability from 0 to 1.

    Inputs:
        min_complaints_for_suspend: Complaints needed to suspend digital services.
        min_complaints_for_freeze: Complaints needed to freeze the account.
        min_mule_probability_for_freeze: Model probability needed to freeze the account.

    Returns:
        Nothing.

    Side effects / errors:
        Raises ValueError naming the key that is out of range.
    """
    if min_complaints_for_suspend < 1:
        raise ValueError(
            f"config/decision_costs.yaml: min_complaints_for_suspend is {min_complaints_for_suspend}; "
            "it must be 1 or more"
        )
    if min_complaints_for_freeze < 1:
        raise ValueError(
            f"config/decision_costs.yaml: min_complaints_for_freeze is {min_complaints_for_freeze}; "
            "it must be 1 or more"
        )
    if min_mule_probability_for_freeze < 0.0 or min_mule_probability_for_freeze > 1.0:
        raise ValueError(
            f"config/decision_costs.yaml: min_mule_probability_for_freeze is {min_mule_probability_for_freeze}; "
            "it must be a probability from 0 to 1"
        )


def _check_bank_account_type_segments(
    bank_account_type_segments: dict[str, str],
    segment_weights: dict[str, float],
) -> None:
    """
    Purpose:
        Checks that the account product type mapping is non-empty and maps every product type to a known
        segment weight. An unknown target would leave the chooser without a harm weight.

    Inputs:
        bank_account_type_segments: Mapping from bank account type to segment name.
        segment_weights: Harm multiplier per segment name.

    Returns:
        Nothing.

    Side effects / errors:
        Raises ValueError naming bank_account_type_segments and the unknown segment.
    """
    if not bank_account_type_segments:
        raise ValueError("config/decision_costs.yaml: bank_account_type_segments must not be empty")
    for account_type, segment_name in bank_account_type_segments.items():
        if not account_type.strip() or not segment_name.strip():
            raise ValueError(
                "config/decision_costs.yaml: bank_account_type_segments must hold non-empty account type "
                "and segment names"
            )
        if segment_name not in segment_weights:
            raise ValueError(
                f"config/decision_costs.yaml: bank_account_type_segments.{account_type} is '{segment_name}', "
                "which is not a segment_weights key"
            )


def _check_segment_weights(segment_weights: dict[str, float]) -> None:
    """
    Purpose:
        Checks that both bank-visible account types have a weight, and that every weight is above zero. A zero
        weight would say that blocking that account type harms nobody.

    Inputs:
        segment_weights: Harm multiplier per account type.

    Returns:
        Nothing.

    Side effects / errors:
        Raises ValueError naming the missing or non-positive segment weight.
    """
    for segment_name in SEGMENT_NAMES:
        if segment_name not in segment_weights:
            raise ValueError(f"config/decision_costs.yaml: segment_weights.{segment_name} is missing")
    for segment_name, weight in segment_weights.items():
        if weight <= 0.0:
            raise ValueError(
                f"config/decision_costs.yaml: segment_weights.{segment_name} is {weight}; it must be above zero"
            )


def _check_approval_and_scope_lists(
    approval_task_actions: tuple[str, ...],
    shop_allowed_scopes: tuple[str, ...],
    action_names: list[str],
    legal_scopes: set[str],
) -> None:
    """
    Purpose:
        Checks that the two limiting lists name things that exist: every approval task action must be a known
        action, and every allowed shop scope must be a real scope.

    Inputs:
        approval_task_actions: Actions that create an approval task.
        shop_allowed_scopes: Scopes a shop account may receive.
        action_names: Every known action name.
        legal_scopes: Every scope used in config/legal_actions.yaml.

    Returns:
        Nothing.

    Side effects / errors:
        Raises ValueError naming the unknown action or scope.
    """
    known_actions = set(action_names)
    for action_name in approval_task_actions:
        if action_name not in known_actions:
            raise ValueError(
                f"config/decision_costs.yaml: approval_task_actions names unknown action '{action_name}'"
            )
    known_scopes = legal_scopes | {NO_ACTION_SCOPE}
    for scope_name in shop_allowed_scopes:
        if scope_name not in known_scopes:
            raise ValueError(f"config/decision_costs.yaml: shop_allowed_scopes names unknown scope '{scope_name}'")


def _check_shop_exempt_actions(shop_exempt_actions: tuple[str, ...], action_names: list[str]) -> None:
    """
    Purpose:
        Checks that every action exempt from the A2 shop limit is a known action. An unknown name would exempt
        nothing and would hide a typo, so it is refused.

    Inputs:
        shop_exempt_actions: Actions the A2 shop scope limit does not apply to.
        action_names: Every known action name.

    Returns:
        Nothing.

    Side effects / errors:
        Raises ValueError naming the unknown action.
    """
    known_actions = set(action_names)
    for action_name in shop_exempt_actions:
        if action_name not in known_actions:
            raise ValueError(
                f"config/decision_costs.yaml: shop_exempt_actions names unknown action '{action_name}'"
            )


def _check_rbi_draft_expiry(actions: dict[str, ActionPolicy], legal_actions_block: dict[str, Any]) -> None:
    """
    Purpose:
        Checks that the draft RBI hold expires exactly at its legal maximum duration. The draft rule allows a
        hold of at most 60 days, so a longer expiry would claim a power the law does not give.

    Inputs:
        actions: Every ActionPolicy, keyed by name.
        legal_actions_block: The "actions" block of config/legal_actions.yaml, read for max_duration_days.

    Returns:
        Nothing.

    Side effects / errors:
        Raises ValueError naming expiry_days when the two numbers differ, and naming max_duration_days when
        the legal file has no usable maximum for that action.
    """
    policy = actions[RBI_DRAFT_ACTION]
    legal_entry = legal_actions_block.get(RBI_DRAFT_ACTION)
    if not isinstance(legal_entry, dict):
        raise ValueError(f"config/legal_actions.yaml: actions.{RBI_DRAFT_ACTION} is missing")
    duration_block = legal_entry.get("max_duration_days")
    if not isinstance(duration_block, dict) or "value" not in duration_block:
        raise ValueError(f"config/legal_actions.yaml: actions.{RBI_DRAFT_ACTION}.max_duration_days must hold a value")
    legal_maximum = duration_block["value"]
    if not isinstance(legal_maximum, (int, float)) or isinstance(legal_maximum, bool):
        raise ValueError(
            f"config/legal_actions.yaml: actions.{RBI_DRAFT_ACTION}.max_duration_days.value must be a number"
        )
    if policy.expiry_days != legal_maximum:
        raise ValueError(
            f"config/decision_costs.yaml: actions.{RBI_DRAFT_ACTION}.expiry_days is {policy.expiry_days}; it must "
            f"equal max_duration_days {legal_maximum} from config/legal_actions.yaml"
        )


def load_decision_costs(
    costs_path: Path | str | None = None,
    legal_actions_path: Path | str | None = None,
) -> DecisionCosts:
    """
    Purpose:
        Loads the cost policy, joins it with the legal action list, checks every rule, and returns one frozen
        record for the action chooser.

    Inputs:
        costs_path: The path of config/decision_costs.yaml. None means the committed file.
        legal_actions_path: The path of config/legal_actions.yaml. None means the committed file.

    Key logic:
        1. Reads both YAML files and refuses anything that is not a mapping.
        2. Reads the three money prices, the two segment weights and the three precondition numbers, each
           from its labelled block.
        3. Reads every action's rank, share, restriction days, expiry days and case kinds.
        4. Reads scope, in force and the approval value from legal_actions.yaml. "no_action" gets scope
           "none", in force True and approval False, because it is not a legal power and needs no approval.
        5. Validates: the action sets match, ranks are unique and run from 0, shares are in range or null
           only for hold and lien, days are not negative, the freeze probability is a probability, segment
           weights are positive, the limiting lists name known actions and scopes, the A2 exemption list names
           known actions, the account payment-action flag is true or false, and the RBI draft expiry equals
           its legal maximum duration.
        6. Builds the frozen records.

    Returns:
        DecisionCosts with all eight actions.

    Side effects / errors:
        Raises FileNotFoundError when either file is missing.
        Raises ValueError, always naming the offending key, when any read or check fails.

    Constraints:
        Pure function apart from reading the two files; it never writes, and it holds no global state.
        Complexity: O(number of actions), with a single pass over each block of the two files.
    """
    resolved_costs_path = DEFAULT_COSTS_PATH if costs_path is None else Path(costs_path)
    resolved_legal_path = DEFAULT_LEGAL_ACTIONS_PATH if legal_actions_path is None else Path(legal_actions_path)
    costs_file = "config/decision_costs.yaml"

    raw_costs = _read_mapping(resolved_costs_path, costs_file)
    raw_legal = _read_mapping(resolved_legal_path, "config/legal_actions.yaml")
    legal_actions_block = _require_mapping(raw_legal, "actions", "config/legal_actions.yaml")
    legal_actions = _read_legal_actions(resolved_legal_path)

    money_block = _require_mapping(raw_costs, "money", costs_file)
    fraud_loss_per_rupee = _number_from_block(money_block, "fraud_loss_per_rupee", costs_file)
    restriction_day_cost_paise = _whole_number_from_block(money_block, "restriction_day_cost_paise", costs_file)
    analyst_cost_paise = _whole_number_from_block(money_block, "analyst_cost_paise", costs_file)

    raw_segment_weights = _require_mapping(raw_costs, "segment_weights", costs_file)
    segment_weights: dict[str, float] = {}
    for segment_name in raw_segment_weights:
        segment_weights[segment_name] = _number_from_block(raw_segment_weights, segment_name, costs_file)

    raw_bank_account_type_segments = _labelled_value(raw_costs, "bank_account_type_segments", costs_file)
    if not isinstance(raw_bank_account_type_segments, dict):
        raise ValueError(f"{costs_file}: 'bank_account_type_segments' must be a mapping")
    bank_account_type_segments: dict[str, str] = {}
    for raw_account_type, raw_segment_name in raw_bank_account_type_segments.items():
        if not isinstance(raw_account_type, str) or not isinstance(raw_segment_name, str):
            raise ValueError(
                f"{costs_file}: 'bank_account_type_segments' must map strings to strings, "
                f"got {raw_account_type!r}: {raw_segment_name!r}"
            )
        bank_account_type_segments[raw_account_type] = raw_segment_name

    raw_actions = _require_mapping(raw_costs, "actions", costs_file)
    action_policies: dict[str, ActionPolicy] = {}
    for action_name, action_blocks in raw_actions.items():
        if not isinstance(action_blocks, dict):
            raise ValueError(f"{costs_file}: actions.{action_name} must be a mapping of labelled blocks")
        severity_rank = _whole_number_from_block(action_blocks, "severity_rank", costs_file)
        protected_share = _share_from_block(action_blocks, "protected_share", costs_file)
        restriction_days = _number_from_block(action_blocks, "restriction_days", costs_file)
        expiry_days = _whole_number_from_block(action_blocks, "expiry_days", costs_file)
        case_kinds = _read_case_kinds(action_blocks, costs_file, action_name)

        if action_name == NO_ACTION_NAME:
            scope = NO_ACTION_SCOPE
            in_force = True
            approval: bool | None = False
        else:
            legal_action = legal_actions.get(action_name)
            if legal_action is None:
                raise ValueError(f"{costs_file}: actions.{action_name} has no entry in config/legal_actions.yaml")
            scope = legal_action.scope
            in_force = legal_action.in_force
            approval = legal_action.approval

        action_policies[action_name] = ActionPolicy(
            name=action_name,
            severity_rank=severity_rank,
            protected_share=protected_share,
            restriction_days=restriction_days,
            expiry_days=expiry_days,
            case_kinds=case_kinds,
            scope=scope,
            in_force=in_force,
            legal_approval_value=approval,
        )

    raw_preconditions = _require_mapping(raw_costs, "preconditions", costs_file)
    min_complaints_for_suspend = _whole_number_from_block(
        raw_preconditions, "min_complaints_for_suspend", costs_file
    )
    min_complaints_for_freeze = _whole_number_from_block(
        raw_preconditions, "min_complaints_for_freeze", costs_file
    )
    min_mule_probability_for_freeze = _number_from_block(
        raw_preconditions, "min_mule_probability_for_freeze", costs_file
    )

    approval_task_actions = _read_name_list(raw_costs, "approval_task_actions", costs_file)
    shop_allowed_scopes = _read_name_list(raw_costs, "shop_allowed_scopes", costs_file)
    shop_exempt_actions = _read_name_list(raw_costs, "shop_exempt_actions", costs_file)
    payment_actions_on_account_cases_need_no_complaints = _flag_from_block(
        raw_costs, "payment_actions_on_account_cases_need_no_complaints", costs_file
    )

    action_names = list(action_policies.keys())
    legal_action_names = list(legal_actions.keys())
    _check_action_names(action_names, legal_action_names)
    _check_severity_ranks(action_policies)
    _check_protected_shares(action_policies)
    _check_days(action_policies)
    _check_precondition_numbers(
        min_complaints_for_suspend,
        min_complaints_for_freeze,
        min_mule_probability_for_freeze,
    )
    _check_segment_weights(segment_weights)
    _check_bank_account_type_segments(bank_account_type_segments, segment_weights)
    legal_scopes = {legal_action.scope for legal_action in legal_actions.values()}
    _check_approval_and_scope_lists(approval_task_actions, shop_allowed_scopes, action_names, legal_scopes)
    _check_shop_exempt_actions(shop_exempt_actions, action_names)
    _check_rbi_draft_expiry(action_policies, legal_actions_block)

    return DecisionCosts(
        fraud_loss_per_rupee=fraud_loss_per_rupee,
        restriction_day_cost_paise=restriction_day_cost_paise,
        analyst_cost_paise=analyst_cost_paise,
        segment_weights=segment_weights,
        bank_account_type_segments=bank_account_type_segments,
        actions=action_policies,
        min_complaints_for_suspend=min_complaints_for_suspend,
        min_complaints_for_freeze=min_complaints_for_freeze,
        min_mule_probability_for_freeze=min_mule_probability_for_freeze,
        approval_task_actions=approval_task_actions,
        shop_allowed_scopes=shop_allowed_scopes,
        shop_exempt_actions=shop_exempt_actions,
        payment_actions_on_account_cases_need_no_complaints=payment_actions_on_account_cases_need_no_complaints,
    )
