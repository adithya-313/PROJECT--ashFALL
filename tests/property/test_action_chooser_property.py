# File: tests/property/test_action_chooser_property.py
# Purpose: Hypothesis property tests for decisions.action_chooser. They generate many random cases and check
#          the safety rules that must hold for every one of them, not just for the hand-built example cases.
"""
What these tests check
    decisions.action_chooser.choose_action must never break seven rules, whatever case it is given:

    1. The chosen action's precondition is met.
    2. The chosen action has the lowest expected harm of every action whose precondition is met.
    3. The draft RBI hold is never chosen, because its rule is not in force.
    4. A shop account never receives a channel-wide or account-wide action, unless the action is on the
       policy's shop exemption list.
    5. A case with no complaint never gets a lien or a hold.
    6. Every choice carries eight candidates and at least one reason.
    7. An account case with at least one complaint never gets the payment-level warning or delay.

    The cases are random: kind, account type, probability, balance, payment amount, zero to four complaints with
    random police flags, and a random decision minute. The settings derandomize the run, so a failure here can
    be reproduced exactly.

How to run
    py -3.12 -m pytest tests/property/test_action_chooser_property.py -q -p no:cacheprovider
"""

from hypothesis import given, settings
from hypothesis import strategies as st

from decisions.action_chooser import ActionCase, ActionChoice, ComplaintRef, choose_action
from decisions.action_config import DecisionCosts, load_decision_costs

COSTS: DecisionCosts = load_decision_costs()

MAX_MONEY_PAISE: int = 10**9
MAX_COMPLAINTS: int = 4
EXPECTED_CANDIDATE_COUNT: int = 8
RBI_DRAFT_ACTION: str = "temporary_debit_hold_rbi_draft"
AMOUNT_DERIVED_ACTIONS: tuple[str, ...] = ("lien_on_disputed_amount", "hold_reported_amount")
CHANNEL_WIDE_SCOPES: tuple[str, ...] = ("channel_only", "whole_account")
PAYMENT_LEVEL_ACTIONS: tuple[str, ...] = ("pre_payment_warning", "short_payment_delay")

PROBABILITIES = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
MONEY_AMOUNTS = st.integers(min_value=0, max_value=MAX_MONEY_PAISE)
COMPLAINTS = st.lists(
    st.tuples(MONEY_AMOUNTS, st.booleans()),
    min_size=0,
    max_size=MAX_COMPLAINTS,
)


def _build_case(
    case_kind: str,
    account_type: str,
    mule_probability: float,
    balance_paise: int,
    payment_amount_paise: int,
    raw_complaints: list[tuple[int, bool]],
    decided_at_minute: int,
) -> ActionCase:
    """
    Purpose:
        Turns the random values into one valid ActionCase. Complaint IDs are made unique by their index, because
        ActionCase refuses repeated IDs.

    Inputs:
        case_kind: "payment" or "account".
        account_type: "person" or "shop".
        mule_probability: The model probability.
        balance_paise: The balance in paise.
        payment_amount_paise: The random payment amount; it is kept only for a payment case.
        raw_complaints: Pairs of disputed amount and police-screened flag.
        decided_at_minute: The decision minute.

    Returns:
        The frozen case.
    """
    complaints: list[ComplaintRef] = []
    for index, (disputed_paise, police_screened) in enumerate(raw_complaints):
        complaints.append(ComplaintRef(f"c{index}", disputed_paise, police_screened))

    payment_amount: int | None = payment_amount_paise if case_kind == "payment" else None
    return ActionCase(
        case_id="property-case",
        bank_id="bank-1",
        account_id="acct-1",
        case_kind=case_kind,
        account_type=account_type,
        mule_probability=mule_probability,
        balance_paise=balance_paise,
        payment_amount_paise=payment_amount,
        complaints=tuple(complaints),
        decided_at_minute=decided_at_minute,
    )


@given(
    case_kind=st.sampled_from(["payment", "account"]),
    account_type=st.sampled_from(["person", "shop"]),
    mule_probability=PROBABILITIES,
    balance_paise=MONEY_AMOUNTS,
    payment_amount_paise=MONEY_AMOUNTS,
    raw_complaints=COMPLAINTS,
    decided_at_minute=st.integers(min_value=0, max_value=10**7),
)
@settings(max_examples=300, derandomize=True)
def test_chosen_action_follows_the_seven_safety_rules(
    case_kind: str,
    account_type: str,
    mule_probability: float,
    balance_paise: int,
    payment_amount_paise: int,
    raw_complaints: list[tuple[int, bool]],
    decided_at_minute: int,
) -> None:
    """
    Purpose:
        Checks all seven safety rules on one random case.

    Key logic:
        1. Build the case and choose an action with the real production functions.
        2. Rule 1: the chosen candidate says its precondition is met.
        3. Rule 2: no met candidate has a lower expected harm than the chosen one.
        4. Rule 3: the draft RBI hold is never the chosen action.
        5. Rule 4: a shop's chosen action is never channel-wide or account-wide unless it is exempt.
        6. Rule 5: a case with no complaint never gets a lien or a hold.
        7. Rule 6: eight candidates, at least one reason, and an expiry after the decision minute.
        8. Rule 7: an account case with a complaint never gets the payment-level warning or delay.
    """
    case = _build_case(
        case_kind,
        account_type,
        mule_probability,
        balance_paise,
        payment_amount_paise,
        raw_complaints,
        decided_at_minute,
    )

    choice: ActionChoice = choose_action(case, COSTS)

    chosen_candidates = [candidate for candidate in choice.candidates if candidate.action == choice.chosen_action]
    assert len(chosen_candidates) == 1
    chosen_candidate = chosen_candidates[0]

    assert chosen_candidate.precondition_met is True

    for candidate in choice.candidates:
        if candidate.precondition_met:
            assert chosen_candidate.expected_harm_paise <= candidate.expected_harm_paise

    assert choice.chosen_action != RBI_DRAFT_ACTION

    if case.account_type == "shop" and choice.chosen_action not in COSTS.shop_exempt_actions:
        chosen_scope = COSTS.actions[choice.chosen_action].scope
        assert chosen_scope not in CHANNEL_WIDE_SCOPES

    if len(case.complaints) == 0:
        assert choice.chosen_action not in AMOUNT_DERIVED_ACTIONS

    if case.case_kind == "account" and len(case.complaints) >= 1:
        assert choice.chosen_action not in PAYMENT_LEVEL_ACTIONS

    assert len(choice.candidates) == EXPECTED_CANDIDATE_COUNT
    assert len(choice.reasons) >= 1
    assert choice.expires_at_minute > case.decided_at_minute
