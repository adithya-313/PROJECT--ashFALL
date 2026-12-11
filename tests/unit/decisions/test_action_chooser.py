# File: tests/unit/decisions/test_action_chooser.py
# Purpose: Unit tests for decisions.action_chooser. Every expected number below is worked out by hand from
#          the committed cost policy and written into the test, so the test does not repeat the production
#          formula.
"""
What these tests check
    decisions.action_chooser.choose_action turns one case into one action choice. These tests use the real
    committed config files and prove:

    a) A worked example where a lien wins, with every harm part checked by hand.
    b) A shop account with weak evidence gets "no_action", and the channel actions carry the A2 reason.
    c) A strong mule with no complaint cannot get a lien, and the short delay wins the payment-level fallback.
    d) A strong mule with three complaints gets a freeze, including the analyst cost.
    e) Two complaints stack into one lien amount.
    f) A shop account never gets a channel-wide or account-wide action.
    g) An exact tie goes to the milder action and says so.
    h) The draft RBI hold is never usable, because it is not in force.
    i) Every choice carries all eight candidates, reasons, and a later expiry.
    j) Invalid cases are refused at construction.
    k) A shop payment case gets the short delay, and the warning costs a little more.
    l) A weak mule with three complaints cannot freeze.
    m) Police screening limits the hold but not the lien.
    n) An account case with a complaint refuses the payment-level warning and delay.

How to run
    py -3.12 -m pytest tests/unit/decisions/test_action_chooser.py -q -p no:cacheprovider
"""

import pytest

from decisions.action_chooser import (
    ActionCase,
    ActionChoice,
    CandidateAction,
    ComplaintRef,
    check_precondition,
    choose_action,
)
from decisions.action_config import DecisionCosts, load_decision_costs

# One load of the committed files: the chooser must work with the real policy, not a test copy.
COSTS: DecisionCosts = load_decision_costs()


def _candidate(choice: ActionChoice, action_name: str) -> CandidateAction:
    """
    Purpose:
        Returns the one candidate for the named action, and fails when it is missing or appears twice.

    Inputs:
        choice: The choice returned by choose_action.
        action_name: The action to find, for example "full_account_freeze".

    Returns:
        The matching CandidateAction.
    """
    matches = [candidate for candidate in choice.candidates if candidate.action == action_name]
    assert len(matches) == 1, f"expected exactly one candidate for {action_name}, found {len(matches)}"
    return matches[0]


def _account_case(
    case_kind: str,
    account_type: str,
    mule_probability: float,
    balance_paise: int,
    payment_amount_paise: int | None,
    complaints: tuple[ComplaintRef, ...],
) -> ActionCase:
    """
    Purpose:
        Builds one valid ActionCase with the fixed identity fields these tests do not vary.

    Inputs:
        case_kind: "payment" or "account".
        account_type: "person" or "shop".
        mule_probability: The model probability.
        balance_paise: The balance in paise.
        payment_amount_paise: The payment amount for a payment case, or None.
        complaints: The complaints on the account.

    Returns:
        The frozen case, decided at minute 100.
    """
    return ActionCase(
        case_id="case-1",
        bank_id="bank-1",
        account_id="acct-1",
        case_kind=case_kind,
        account_type=account_type,
        mule_probability=mule_probability,
        balance_paise=balance_paise,
        payment_amount_paise=payment_amount_paise,
        complaints=complaints,
        decided_at_minute=100,
    )


def test_lien_wins_the_worked_example() -> None:
    """
    (a) Balance 2,000,000 paise, p=0.7, person, one non-police complaint of 500,000 paise.

    Lien by hand: protected 500,000; fraud 0.7 * 1,500,000 = 1,050,000; share restricted 500,000 / 2,000,000 =
    0.25; genuine 0.3 * 30 days * 50,000 * 1.0 * 0.25 = 112,500; no analyst cost; total 1,162,500.
    """
    case = _account_case("account", "person", 0.7, 2_000_000, None, (ComplaintRef("c1", 500_000, False),))

    choice = choose_action(case, COSTS)

    assert choice.chosen_action == "lien_on_disputed_amount"
    assert choice.expected_harm_paise == 1_162_500
    assert choice.needs_approval is False

    lien = _candidate(choice, "lien_on_disputed_amount")
    assert lien.precondition_met is True
    assert lien.protected_paise == 500_000
    assert lien.fraud_harm_paise == 1_050_000
    assert lien.genuine_harm_paise == 112_500
    assert lien.review_cost_paise == 0
    assert lien.expected_harm_paise == 1_162_500

    # Doing nothing leaves the whole balance at risk: 0.7 * 2,000,000 = 1,400,000 paise.
    assert _candidate(choice, "no_action").expected_harm_paise == 1_400_000

    freeze = _candidate(choice, "full_account_freeze")
    assert freeze.precondition_met is False
    assert freeze.unmet_reason == "needs 2 complaints, has 1"


def test_shop_account_with_weak_evidence_gets_no_action() -> None:
    """
    (b) The "Mohan" case: a shop, p=0.02, balance 300,000, no complaints.

    No action by hand: 0.02 * 300,000 = 6,000 paise of fraud harm, no restriction, no analyst cost.
    Warning by hand: fraud 0.02 * 270,000 = 5,400; genuine 0.98 * 0.01 * 50,000 * 2.0 = 980 -> 6,380.
    Delay by hand: fraud 0.02 * 240,000 = 4,800; genuine 0.98 * 0.04 * 50,000 * 2.0 = 3,920 -> 8,720.
    """
    case = _account_case("account", "shop", 0.02, 300_000, None, ())

    choice = choose_action(case, COSTS)

    assert choice.chosen_action == "no_action"
    assert choice.expected_harm_paise == 6_000

    warning = _candidate(choice, "pre_payment_warning")
    assert warning.precondition_met is True
    assert warning.expected_harm_paise == 6_380

    delay = _candidate(choice, "short_payment_delay")
    assert delay.precondition_met is True
    assert delay.expected_harm_paise == 8_720

    suspend = _candidate(choice, "suspend_digital_services")
    assert suspend.precondition_met is False
    assert "A2: a shop is limited to amount-scoped actions" in str(suspend.unmet_reason)

    freeze = _candidate(choice, "full_account_freeze")
    assert freeze.precondition_met is False
    assert "A2: a shop is limited to amount-scoped actions" in str(freeze.unmet_reason)


def test_strong_mule_without_a_complaint_cannot_lien() -> None:
    """
    (c) p=0.95, person, balance 1,000,000, an account case, no complaints.

    With no complaint the payment-level fallback is allowed: the hold needs a police-screened notice, the
    lien needs a complaint, the suspension and freeze need two complaints, and the draft RBI hold is not in
    force. By hand, person weight 1.0 and a channel-wide restriction:
      warning  fraud 0.95 * 900,000 = 855,000; genuine 0.05 * 0.01 * 50,000 = 25   -> 855,025
      delay    fraud 0.95 * 800,000 = 760,000; genuine 0.05 * 0.04 * 50,000 = 100  -> 760,100
    So the short delay wins.
    """
    case = _account_case("account", "person", 0.95, 1_000_000, None, ())

    choice = choose_action(case, COSTS)

    lien = _candidate(choice, "lien_on_disputed_amount")
    assert lien.precondition_met is False
    assert lien.unmet_reason == "no complaint: a lien needs a disputed amount"

    warning = _candidate(choice, "pre_payment_warning")
    assert warning.precondition_met is True
    assert warning.expected_harm_paise == 855_025

    delay = _candidate(choice, "short_payment_delay")
    assert delay.precondition_met is True
    assert delay.expected_harm_paise == 760_100

    assert _candidate(choice, "hold_reported_amount").precondition_met is False

    assert choice.chosen_action == "short_payment_delay"
    assert choice.expected_harm_paise == 760_100


def test_strong_mule_with_three_complaints_is_frozen() -> None:
    """
    (d) p=0.97, three complaints, balance 5,000,000, person.

    Freeze by hand: protected 1.0 * 5,000,000 = 5,000,000; fraud 0.97 * 0 = 0;
    genuine 0.03 * 30 days * 50,000 * 1.0 * 1.0 = 45,000; analyst cost 30,000; total 75,000.
    """
    complaints = (
        ComplaintRef("c1", 100_000, False),
        ComplaintRef("c2", 150_000, False),
        ComplaintRef("c3", 50_000, False),
    )
    case = _account_case("account", "person", 0.97, 5_000_000, None, complaints)

    choice = choose_action(case, COSTS)

    assert choice.chosen_action == "full_account_freeze"
    assert choice.needs_approval is True
    assert choice.expected_harm_paise == 75_000

    freeze = _candidate(choice, "full_account_freeze")
    assert freeze.precondition_met is True
    assert freeze.protected_paise == 5_000_000
    assert freeze.fraud_harm_paise == 0
    assert freeze.genuine_harm_paise == 45_000
    assert freeze.review_cost_paise == 30_000
    assert freeze.needs_approval is True

    assert any(reason.startswith("needs approval") for reason in choice.reasons)


def test_two_complaints_stack_into_one_lien_amount() -> None:
    """(e) A lien protects the sum of all disputed amounts, not the largest one."""
    complaints = (ComplaintRef("c1", 200_000, False), ComplaintRef("c2", 300_000, False))
    case = _account_case("account", "person", 0.5, 1_000_000, None, complaints)

    choice = choose_action(case, COSTS)

    lien = _candidate(choice, "lien_on_disputed_amount")
    assert lien.protected_paise == 500_000


def test_shop_never_gets_a_channel_or_account_action() -> None:
    """(f) A shop with p=0.6 and one complaint of 100,000 may receive only an amount-scoped action."""
    case = _account_case("account", "shop", 0.6, 200_000, None, (ComplaintRef("c1", 100_000, False),))

    choice = choose_action(case, COSTS)

    chosen_policy = COSTS.actions[choice.chosen_action]
    assert chosen_policy.scope == "amount_only" or choice.chosen_action == "no_action"
    # By hand: no action costs 0.6 * 200,000 = 120,000; a lien costs 60,000 fraud plus
    # 0.4 * 30 * 50,000 * 2.0 * 0.5 = 600,000 genuine harm, so no action wins.
    assert choice.chosen_action == "no_action"
    assert choice.expected_harm_paise == 120_000


def test_exact_tie_goes_to_the_milder_action() -> None:
    """
    (g) p=0.5, a payment of 5,000 on a person account with a balance of 300,000 and no complaints: doing
    nothing and the warning both cost 2,500 paise, so the milder action must win and say why.

    By hand:
        no_action            fraud 0.5 * 5,000 = 2,500; genuine 0                     -> 2,500
        pre_payment_warning  protected 500; fraud 0.5 * 4,500 = 2,250;
                             genuine 0.5 * 0.01 * 50,000 * 1.0 * 1.0 = 250       -> 2,500  (exact tie)
        short_payment_delay  protected 1,000; fraud 0.5 * 4,000 = 2,000;
                             genuine 0.5 * 0.04 * 50,000 = 1,000                  -> 3,000
    """
    case = _account_case("payment", "person", 0.5, 300_000, 5_000, ())

    choice = choose_action(case, COSTS)

    assert _candidate(choice, "no_action").expected_harm_paise == 2_500
    assert _candidate(choice, "pre_payment_warning").expected_harm_paise == 2_500
    assert _candidate(choice, "short_payment_delay").expected_harm_paise == 3_000

    assert choice.chosen_action == "no_action"
    assert choice.expected_harm_paise == 2_500
    assert "won a tie as the milder action" in choice.reasons


def test_rbi_draft_hold_is_never_usable() -> None:
    """(h) The draft RBI hold says "not in force" on every case, because its rule is not in force."""
    case = _account_case("account", "person", 0.99, 1_000_000, None, (ComplaintRef("c1", 100_000, True),))

    choice = choose_action(case, COSTS)

    rbi_draft = _candidate(choice, "temporary_debit_hold_rbi_draft")
    assert rbi_draft.precondition_met is False
    assert rbi_draft.unmet_reason == "not in force (RBI draft)"
    assert choice.chosen_action != "temporary_debit_hold_rbi_draft"


def test_every_choice_carries_all_candidates_and_reasons() -> None:
    """(i) The candidate list always holds eight entries, with reasons and a later expiry."""
    case = _account_case("account", "person", 0.7, 2_000_000, None, (ComplaintRef("c1", 500_000, False),))

    choice = choose_action(case, COSTS)

    assert len(choice.candidates) == 8
    assert [candidate.action for candidate in choice.candidates] == [
        "no_action",
        "pre_payment_warning",
        "short_payment_delay",
        "hold_reported_amount",
        "lien_on_disputed_amount",
        "suspend_digital_services",
        "temporary_debit_hold_rbi_draft",
        "full_account_freeze",
    ]
    assert len(choice.reasons) > 0
    assert choice.expires_at_minute > case.decided_at_minute
    assert choice.expires_at_minute == case.decided_at_minute + 30 * 1440


def test_invalid_cases_are_refused() -> None:
    """(j) A probability above 1, a payment case without an amount, and a repeated complaint ID are refused."""
    with pytest.raises(ValueError, match="mule_probability"):
        _account_case("account", "person", 1.2, 1_000_000, None, ())

    with pytest.raises(ValueError, match="payment_amount_paise"):
        _account_case("payment", "person", 0.5, 0, None, ())

    duplicated = (ComplaintRef("c1", 100_000, False), ComplaintRef("c1", 50_000, False))
    with pytest.raises(ValueError, match="complaint_id"):
        _account_case("account", "person", 0.5, 1_000_000, None, duplicated)


def test_shop_payment_case_gets_a_short_delay() -> None:
    """
    (k) A shop payment case, p=0.5, payment 100,000, balance 300,000, no complaints.

    delay   fraud 0.5 * 80,000 = 40,000; genuine 0.5 * 0.04 * 50,000 * 2.0 = 2,000 -> 42,000.
    warning fraud 0.5 * 90,000 = 45,000; genuine 0.5 * 0.01 * 50,000 * 2.0 = 500   -> 45,500.
    """
    case = _account_case("payment", "shop", 0.5, 300_000, 100_000, ())

    choice = choose_action(case, COSTS)

    delay = _candidate(choice, "short_payment_delay")
    assert delay.precondition_met is True
    assert delay.expected_harm_paise == 42_000

    warning = _candidate(choice, "pre_payment_warning")
    assert warning.precondition_met is True
    assert warning.expected_harm_paise == 45_500

    assert choice.chosen_action == "short_payment_delay"
    assert choice.expected_harm_paise == 42_000


def test_weak_mule_with_three_complaints_cannot_freeze() -> None:
    """(l) p=0.89 with three complaints: a freeze needs 0.9 mule probability, so it is not available."""
    complaints = (
        ComplaintRef("c1", 100_000, False),
        ComplaintRef("c2", 150_000, False),
        ComplaintRef("c3", 50_000, False),
    )
    case = _account_case("account", "person", 0.89, 1_000_000, None, complaints)

    choice = choose_action(case, COSTS)

    freeze = _candidate(choice, "full_account_freeze")
    assert freeze.precondition_met is False
    assert freeze.unmet_reason == "needs mule probability 0.9, has 0.89"
    assert choice.chosen_action != "full_account_freeze"


def test_police_screening_limits_the_hold_but_not_the_lien() -> None:
    """
    (m) Balance 1,000,000, p=0.5: c1 200,000 is police-screened and c2 300,000 is not.

    The hold protects only the screened amount, 200,000. The lien protects every disputed amount, 500,000.
    """
    complaints = (ComplaintRef("c1", 200_000, True), ComplaintRef("c2", 300_000, False))
    case = _account_case("account", "person", 0.5, 1_000_000, None, complaints)

    choice = choose_action(case, COSTS)

    assert _candidate(choice, "hold_reported_amount").protected_paise == 200_000
    assert _candidate(choice, "lien_on_disputed_amount").protected_paise == 500_000


def test_account_case_with_a_complaint_refuses_payment_level_actions() -> None:
    """
    (n) Account case, person, p=0.7, balance 2,000,000, one complaint.

    A complaint makes an amount-scoped lien or hold lawful, so the whole-balance warning and delay are not
    allowed. The reason names the real complaint count.
    """
    case = _account_case("account", "person", 0.7, 2_000_000, None, (ComplaintRef("c1", 500_000, False),))

    choice = choose_action(case, COSTS)

    reason = "account case has 1 complaint(s): use the amount-scoped action, not a payment-level one"
    warning = _candidate(choice, "pre_payment_warning")
    assert warning.precondition_met is False
    assert warning.unmet_reason == reason

    delay = _candidate(choice, "short_payment_delay")
    assert delay.precondition_met is False
    assert delay.unmet_reason == reason


def test_precondition_names_the_numbers_it_counts() -> None:
    """The suspension reason repeats both numbers, so a reviewer can see how far the case is from the bar."""
    case = _account_case("account", "person", 0.5, 1_000_000, None, (ComplaintRef("c1", 100_000, False),))

    met, reason = check_precondition(case, COSTS.actions["suspend_digital_services"], COSTS)

    assert met is False
    assert reason == "needs 2 complaints, has 1"
