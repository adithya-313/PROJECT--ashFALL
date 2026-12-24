# File: decisions/action_chooser.py
# Purpose: Turns one fraud case into one action choice. It asks every configured action whether its
#          precondition is met, prices the expected harm of every action (met or not), and picks the met action
#          with the lowest expected harm.
"""
What this file does
    The bank can answer a suspected fraud case in eight ways: do nothing, warn, delay the payment, hold the
    reported amount, lien the disputed amount, suspend digital services, apply the draft RBI debit hold, or
    freeze the account. Each answer protects some money from fraud and hurts an innocent customer for some
    days. This module computes both harms for every answer, checks which answers are allowed on the case in
    front of it, and returns the allowed answer with the lowest total harm.

    The numbers come from a DecisionCosts record loaded by decisions/action_config.py. Nothing here reads the
    world, the evaluation package or any truth table: it works only on the case record it is given.

Why "least harm" and not "most fraud caught"
    A freeze catches almost all the fraud on an account, but it also stops a whole innocent business. The
    comparison makes that price visible: expected harm = the fraud that may still get through, plus the harm
    to an innocent customer, plus the cost of the analyst who must approve the action.

What it never does
    It never chooses an action whose precondition is not met, it never chooses the draft RBI hold (the rule is
    not in force), and it never gives a shop account a channel-wide or account-wide action.
"""

from dataclasses import dataclass
from datetime import datetime

from decisions.action_config import ActionPolicy, DecisionCosts

__all__ = [
    "ActionCase",
    "ActionChoice",
    "CandidateAction",
    "ComplaintRef",
    "check_precondition",
    "choose_action",
    "compute_candidate",
    "money_at_risk",
    "restricted_share",
]

PAYMENT_KIND: str = "payment"
ACCOUNT_KIND: str = "account"
ACCOUNT_TYPES: tuple[str, ...] = ("person", "shop")

AMOUNT_ONLY_SCOPE: str = "amount_only"
CHANNEL_ONLY_SCOPE: str = "channel_only"
WHOLE_ACCOUNT_SCOPE: str = "whole_account"

NO_ACTION_NAME: str = "no_action"
PRE_PAYMENT_WARNING_NAME: str = "pre_payment_warning"
SHORT_PAYMENT_DELAY_NAME: str = "short_payment_delay"
PAYMENT_PATH_ACTIONS: tuple[str, ...] = (PRE_PAYMENT_WARNING_NAME, SHORT_PAYMENT_DELAY_NAME)
HOLD_ACTION_NAME: str = "hold_reported_amount"
LIEN_ACTION_NAME: str = "lien_on_disputed_amount"
SUSPEND_ACTION_NAME: str = "suspend_digital_services"
FREEZE_ACTION_NAME: str = "full_account_freeze"

MINUTES_PER_DAY: int = 1440


@dataclass(frozen=True)
class ComplaintRef:
    """
    Purpose:
        One complaint the bank has received about this account, in the form the chooser needs.

    Fields:
        complaint_id: The complaint reference. It must be unique inside one case.
        disputed_paise: The amount the complaint says is disputed, in paise.
        police_screened: True when the complaint arrived as a police-screened notice. A hold of the reported
            amount needs at least one such notice.

    Constraints:
        Frozen: a complaint record never changes after it is built.
    """

    complaint_id: str
    disputed_paise: int
    police_screened: bool


@dataclass(frozen=True)
class ActionCase:
    """
    Purpose:
        One case to decide: which account, of what kind, how likely a mule, how much money is at risk, what has
        been reported, and when the decision is made.

    Fields:
        case_id: The case reference.
        bank_id: The bank that holds the account.
        account_id: The account under suspicion.
        case_kind: "payment" when one outgoing payment is in question, "account" when the account itself is.
        account_type: What the bank can see: "person" or "shop". The persona behind it is hidden truth and is
            never part of this record.
        mule_probability: The model's probability, from 0 to 1, that the account is a mule account.
        balance_paise: The account balance in paise. It is the money at risk for an "account" case.
        payment_amount_paise: The payment amount in paise for a "payment" case, and None for an "account" case.
        complaints: Every complaint about this account, in the order the bank has them.
        decided_at_minute: Project-clock minute when the decision is made. Expiry is counted from here.
        risk_source: Which account score the probability came from: "day_close" or "live" (A-079). None for a payment
            case, and for a case that was not built from a stored score.
        risk_scored_at: The moment that score looked at. Set exactly when risk_source is set.

    Side effects / errors:
        Raises ValueError in __post_init__ when the probability is outside 0 to 1, a money amount is negative,
        a payment case has no payment amount, a kind or type is unknown, two complaints share an ID, or the source
        and the time of the score do not belong together.

    Constraints:
        Frozen. The chooser treats it as read-only input. It never looks at risk_source and risk_scored_at: they are
        kept for the stored decision only.
    """

    case_id: str
    bank_id: str
    account_id: str
    case_kind: str
    account_type: str
    mule_probability: float
    balance_paise: int
    payment_amount_paise: int | None
    complaints: tuple[ComplaintRef, ...]
    decided_at_minute: int
    risk_source: str | None = None
    risk_scored_at: datetime | None = None

    def __post_init__(self) -> None:
        """
        Purpose:
            Checks the case record the moment it is built, so a bad case cannot reach the harm calculation.

        Key logic:
            1. The kind must be "payment" or "account", and the type must be "person" or "shop".
            2. The probability must be a probability, and no money amount may be negative.
            3. A payment case must carry the payment amount, because that amount is the money at risk.
            4. The source and the time of the account score come together or not at all, and never on a payment case.
            5. Complaint IDs must not repeat inside one case.

        Side effects / errors:
            Raises ValueError naming the bad field.
        """
        if self.case_kind not in (PAYMENT_KIND, ACCOUNT_KIND):
            raise ValueError(f"case_kind must be '{PAYMENT_KIND}' or '{ACCOUNT_KIND}', got {self.case_kind!r}")
        if self.account_type not in ACCOUNT_TYPES:
            raise ValueError(f"account_type must be one of {list(ACCOUNT_TYPES)}, got {self.account_type!r}")
        if self.mule_probability < 0.0 or self.mule_probability > 1.0:
            raise ValueError(f"mule_probability must be from 0 to 1, got {self.mule_probability}")
        if self.balance_paise < 0:
            raise ValueError(f"balance_paise must be zero or more, got {self.balance_paise}")
        if self.payment_amount_paise is not None and self.payment_amount_paise < 0:
            raise ValueError(f"payment_amount_paise must be zero or more, got {self.payment_amount_paise}")
        if self.case_kind == PAYMENT_KIND and self.payment_amount_paise is None:
            raise ValueError("payment_amount_paise is required for a 'payment' case")
        if (self.risk_source is None) != (self.risk_scored_at is None):
            raise ValueError("risk_source and risk_scored_at must be given together")
        if self.case_kind == PAYMENT_KIND and self.risk_source is not None:
            raise ValueError("a 'payment' case has no account score, so it cannot name a risk_source")

        seen_ids: set[str] = set()
        for complaint in self.complaints:
            if complaint.complaint_id in seen_ids:
                raise ValueError(f"complaint_id {complaint.complaint_id!r} appears more than once in this case")
            seen_ids.add(complaint.complaint_id)


@dataclass(frozen=True)
class CandidateAction:
    """
    Purpose:
        One action priced for one case, whether or not its precondition is met. Every choice carries all eight
        candidates, so a reviewer can see what was compared and why each action was or was not available.

    Fields:
        action: The action name.
        precondition_met: True when the action may be used on this case.
        unmet_reason: Why the action may not be used, or None when it may.
        protected_paise: Money the action keeps away from fraud, in whole paise.
        fraud_harm_paise: Expected fraud loss that still gets through, in whole paise.
        genuine_harm_paise: Expected harm to an innocent customer, in whole paise.
        review_cost_paise: Cost of the analyst approval task, in whole paise; zero when none is needed.
        expected_harm_paise: The three parts added together, in whole paise.
        needs_approval: True when the action creates an analyst approval task instead of acting at once.
    """

    action: str
    precondition_met: bool
    unmet_reason: str | None
    protected_paise: int
    fraud_harm_paise: int
    genuine_harm_paise: int
    review_cost_paise: int
    expected_harm_paise: int
    needs_approval: bool


@dataclass(frozen=True)
class ActionChoice:
    """
    Purpose:
        The answer for one case: which action wins, what it is expected to cost, when it must be reviewed, why
        it won, and every candidate that was compared.

    Fields:
        case_id: The case this answer belongs to.
        chosen_action: The winning action name.
        needs_approval: True when the winner creates an analyst approval task.
        expected_harm_paise: The winner's expected harm, in whole paise.
        expires_at_minute: Project-clock minute when the decision must be looked at again.
        reasons: Plain sentences built from the computed values. Never free text about this case.
        candidates: All candidates, in severity order, so the file always holds eight entries.
    """

    case_id: str
    chosen_action: str
    needs_approval: bool
    expected_harm_paise: int
    expires_at_minute: int
    reasons: tuple[str, ...]
    candidates: tuple[CandidateAction, ...]


def _complaint_count_reason(required: int, present: int) -> str:
    """
    Purpose:
        Builds the unmet-reason sentence for a rule that needs a minimum number of complaints.

    Inputs:
        required: The minimum number of complaints the action needs.
        present: The number of complaints the case has.

    Returns:
        A sentence such as "needs 2 complaints, has 1".

    Constraints:
        Pure function; no I/O.
    """
    return f"needs {required} complaints, has {present}"


def check_precondition(case: ActionCase, policy: ActionPolicy, costs: DecisionCosts) -> tuple[bool, str | None]:
    """
    Purpose:
        Decides whether one action may be used on one case, and says why not when it may not.

    Inputs:
        case: The case to decide.
        policy: The action, with its case kinds, scope and force status.
        costs: The policy numbers, used for the three minimum counts.

    Key logic:
        1. The case kind must be one the action applies to.
        2. The action must be in force; the draft RBI hold is not, so it always stops here.
        3. An account case with at least one complaint may not receive a payment-level warning or delay when
           the policy flag says so. A complaint makes an amount-scoped lien or hold lawful, and a whole-balance
           warning or delay must not undercut it.
        4. A shop account may receive only an amount-scoped action. "no_action" is exempt because it touches
           nothing, and so are the actions in shop_exempt_actions, because a warning or a short delay restricts
           nothing (A2 limits restrictions).
        5. A hold of the reported amount needs a police-screened complaint notice.
        6. A lien needs at least one complaint, because a lien needs a disputed amount.
        7. A suspension needs the configured minimum number of complaints.
        8. A freeze needs that minimum of complaints and the configured minimum mule probability.
        Otherwise the action is allowed.

    Returns:
        A pair: True and None when the action is allowed, or False and the reason when it is not. Every reason
        that counts something repeats the numbers, for example "needs 2 complaints, has 1".

    Side effects / errors:
        None: the function reads its inputs and returns a pair.

    Constraints:
        O(number of complaints) at worst, and no allocation for the common case of one complaint.
    """
    if case.case_kind not in policy.case_kinds:
        allowed_kinds = "/".join(policy.case_kinds)
        return False, f"applies only to {allowed_kinds} cases"

    if not policy.in_force:
        return False, "not in force (RBI draft)"

    complaint_count = len(case.complaints)

    if (
        case.case_kind == ACCOUNT_KIND
        and policy.name in PAYMENT_PATH_ACTIONS
        and costs.payment_actions_on_account_cases_need_no_complaints
        and complaint_count > 0
    ):
        return (
            False,
            f"account case has {complaint_count} complaint(s): use the amount-scoped action, "
            "not a payment-level one",
        )

    is_shop = case.account_type == "shop"
    shop_scope_blocked = (
        is_shop
        and policy.name != NO_ACTION_NAME
        and policy.name not in costs.shop_exempt_actions
    )
    if shop_scope_blocked and policy.scope not in costs.shop_allowed_scopes:
        return False, "A2: a shop is limited to amount-scoped actions"

    if policy.name == HOLD_ACTION_NAME:
        screened_count = 0
        for complaint in case.complaints:
            if complaint.police_screened:
                screened_count += 1
        if screened_count == 0:
            return False, "no police-screened complaint notice"

    if policy.name == LIEN_ACTION_NAME:
        if complaint_count == 0:
            return False, "no complaint: a lien needs a disputed amount"

    if policy.name == SUSPEND_ACTION_NAME:
        if complaint_count < costs.min_complaints_for_suspend:
            return False, _complaint_count_reason(costs.min_complaints_for_suspend, complaint_count)

    if policy.name == FREEZE_ACTION_NAME:
        if complaint_count < costs.min_complaints_for_freeze:
            return False, _complaint_count_reason(costs.min_complaints_for_freeze, complaint_count)
        if case.mule_probability < costs.min_mule_probability_for_freeze:
            return (
                False,
                f"needs mule probability {costs.min_mule_probability_for_freeze}, has {case.mule_probability}",
            )

    return True, None


def money_at_risk(case_kind: str, payment_amount_paise: int | None, balance_paise: int) -> int:
    """
    Purpose:
        The one rule for the money a case can lose: the payment amount for a payment case and the whole balance
        for an account case. The chooser uses it on a live case and the console on a stored decision.

    Inputs:
        case_kind: "payment" or "account".
        payment_amount_paise: The payment amount; required for a payment case.
        balance_paise: The account balance.

    Returns:
        The amount in paise.

    Side effects / errors:
        Raises ValueError when a payment case has no amount, rather than guessing a number.
    """
    if case_kind == PAYMENT_KIND:
        if payment_amount_paise is None:
            raise ValueError("payment_amount_paise is required for a 'payment' case")
        return payment_amount_paise
    return balance_paise


def _money_at_risk(case: ActionCase) -> int:
    """
    Purpose:
        The money this case can lose, by the money_at_risk rule.

    Inputs:
        case: The case to decide.

    Returns:
        The amount in paise.

    Side effects / errors:
        Raises ValueError when a payment case has no amount.
    """
    return money_at_risk(case.case_kind, case.payment_amount_paise, case.balance_paise)


def _protected_amount(case: ActionCase, policy: ActionPolicy, at_risk_paise: int) -> int:
    """
    Purpose:
        Returns how much money the action keeps away from fraud, in paise.

    Inputs:
        case: The case to decide.
        policy: The action being priced.
        at_risk_paise: The money this case can lose.

    Key logic:
        A hold protects the police-screened disputed amounts, capped at the balance. A lien protects all
        disputed amounts, capped at the balance, because complaints stack. Every other action protects its
        configured share of the money at risk.

    Returns:
        The protected amount in whole paise.

    Side effects / errors:
        Raises ValueError when an action that is not amount-derived has no protected share, instead of
        pretending it protects nothing.

    Constraints:
        O(number of complaints).
    """
    if policy.name == HOLD_ACTION_NAME:
        screened_paise = 0
        for complaint in case.complaints:
            if complaint.police_screened:
                screened_paise += complaint.disputed_paise
        return min(screened_paise, case.balance_paise)

    if policy.name == LIEN_ACTION_NAME:
        disputed_paise = 0
        for complaint in case.complaints:
            disputed_paise += complaint.disputed_paise
        return min(disputed_paise, case.balance_paise)

    share = policy.protected_share
    if share is None:
        raise ValueError(f"action {policy.name!r} has no protected_share and is not amount-derived")
    return round(share * at_risk_paise)


def restricted_share(policy: ActionPolicy, protected_paise: int, at_risk_paise: int) -> float:
    """
    Purpose:
        Returns the share of the account or channel that the action really restricts. An amount-scoped action
        restricts only the protected part of the money; a channel or account action restricts all of it; doing
        nothing restricts nothing.

    Inputs:
        policy: The action being priced.
        protected_paise: The money the action keeps safe, in paise.
        at_risk_paise: The money this case can lose, in paise.

    Returns:
        A share from 0 to 1. It is 0 when nothing is at risk, because no restriction-day can be charged on an
        empty amount.

    Side effects / errors:
        Raises ValueError when the scope is not one the cost file allows, so a new scope cannot slip through
        unpriced.
    """
    if policy.scope == AMOUNT_ONLY_SCOPE:
        if at_risk_paise == 0:
            return 0.0
        return protected_paise / at_risk_paise
    if policy.scope == CHANNEL_ONLY_SCOPE or policy.scope == WHOLE_ACCOUNT_SCOPE:
        return 1.0
    if policy.scope == "none":
        return 0.0
    raise ValueError(f"action {policy.name!r} has unknown scope {policy.scope!r}")


def compute_candidate(case: ActionCase, policy: ActionPolicy, costs: DecisionCosts) -> CandidateAction:
    """
    Purpose:
        Prices one action on one case: the fraud that may still get through, the harm to an innocent customer,
        and the analyst cost, whether or not the action is allowed on this case.

    Inputs:
        case: The case to decide.
        policy: The action being priced.
        costs: The policy numbers (money prices, segment weights, approval list, preconditions).

    Key logic:
        1. Take the money at risk: the payment amount, or the balance for an account case.
        2. Take the protected amount: a set amount for hold and lien, a configured share otherwise.
        3. fraud harm = mule probability times the money still at risk times the fraud loss weight.
        4. genuine harm = the chance the account is innocent, times the restriction days, times the day cost,
           times the account-type weight, times the share of the account really restricted.
        5. Review cost is the analyst price when the action is on the approval list, otherwise zero.
        6. Round each of the three parts to whole paise, then add them.

    Returns:
        A CandidateAction. Its unmet_reason comes from check_precondition, so every candidate says whether it
        was usable and why not.

    Side effects / errors:
        Raises ValueError from check_precondition, _protected_amount or restricted_share when the inputs break
        a rule.

    Constraints:
        O(number of complaints); no I/O. Rounding happens per part, so the reported total is exactly the sum a
        human can check by hand.
    """
    precondition_met, unmet_reason = check_precondition(case, policy, costs)

    at_risk_paise = _money_at_risk(case)
    protected_paise = _protected_amount(case, policy, at_risk_paise)

    fraud_harm_paise = round(case.mule_probability * (at_risk_paise - protected_paise) * costs.fraud_loss_per_rupee)

    share_restricted = restricted_share(policy, protected_paise, at_risk_paise)
    innocent_share = 1.0 - case.mule_probability
    segment_weight = costs.segment_weights[case.account_type]
    genuine_harm_paise = round(
        innocent_share
        * policy.restriction_days
        * costs.restriction_day_cost_paise
        * segment_weight
        * share_restricted
    )

    needs_approval = policy.name in costs.approval_task_actions
    review_cost_paise = costs.analyst_cost_paise if needs_approval else 0

    expected_harm_paise = fraud_harm_paise + genuine_harm_paise + review_cost_paise

    return CandidateAction(
        action=policy.name,
        precondition_met=precondition_met,
        unmet_reason=unmet_reason,
        protected_paise=protected_paise,
        fraud_harm_paise=fraud_harm_paise,
        genuine_harm_paise=genuine_harm_paise,
        review_cost_paise=review_cost_paise,
        expected_harm_paise=expected_harm_paise,
        needs_approval=needs_approval,
    )


def _approval_value_text(policy: ActionPolicy) -> str:
    """
    Purpose:
        Turns the legal approval value into the lower-case word the reason line uses.

    Inputs:
        policy: The winning action.

    Returns:
        "true", "false" or "none", matching the value in config/legal_actions.yaml.

    Constraints:
        Pure function; the value is never invented here.
    """
    if policy.legal_approval_value is None:
        return "none"
    return "true" if policy.legal_approval_value else "false"


def choose_action(case: ActionCase, costs: DecisionCosts) -> ActionChoice:
    """
    Purpose:
        Picks the allowed action with the lowest expected harm for one case, and explains the choice.

    Inputs:
        case: The case to decide.
        costs: The loaded cost policy, holding all eight actions.

    Key logic:
        1. Price every action, in severity order, so the candidate list always has one entry per action.
        2. Rank only the candidates whose precondition is met, by expected harm and then by severity rank, so
           an exact tie goes to the milder action.
        3. The first ranked candidate wins. "no_action" is always met, so a winner always exists.
        4. The choice expires after the winner's expiry days, counted from the minute of the decision.
        5. Build the reasons: the winner's harm against the next met action's harm, a tie line when the two are
           equal, one line for each unmet action, the approval line when the winner needs an analyst, and the
           legal approval value from legal_actions.yaml.

    Returns:
        An ActionChoice holding the winner, its harm and expiry, the reasons, and all eight candidates.

    Side effects / errors:
        Raises ValueError when no action is available at all, which can only happen if "no_action" is missing
        from the cost policy.

    Constraints:
        O(number of actions + number of complaints). No I/O, no clock read: the decision minute comes from the
        case, so the same case and policy always give the same answer.
    """
    ordered_policies = sorted(costs.actions.values(), key=lambda policy: policy.severity_rank)

    candidates: list[CandidateAction] = []
    for policy in ordered_policies:
        candidates.append(compute_candidate(case, policy, costs))
    candidate_tuple = tuple(candidates)

    met_candidates = [candidate for candidate in candidates if candidate.precondition_met]
    if not met_candidates:
        raise ValueError(f"no action is available for case {case.case_id!r}; 'no_action' is missing from the policy")

    ranked_candidates = sorted(
        met_candidates,
        key=lambda candidate: (candidate.expected_harm_paise, costs.actions[candidate.action].severity_rank),
    )
    winner = ranked_candidates[0]
    runner_up = ranked_candidates[1] if len(ranked_candidates) > 1 else None
    tied_with_runner_up = runner_up is not None and runner_up.expected_harm_paise == winner.expected_harm_paise

    winner_policy = costs.actions[winner.action]
    expires_at_minute = case.decided_at_minute + winner_policy.expiry_days * MINUTES_PER_DAY

    reasons: list[str] = []
    reasons.append(
        f"{winner.action} has the lowest expected harm among the met actions: {winner.expected_harm_paise} paise"
    )
    if runner_up is not None:
        reasons.append(f"next met action {runner_up.action}: {runner_up.expected_harm_paise} paise")
    else:
        reasons.append("no other action met its preconditions")
    if tied_with_runner_up:
        reasons.append("won a tie as the milder action")
    for candidate in candidates:
        if not candidate.precondition_met:
            reasons.append(f"{candidate.action} not usable: {candidate.unmet_reason}")
    if winner.needs_approval:
        reasons.append("needs approval: an approval task is created instead of acting")
    reasons.append(f"legal_actions.yaml requires_human_approval: {_approval_value_text(winner_policy)}")

    return ActionChoice(
        case_id=case.case_id,
        chosen_action=winner.action,
        needs_approval=winner.needs_approval,
        expected_harm_paise=winner.expected_harm_paise,
        expires_at_minute=expires_at_minute,
        reasons=tuple(reasons),
        candidates=candidate_tuple,
    )
