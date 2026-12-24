# File: api/v1/console_trace_models.py
# Purpose: The response shapes of the money trace screens (/v1/console/.../traces and /v1/console/recovery).
#
# What this file is for, in plain English:
#   A trace is stored by decisions/trace_store.py as one JSON document in which every amount is kept under both
#   allocation rules. These models say exactly what a screen receives: the same document, plus the hold requests with
#   their answers and the action that came of each proposed lien. A screen that switches the rule picks the other
#   stored amount; it never works one out.
#
# Amounts are whole paise. Times are ISO-8601 strings in IST.

from typing import Literal

from api.v1.console_models import AccountType, ActionDecision, ActionStatus, ConsoleModel

#: The states a trace can be in (migrations/0027_create_traces.sql).
TraceStatus = Literal["running", "interrupted", "complete", "failed"]

#: What started the trace: a complaint of this bank's customer, or another bank's hold request.
TraceOrigin = Literal["complaint", "hold_request"]

#: The states a hold request can be in. The last three are the answers of Level 13 (issue N3).
HoldStatus = Literal["requested", "applied", "too_late", "missed"]

#: The two ways of saying whose money leaves an account first (decisions/money_trace.py).
HoldRule = Literal["fifo", "proportional"]

#: Where one step of the money led (decisions/money_trace.py).
HopKind = Literal["account", "shop", "cash_out", "other_bank", "refunded", "not_followed"]


class TraceAmounts(ConsoleModel):
    """One amount of the victim's money under both rules."""

    fifo_paise: int
    proportional_paise: int


class TraceHop(ConsoleModel):
    """One payment or withdrawal that carried the victim's money."""

    ref: str
    at: str
    depth: int
    kind: HopKind
    #: Null when the payment came from another bank: this bank does not know the account.
    from_account: str | None
    #: Null for cash and for a receiver at another bank.
    to_account: str | None
    to_bank_id: str | None
    #: The whole payment, of which "traced" is the victim's part.
    amount_paise: int
    traced: TraceAmounts
    note: str


class TraceAccount(ConsoleModel):
    """One account the money reached, ranked by how much of it is still there and how recently it came."""

    rank: int
    account_id: str
    account_type: AccountType
    depth: int
    received: TraceAmounts
    present: TraceAmounts
    balance_paise: int
    first_traced_at: str
    last_traced_at: str


class TraceProposal(ConsoleModel):
    """What the action chooser was asked about one account that still holds the money, and what it decided."""

    account_id: str
    traced_paise: int
    asked_paise: int
    held_paise: int
    #: Why the chooser was not asked, or null.
    skip_reason: str | None
    #: The stored decision with every candidate it compared; null when the chooser was not asked.
    decision: ActionDecision | None
    #: The action row of that decision and its status now; both null when no action was taken.
    action_id: int | None
    action_status: ActionStatus | None
    #: The review case of that decision, or null.
    case_id: int | None


class TraceHold(ConsoleModel):
    """One hold request to another bank and its answer. held_paise is null until the bank answers."""

    payment_id: str
    to_bank_id: str
    requested_paise: int
    requested_at: str
    status: HoldStatus
    held_paise: int | None
    answered_at: str | None


class TraceSummary(ConsoleModel):
    """One line of the trace list. Amounts are null until the trace is complete."""

    trace_id: int
    run_id: str
    complaint_id: str
    origin: TraceOrigin
    from_bank_id: str | None
    status: TraceStatus
    as_of: str
    disputed: TraceAmounts | None
    present: TraceAmounts | None
    account_count: int
    hold_count: int


class TraceList(ConsoleModel):
    """A bank's traces, newest first."""

    bank_id: str
    #: Every trace that matches, not only the listed ones.
    total: int
    truncated: bool
    items: list[TraceSummary]


class TraceStopped(ConsoleModel):
    """The victim's money that this bank can no longer hold, by where it went."""

    shop: TraceAmounts
    cash_out: TraceAmounts
    other_bank: TraceAmounts
    refunded: TraceAmounts
    #: Money this bank stopped following because a limit of config/money_tracer.yaml was reached.
    not_followed: TraceAmounts


class TraceDetail(TraceSummary):
    """One trace. Everything below is empty or null until it is complete."""

    attempts: int
    #: Why a failed trace could not be finished, or null.
    failure_reason: str | None
    #: The rule that decides how much is held.
    hold_rule: HoldRule | None
    stopped: TraceStopped | None
    accounts: list[TraceAccount]
    hops: list[TraceHop]
    proposals: list[TraceProposal]
    holds: list[TraceHold]
    #: What this bank answered when another bank asked: applied, too_late or missed; null for a complaint.
    answer: HoldStatus | None
    #: Liens of this bank plus holds other banks confirmed. Held money has not been returned to the victim (L3).
    held_here_paise: int
    held_elsewhere_paise: int


class RecoveryMethod(ConsoleModel):
    """One method at one delay, as shares of the stolen money."""

    held_paise: int
    held_share: float
    held_share_95: list[float]
    returned_share: float
    #: The part of held_share that rests at a gang's crypto collector. A real collector would have made it unreachable.
    at_collectors_share: float


class RecoveryPoint(ConsoleModel):
    """Both methods for victims who complained this long after their last payment."""

    delay_minutes: int
    stolen_paise: int
    one_hop: RecoveryMethod
    tracer: RecoveryMethod
    gain: float
    gain_95: list[float]
    gain_without_collectors: float
    gain_without_collectors_95: list[float]
    #: Everything the baseline holds, with money that is not this victim's.
    one_hop_any_money_share: float
    gone_as_cash_share: float
    gone_as_goods_share: float
    refunded_share: float


class RecoveryPolicy(ConsoleModel):
    """The tracer's settings the curve was measured with."""

    hold_rule: HoldRule
    max_hops: int
    max_accounts: int
    min_followed_paise: int


class RecoveryWorldSums(ConsoleModel):
    """The sums of one world at one delay, in paise."""

    delay_minutes: int
    stolen: int
    one_hop_held: int
    one_hop_own: int
    tracer_held: int
    cash_out: int
    shop: int
    refunded: int
    one_hop_at_collectors: int
    tracer_at_collectors: int


class RecoveryWorld(ConsoleModel):
    """One world kept with its own sums, so the Level 23 showcase can run it again and compare."""

    world_id: str
    complaints: int
    sums: list[RecoveryWorldSums]


class RecoveryCurve(ConsoleModel):
    """The committed result of evaluation/recovery_curve.py, exactly as stored. Every number is SIMULATED."""

    simulated: Literal[True]
    split: str
    worlds: int
    worlds_with_complaints: int
    complaints: int
    complaints_too_late_in_the_world: int
    policy: RecoveryPolicy
    first_worlds: list[RecoveryWorld]
    points: list[RecoveryPoint]
