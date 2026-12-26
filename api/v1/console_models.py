# File: api/v1/console_models.py
# Purpose: The request and response shapes of the demo console (/v1/console/...).
#
# What this file is for, in plain English:
#   Every console endpoint answers with one of the models below. FastAPI turns these models into the OpenAPI
#   document, and the frontend's TypeScript types are generated from that document. So this file is the single
#   place that says "this is exactly what a console page receives" — the endpoint code may not add or drop keys.
#
# How to read the types:
#   - `str | None` means "a string, or null". A null is used only where the stored row genuinely has no value
#     (for example: an "unscored" decision has no calibrated score, so it is null and never 0).
#   - `Literal[...]` lists the only values the database can hold, so a typo in a query is caught here.
#   - Times are ISO-8601 strings with an explicit +05:30 offset (IST); they are never naive.
#
# Limits: these models describe bounded answers. The list endpoints carry their own limit parameters, and the
# account page returns at most 2000 points per series, 200 labels and 20 recent payments.

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

#: The four answers a stored decision can carry (migration 0021 widened the old "unscored" check).
DecisionAction = Literal["unscored", "allow", "warn", "hold"]

#: Which code answered the decision: the switch itself, the model, or the rules fallback.
DecisionPath = Literal["unscored", "model", "rules"]

#: The two buckets a stage timing is reported in (see api/v1/console_service.py STAGE_GROUPS).
StageGroup = Literal["waiting_on_others", "own_code"]

#: The five statuses an actions row can carry (migrations/0023_rebuild_action_chooser_tables.sql).
ActionStatus = Literal["pending_approval", "active", "rejected", "released", "expired"]

#: The three states an appeal can carry.
AppealStatus = Literal["open", "upheld", "released"]

#: The three states an approval task can carry.
ApprovalTaskStatus = Literal["open", "approved", "rejected"]

#: The two states a review case can be in (migrations/0025_create_analyst_cases.sql).
CaseStatus = Literal["open", "closed"]

#: The two verdicts a reviewer can give about an account.
CaseVerdict = Literal["fraud", "not_fraud"]

#: Who reviewed: a real person, or the simulated analyst of a simulated run.
Reviewer = Literal["person", "simulated_analyst"]

#: The two case kinds the chooser answers.
CaseKind = Literal["payment", "account"]

#: The two account types the bank can see.
AccountType = Literal["person", "shop"]


class ConsoleModel(BaseModel):
    """
    The base of every console response model.

    WHY: `extra="forbid"` means a field that is not declared here is an error, not a silent extra key. That
    keeps the generated frontend types and the real answers from drifting apart.
    """

    model_config = ConfigDict(extra="forbid")


class StageTime(ConsoleModel):
    """One stored stage of a decision: its name, the bucket it belongs to, and how long it took."""

    name: str
    group: StageGroup
    ms: float


class DecisionSummary(ConsoleModel):
    """One decision as the list and the account page show it: no stage breakdown, only its measured total."""

    payment_id: str
    #: The payment's event time, in IST, as an ISO-8601 string.
    event_time: str
    amount_paise: int
    sender_account_id: str
    #: Null when the decision request carried no receiver VPA.
    receiver_vpa: str | None
    decision: DecisionAction
    #: Null for a row written before the column existed (migration 0021 is nullable on purpose).
    decision_path: DecisionPath | None
    #: The stored raw model score; null when no model scored this decision, never 0.
    score_raw: float | None
    #: Null when no score was produced; never 0 for an unscored decision.
    score_calibrated: float | None
    #: The sum of the stored stage times, or null when this decision has no stage times.
    measured_stage_ms: float | None


class WhatIfSwitch(ConsoleModel):
    """One model what-if switch offered for a decision: feature, label and its effect in plain words."""

    feature: str
    label: str
    change: str


class DecisionDetail(DecisionSummary):
    """One decision with everything the console knows about it, including its stored stage breakdown."""

    mode: Literal["shadow", "live"]
    #: The reason codes that fired at decision time, exactly as stored; null when there are none.
    reason_codes: list[str] | None
    #: Why the rules answered instead of the model; null when the model or the switch answered.
    fallback_reason: str | None
    #: The stage timings in the order the decision ran, or null when the decision has none stored.
    stage_times: list[StageTime] | None
    #: The features the loaded model uses, in its own order; null when no scorer is loaded.
    model_features: list[str] | None = None
    #: The what-if switches offered for this decision (only those whose feature the loaded model uses).
    switches: list[WhatIfSwitch] | None = None


class DecisionList(ConsoleModel):
    """A bounded page of a bank's decisions, newest event time first."""

    bank_id: str
    #: The limit the caller asked for (or the default), so the page states its own bound.
    limit: int
    #: The cursor this page was read before, or null for the newest page.
    before: str | None
    decisions: list[DecisionSummary]


class OverviewResponse(ConsoleModel):
    """The counts and stage-time percentiles of one bank's decisions inside a time window."""

    bank_id: str
    #: The window the counts cover, in minutes, when minutes was requested; null when window_seconds was used.
    window_minutes: int | None = None
    #: The window the counts cover, in seconds, when window_seconds was requested; null when minutes was used.
    window_seconds: int | None = None
    total: int
    allow: int
    warn: int
    hold: int
    unscored: int
    #: Decisions inside the window that have stage times stored.
    recorded: int
    #: Decisions inside the window that have no stage times stored.
    not_recorded: int
    #: Nearest-rank percentiles of measured_stage_ms over the recorded decisions; null when none are recorded.
    p50_measured_stage_ms: float | None
    p95_measured_stage_ms: float | None


class DecisionCountSlice(ConsoleModel):
    """How one bank answered the payments whose event time falls in one slice of the window."""

    #: The slice's first moment in IST (the slice holds payments after it); null when the bank has no decisions,
    #: because then there is no world time to count back from.
    start: str | None
    allow: int
    warn: int
    hold: int
    unscored: int


class DecisionCountsResponse(ConsoleModel):
    """Decision counts per time slice, oldest slice first, ending at the bank's newest stored event time."""

    bank_id: str
    window_minutes: int
    slice_seconds: int
    slices: list[DecisionCountSlice]


class AccountPoint(ConsoleModel):
    """One point of the "payment risk over time" chart for an account."""

    payment_id: str
    #: The payment's event time, in IST, as an ISO-8601 string.
    event_time: str
    decision: DecisionAction
    decision_path: DecisionPath | None
    #: Null when the decision produced no score; never 0.
    score_calibrated: float | None
    reason_codes: list[str] | None


class AccountLabel(ConsoleModel):
    """One label this bank holds for the account. The labels table has no "event time", only arrival_time."""

    source: str
    label_id: str
    verdict: str
    claimed_type: str | None
    payment_ids: list[str]
    #: When the bank learned about the label, in IST, as an ISO-8601 string.
    arrival_time: str


class AccountRiskPoint(ConsoleModel):
    """
    One stored score of the account itself: how likely it belongs to a money mule. This is not the risk of a payment.
    """

    #: The moment the account was looked at, in IST: midnight for a day close, any time for a live score.
    moment: str
    source: Literal["day_close", "live"]
    #: The account model's own number from 0 to 1, before calibration. It is not a probability.
    raw_score: float
    #: How many of the written rules fired on the same facts.
    rules_fired: int


class AccountRiskHistory(ConsoleModel):
    """
    The account's stored scores, oldest first. "none": it was never scored. "unavailable": the store did not answer,
    so nothing can be said; the points are then empty as well.
    """

    state: Literal["scored", "none", "unavailable"]
    points: list[AccountRiskPoint]


class AccountResponse(ConsoleModel):
    """
    The page of one account: the risk of its payments, and apart from it the risk of the account itself.

    SENT points come from the decisions this bank made for the account; RECEIVED points come from the bank's
    own credit transactions joined to its decisions. Each series is the latest 2000 points, oldest first, and
    says whether older points were left out.
    """

    bank_id: str
    account_id: str
    sent: list[AccountPoint]
    received: list[AccountPoint]
    sent_truncated: bool
    received_truncated: bool
    labels: list[AccountLabel]
    recent_payments: list[DecisionSummary]
    account_risk: AccountRiskHistory


class BanksResponse(ConsoleModel):
    """The bank identifiers the console offers, read from config/bank_api.yaml and sorted."""

    banks: list[str]


class ModelCards(ConsoleModel):
    """The two Level 18 model cards, returned exactly as the saved files hold them."""

    payment: dict[str, Any]
    account: dict[str, Any]


class ModelThresholds(ConsoleModel):
    """The decision thresholds the decision path uses, on the raw model score."""

    hold: float
    warn: float
    applies_to: str
    source: str


class OperatingPoint(ConsoleModel):
    """One cut on a model's raw score, with what happens there. `share` is the part of all payments above it."""

    model: Literal["payment", "account"]
    name: str
    cut: float
    share: float | None
    meaning: str


class ScoreReader(ConsoleModel):
    """One part of the engine and the score it reads. `model` is null for a part that reads no score."""

    part: str
    model: Literal["payment", "account"] | None
    reads: str
    where: str


class ModelResponse(ConsoleModel):
    """
    The Level 18 saved files, unchanged, plus how the engine uses the models: the per-bank scoring switch, the cuts, and
    which part reads which score.
    """

    comparison: dict[str, Any]
    calibration: dict[str, Any]
    hidden_depth: dict[str, Any]
    reason_codes: dict[str, Any]
    model_cards: ModelCards
    scoring_modes: dict[str, str]
    thresholds: ModelThresholds
    operating_points: list[OperatingPoint]
    score_readers: list[ScoreReader]
    explanations: dict[str, Any]


class WhatIfChange(ConsoleModel):
    """One feature change applied by a what-if replay: the stored value and the value it was replayed with."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    #: The feature's stored value, before the change.
    from_: Any = Field(alias="from")
    #: The value the replay used instead.
    to: Any


class WhatIfRequest(ConsoleModel):
    """The body of the what-if endpoint: the feature changes to apply and whether to disable the model."""

    changes: dict[str, Any] = {}
    model_unavailable: bool = False


class WhatIfResult(ConsoleModel):
    """The decision a what-if replay reports, in the same shape as a stored decision's scoring fields."""

    decision: DecisionAction
    decision_path: DecisionPath | None
    score_raw: float | None
    score_calibrated: float | None
    fallback_reason: str | None
    reason_codes: list[str] | None


class WhatIfResponse(ConsoleModel):
    """The answer of a what-if replay: the logged decision, the replayed decision, and the changes applied."""

    what_if: Literal[True] = True
    logged: WhatIfResult
    replayed: WhatIfResult
    changes_applied: dict[str, WhatIfChange]
    model_unavailable: bool


class ExplainContribution(ConsoleModel):
    """One feature's contribution to a model decision's score, in margin (log-odds) units."""

    feature: str
    value: Any
    contribution: float
    #: The family the feature belongs to and what it measures, from data/schemas/feature_set_m1.yaml. Null for
    #: payee_risk, which is the account model's score and not one of the logged features.
    group: str | None = None
    definition: str | None = None


class ExplainResponse(ConsoleModel):
    """The result of explaining one model decision with XGBoost TreeSHAP."""

    available: bool
    label: str | None = None
    explanation_note: str | None = None
    bias: float | None = None
    contributions: list[ExplainContribution] | None = None
    recomputed: float | None = None
    stored: float | None = None
    abs_diff: float | None = None
    reason: str | None = None


class ActionSummary(ConsoleModel):
    """One action row as the actions list, the approval list and the sibling list show it.

    The amount stays in paise and expected_harm_paise is the value stored on the decision the action belongs to.
    """

    action_id: int
    decision_id: int
    run_id: str
    account_id: str
    account_type: AccountType
    action: str
    #: The complaint this row protects, or null for an action that is not tied to a complaint.
    complaint_id: str | None
    amount_paise: int
    expected_harm_paise: int
    status: ActionStatus
    #: When the decision was made, in IST, as an ISO-8601 string.
    decided_at: str
    expires_at: str
    released_at: str | None
    has_open_appeal: bool


class ActionTotals(ConsoleModel):
    """
    How many action rows the whole bank has in each status, whatever page or status filter was asked for.

    expiring_24h counts active rows whose expires_at is within 24 hours after the bank's newest decision time.
    That is world time: the server clock is never read.
    """

    active: int
    pending_approval: int
    released: int
    rejected: int
    expired: int
    open_appeals: int
    expiring_24h: int


class ActionList(ConsoleModel):
    """A bounded page of a bank's action rows, newest decided first."""

    items: list[ActionSummary]
    #: True when older action rows were left out because of the limit.
    truncated: bool
    #: Counted over every action row of the bank, never only over items.
    totals: ActionTotals


class CandidateFormula(ConsoleModel):
    """
    The inputs the chooser priced one candidate from, so a screen can show how its harm arose.

    The values come from the stored decision row and from config/decision_costs.yaml, and are sent only while
    that file is the one the decision was made with. Nothing here is a new result.
    """

    mule_probability: float
    #: The payment amount for a payment case, the balance for an account case.
    at_risk_paise: int
    protected_paise: int
    restriction_days: float
    restriction_day_cost_paise: int
    segment_weight: float
    share_restricted: float
    #: Null when this action needs no analyst.
    analyst_cost_paise: int | None


class Candidate(ConsoleModel):
    """One stored candidate action, with exactly the keys the chooser saved in decisions.candidates."""

    action: str
    precondition_met: bool
    unmet_reason: str | None
    protected_paise: int
    fraud_harm_paise: int
    genuine_harm_paise: int
    review_cost_paise: int
    expected_harm_paise: int
    needs_approval: bool
    #: Sent by the action detail only; null when the costs file has changed since the decision.
    formula: CandidateFormula | None = None


class ActionDecision(ConsoleModel):
    """The stored decision snapshot behind one action row, copied from the decisions table."""

    case_id: str
    case_kind: CaseKind
    mule_probability: float
    balance_paise: int
    complaint_ids: list[str]
    chosen_action: str
    needs_approval: bool
    expected_harm_paise: int
    reasons: list[str]
    candidates: list[Candidate]
    #: Why every formula is null; null when the formulas are present.
    formula_note: str | None


class Appeal(ConsoleModel):
    """One appeal against an action row, as stored in the appeals table."""

    appeal_id: int
    status: AppealStatus
    reason: str
    opened_at: str
    resolved_at: str | None


class ApprovalTask(ConsoleModel):
    """One analyst approval task attached to an action row."""

    task_id: int
    status: ApprovalTaskStatus
    created_at: str
    resolved_at: str | None


class ActionDetail(ActionSummary):
    """One action row with its decision snapshot, the sibling actions of that decision, appeals and task."""

    decision: ActionDecision
    #: Every action row of the same decision, in insertion order (complaint order for a lien or hold).
    sibling_actions: list[ActionSummary]
    appeals: list[Appeal]
    #: The approval task for this action row, or null when the action needs no analyst.
    approval_task: ApprovalTask | None


class ApprovalItem(ConsoleModel):
    """One open approval task with the case facts and the alternative the chooser did not take."""

    task_id: int
    created_at: str
    action: ActionSummary
    mule_probability: float
    complaint_count: int
    #: Lowest-harm usable candidate other than the chosen action; null when there is none.
    next_best_action: str | None
    next_best_expected_harm_paise: int | None


class ApprovalList(ConsoleModel):
    """Every open approval task of one bank, oldest first."""

    items: list[ApprovalItem]
    #: True when console writes are switched on, so the tasks can be answered here.
    can_decide: bool


class QueuedCaseItem(ConsoleModel):
    """One open case at its place in the queue."""

    case_id: int
    #: 1 is reviewed first.
    rank: int
    #: True when the rank is beyond the daily capacity, so the case will not be reached today.
    over_capacity: bool
    account_id: str
    account_type: AccountType
    chosen_action: str
    mule_probability: float
    complaint_count: int
    #: The harm that keeps running while the case waits, in paise. The queue is ordered by it.
    waiting_harm_paise: int
    opened_at: str


class CaseQueueResponse(ConsoleModel):
    """The front of one bank's case queue. The totals describe the whole queue, not only the listed cases."""

    bank_id: str
    #: The run whose cases are shown, or null when the bank has no case at all.
    run_id: str | None
    #: How many cases the bank's reviewers finish in a day (config/case_queue.yaml).
    capacity: int
    total_open: int
    overflow_count: int
    overflow_harm_paise: int
    items: list[QueuedCaseItem]


class CaseApprovalTask(ConsoleModel):
    """One approval task of the case's decision, so the page can link to it."""

    task_id: int
    action_id: int
    status: ApprovalTaskStatus


class CaseDetail(ConsoleModel):
    """Everything a case page shows: the case, the decision it came from, its evidence and what may be done."""

    case_id: int
    bank_id: str
    run_id: str
    account_id: str
    account_type: AccountType
    status: CaseStatus
    opened_at: str
    #: These four are null while the case is open and filled together when it closes.
    closed_at: str | None
    verdict: CaseVerdict | None
    reason: str | None
    reviewer: Reviewer | None
    decision: ActionDecision
    actions: list[ActionSummary]
    approval_tasks: list[CaseApprovalTask]
    #: The labels this bank holds for the account in this run, newest first, at most 200.
    labels: list[AccountLabel]
    verdict_choices: list[CaseVerdict]
    #: True only while the case is open and console writes are switched on.
    can_decide: bool


class ReasonedRequest(ConsoleModel):
    """The base of the two write requests: both must say why."""

    reason: str = Field(max_length=1000)

    @field_validator("reason")
    @classmethod
    def reason_must_say_something(cls, value: str) -> str:
        """Trims the reason and refuses one that is blank or holds a NUL character, which Postgres cannot store."""
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("reason must not be blank")
        if "\x00" in trimmed:
            raise ValueError("reason must not contain a NUL character")
        return trimmed


class CaseDecisionRequest(ReasonedRequest):
    """A reviewer's verdict on one case."""

    verdict: CaseVerdict


class ApprovalDecisionRequest(ReasonedRequest):
    """A reviewer's answer to one approval task."""

    decision: Literal["approve", "reject"]


class ApprovalDecisionResponse(ConsoleModel):
    """What the approval task and its action became."""

    task_id: int
    status: ApprovalTaskStatus
    action_id: int
    action_status: ActionStatus
    resolved_at: str


class ShadowLogItem(ConsoleModel):
    """One decision with what the bank has learned about it since."""

    #: "payment" for an answer to a payment, "account" for the action chosen for an account.
    decision_kind: CaseKind
    run_id: str
    #: The payment id, or the case reference of an account decision.
    reference: str
    #: The sender of the payment, or the account that was decided on.
    account_id: str
    decided_at: str
    #: allow, warn, hold or unscored for a payment; the chosen action for an account.
    answer: str
    #: Null for an account decision, and for a payment stored before the path was recorded.
    decision_path: DecisionPath | None
    #: The calibrated probability, or null when the payment was not scored by the model.
    probability: float | None
    #: The state of the logged features, or null when none were logged.
    feature_status: str | None
    #: Null until a label arrives, and always null when the receiving account is at another bank.
    outcome: CaseVerdict | None
    outcome_source: str | None
    outcome_arrived_at: str | None


class ShadowLogResponse(ConsoleModel):
    """A page of one bank's shadow log, newest decision first. The totals ignore the limit."""

    bank_id: str
    total: int
    with_outcome: int
    truncated: bool
    items: list[ShadowLogItem]
