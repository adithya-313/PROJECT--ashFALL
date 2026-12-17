# File: evaluation/level21_tradeoff.py
# Purpose: SIMULATED trade-off curve of ashFALL's least-harm action chooser against a freeze-only baseline
#          on the 120 test worlds. It walks each account's daily snapshots, decides once per active day with
#          the chosen policy, and counts the money protected and the genuine restriction-days caused.
"""
WHAT: Runs one least-harm or freeze-only policy point over the daily snapshots of the test worlds and returns
one PolicyOutcome: money protected on true illicit accounts, weighted genuine restriction-days, counts of the
chosen actions, accounts touched, and liens placed on genuine shop accounts. Also provides the command line
that runs all twelve policy points on the test datasets and writes reports/level_21/tradeoff.json. The chart is
drawn separately by scripts/level21_tradeoff_chart.py so this module never imports matplotlib.

WHY: Level 21b must show the trade-off the chooser makes: a freeze catches fraud but restricts innocent people
for a long time. The least-harm chooser is compared with what a freeze-only bank does (freeze when an account
has two complaints and its mule probability reaches a threshold). Every number is SIMULATED on test worlds and
no threshold is tuned here.

TERM: policy point: one setting of a policy, for example least_harm with k = 2 (restriction-day price x 2), or
      freeze_only with t = 0.9 (freeze when probability >= 0.9).
TERM: active action: an earlier decision whose chosen action is not no_action and whose expiry time is still in
      the future. While an action is active the account is skipped on later days, so each policy can act once
      until its expiry passes (pending-approval actions count as restrictions, worst case).
TERM: restriction-day: one day of an innocent account being restricted, weighted by the persona weight from
      config/evaluation.yaml so vulnerable people count double. A wrong lien's 30 waiting days count here (N4).
TERM: amount cache: runs/level21/amounts/<world_id>.parquet holding payment_id -> amount_paise for successful
      credits of a regenerated test world. It is git-ignored because world data stays out of the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from core.config_validator import load_yaml
from core.event_clock import ist_to_world_minute
from decisions.account_calibration import calibrate_account_score, load_account_calibrator
from decisions.action_chooser import (
    FREEZE_ACTION_NAME,
    LIEN_ACTION_NAME,
    NO_ACTION_NAME,
    ActionCase,
    ComplaintRef,
    choose_action,
    compute_candidate,
    restricted_share,
)
from decisions.action_config import DEFAULT_COSTS_PATH, DecisionCosts, load_decision_costs
from decisions.action_store import costs_file_sha256
from decisions.mule_account_model import account_model_feature_names
from evaluation.onnx_export import onnx_probabilities, open_session
from evaluation.truth import TruthStore, load_truth
from features.day_close import account_score_matrix

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
EVALUATION_CONFIG_PATH: Path = REPO_ROOT / "config" / "evaluation.yaml"
MODEL_PATH: Path = REPO_ROOT / "serving" / "model_repository" / "mule_account_xgb" / "1" / "model.onnx"
MODEL_CARD_PATH: Path = REPO_ROOT / "reports" / "level_18" / "model_cards" / "mule_account_xgb.json"
CALIBRATOR_PATH: Path = REPO_ROOT / "models" / "mule_account" / "account_isotonic.json"
DEFAULT_AMOUNTS_DIR: Path = REPO_ROOT / "runs" / "level21" / "amounts"

LEAST_HARM: str = "least_harm"
FREEZE_ONLY: str = "freeze_only"
LEAST_HARM_KS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
FREEZE_ONLY_THRESHOLDS: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)

COMPLAINT_SOURCES: frozenset[str] = frozenset({"complaint", "police_bulk"})
POLICE_SOURCE: str = "police_bulk"
FRAUD_VERDICT: str = "fraud"
MULE_ROLES: frozenset[str] = frozenset({"mule", "collector", "cash_out"})
GENUINE_ROLES: frozenset[str] = frozenset({"genuine", "victim"})
ALL_ROLES: frozenset[str] = MULE_ROLES | GENUINE_ROLES
MIN_COMPLAINTS_FOR_FREEZE_BASELINE: int = 2
RESTRICTIVE_ACTION_NAMES: frozenset[str] = frozenset(
    {
        "hold_reported_amount",
        "lien_on_disputed_amount",
        "suspend_digital_services",
        "temporary_debit_hold_rbi_draft",
        "full_account_freeze",
    }
)
WARN_OR_DELAY_ACTION_NAMES: frozenset[str] = frozenset({"pre_payment_warning", "short_payment_delay"})

SCORE_BATCH_ROWS: int = 20_000
FREEZE_ONLY_LABEL: str = (
    "baseline: what a freeze-only bank does; t<0.9 breaks ashFALL's last-resort rule and is shown only for comparison"
)

AccountKey = tuple[str, str]
RoleLookup = Callable[[str, str, datetime], str]
PersonaLookup = Callable[[str, str], str]

__all__ = [
    "AccountKey",
    "FREEZE_ONLY",
    "FREEZE_ONLY_LABEL",
    "FREEZE_ONLY_THRESHOLDS",
    "LEAST_HARM",
    "LEAST_HARM_KS",
    "LabelRow",
    "PersonaLookup",
    "Policy",
    "PolicyOutcome",
    "RESTRICTIVE_ACTION_NAMES",
    "RoleLookup",
    "SnapshotRow",
    "WARN_OR_DELAY_ACTION_NAMES",
    "load_persona_weights",
    "load_test_manifest",
    "load_world_amounts",
    "main",
    "run_tradeoff",
    "simulate_policy",
]


@dataclass(frozen=True)
class Policy:
    """
    Purpose:
        One point of a policy curve: the policy name and its one parameter.

    Fields:
        name: LEAST_HARM or FREEZE_ONLY.
        param: k for least_harm (the restriction-day price multiplier), or t for freeze_only (the probability
            threshold). Must be a finite positive number, and t must be at most 1.

    Side effects / errors:
        Raises ValueError for an unknown policy name or a parameter outside its allowed range.
    """

    name: str
    param: float

    def __post_init__(self) -> None:
        """Refuses an unknown policy name or a parameter that cannot be a multiplier or probability."""
        if self.name not in (LEAST_HARM, FREEZE_ONLY):
            raise ValueError(f"policy name must be '{LEAST_HARM}' or '{FREEZE_ONLY}', got {self.name!r}")
        if not math.isfinite(self.param) or self.param <= 0.0:
            raise ValueError(f"policy parameter must be finite and positive, got {self.param!r}")
        if self.name == FREEZE_ONLY and self.param > 1.0:
            raise ValueError(f"freeze_only threshold must be at most 1, got {self.param!r}")


@dataclass(frozen=True)
class SnapshotRow:
    """
    Purpose:
        One account's daily snapshot, ready for the chooser: the account type the bank sees, the calibrated
        mule probability, the balance and the moment.

    Fields:
        bank_id: The bank that holds the account.
        snapshot_time: Timezone-aware time of the daily snapshot.
        mule_probability: Calibrated probability from 0 to 1 that the account is a mule account.
        balance_paise: Account balance in paise; the money at risk for an account case.
        account_type: Segment name the bank can see: "person" or "shop".

    Side effects / errors:
        Raises ValueError for a naive time, a probability outside 0 to 1, a negative balance or an unknown type.
    """

    bank_id: str
    snapshot_time: datetime
    mule_probability: float
    balance_paise: int
    account_type: str

    def __post_init__(self) -> None:
        """Checks the row before it can reach a case, so a bad snapshot fails loudly."""
        if self.snapshot_time.tzinfo is None:
            raise ValueError(f"snapshot_time must include a timezone, got {self.snapshot_time!r}")
        if not math.isfinite(self.mule_probability) or not 0.0 <= self.mule_probability <= 1.0:
            raise ValueError(f"mule_probability must be from 0 to 1, got {self.mule_probability!r}")
        if self.balance_paise < 0:
            raise ValueError(f"balance_paise must be zero or more, got {self.balance_paise!r}")
        if self.account_type not in ("person", "shop"):
            raise ValueError(f"account_type must be 'person' or 'shop', got {self.account_type!r}")


@dataclass(frozen=True)
class LabelRow:
    """
    Purpose:
        One bank-visible label row for an account, as the dataset stores it.

    Fields:
        label_id: The label reference, used as complaint_id.
        arrival_time: Timezone-aware time the label arrived.
        source: Who sent it, for example "complaint", "police_bulk" or "registry".
        verdict: The label verdict; only "fraud" labels count as complaints.
        payment_ids: Payment ids the label names, used to sum the disputed amount.
    """

    label_id: str
    arrival_time: datetime
    source: str
    verdict: str
    payment_ids: tuple[str, ...]


@dataclass(frozen=True)
class PolicyOutcome:
    """
    Purpose:
        The result of one policy point over all worlds: what it protected and what it cost innocent people.

    Fields:
        param: The policy point's parameter (k for least_harm, t for freeze_only).
        money_protected_paise: Sum over illicit accounts (truth role mule/collector/cash_out at decision time)
            of the maximum protected_paise of any single decision on that account while illicit; never a sum
            over days.
        genuine_restriction_days: Sum over genuine/victim decisions of restriction_days x restricted_share x
            persona weight; wrong liens' 30 days count here (N4).
        decisions_by_action: Number of decided account-days for every chosen action, including no_action.
        accounts_touched: Number of distinct accounts with at least one action other than no_action.
        genuine_shop_liens: Number of lien decisions placed on a shop account whose truth role was genuine/victim.
        illicit_accounts_total: Number of distinct accounts with at least one decision while its truth role was
            mule/collector/cash_out.
        illicit_accounts_actioned: Number of distinct illicit accounts given any action other than no_action.
        genuine_accounts_actioned_restrictive: Number of distinct genuine/victim accounts given a restrictive
            action (hold, lien, suspend, debit hold or freeze).
        genuine_accounts_warned_or_delayed: Number of distinct genuine/victim accounts given a warning or a delay.
    """

    param: float
    money_protected_paise: int
    genuine_restriction_days: float
    decisions_by_action: dict[str, int]
    accounts_touched: int
    genuine_shop_liens: int
    illicit_accounts_total: int
    illicit_accounts_actioned: int
    genuine_accounts_actioned_restrictive: int
    genuine_accounts_warned_or_delayed: int

    def to_json(self) -> dict[str, Any]:
        """Returns the point in the shape reports/level_21/tradeoff.json stores."""
        return {
            "param": self.param,
            "money_protected_paise": self.money_protected_paise,
            "genuine_restriction_days": self.genuine_restriction_days,
            "decisions_by_action": dict(sorted(self.decisions_by_action.items())),
            "accounts_touched": self.accounts_touched,
            "genuine_shop_liens": self.genuine_shop_liens,
            "illicit_accounts_total": self.illicit_accounts_total,
            "illicit_accounts_actioned": self.illicit_accounts_actioned,
            "genuine_accounts_actioned_restrictive": self.genuine_accounts_actioned_restrictive,
            "genuine_accounts_warned_or_delayed": self.genuine_accounts_warned_or_delayed,
        }


def load_persona_weights(path: Path = EVALUATION_CONFIG_PATH) -> tuple[dict[str, float], float]:
    """
    Purpose:
        Reads the vulnerable-persona weights and the default weight from config/evaluation.yaml.

    Inputs:
        path: The evaluation config file; default config/evaluation.yaml in this repository.

    Returns:
        (weights, default_weight): the persona weight map, for example {"retiree": 2.0, ...}, and the weight
        used for every other persona. Numbers are never retyped in code; they come from this file.
    """
    block = load_yaml(Path(path))["genuine_harm"]["persona_weights"]
    weights = {str(name): float(value) for name, value in block["weights"].items()}
    default_weight = float(block["default_weight"])
    return weights, default_weight


def _complaints_for_day(
    labels: Sequence[LabelRow],
    snapshot_time: datetime,
    disputed_by_label: Mapping[str, int],
) -> tuple[ComplaintRef, ...]:
    """
    Purpose:
        Builds the complaint references the bank holds at one snapshot time.

    Inputs:
        labels: All label rows for the account, in arrival order.
        snapshot_time: The snapshot moment; only labels that arrived strictly before it count.
        disputed_by_label: Summed credit amounts for fraud complaint labels, by label id.

    Returns:
        ComplaintRef records in label order. A label that arrives exactly at snapshot_time is ignored.

    Side effects / errors:
        Raises ValueError when a fraud complaint label is missing from the disputed amounts mapping, so a
        missing amount is never treated as zero.
    """
    complaints: list[ComplaintRef] = []
    for label in labels:
        if label.source not in COMPLAINT_SOURCES or label.verdict != FRAUD_VERDICT:
            continue
        if label.arrival_time >= snapshot_time:
            continue
        if label.label_id not in disputed_by_label:
            raise ValueError(f"label {label.label_id!r} has no disputed amount")
        complaints.append(
            ComplaintRef(
                complaint_id=label.label_id,
                disputed_paise=disputed_by_label[label.label_id],
                police_screened=label.source == POLICE_SOURCE,
            )
        )
    return tuple(complaints)


def _case_for_snapshot(
    world_id: str,
    account_id: str,
    row: SnapshotRow,
    complaints: tuple[ComplaintRef, ...],
) -> ActionCase:
    """
    Purpose:
        Builds the account ActionCase for one snapshot, with the money at risk equal to the whole balance.

    Inputs:
        world_id: The world the account belongs to.
        account_id: The account under suspicion.
        row: The snapshot values.
        complaints: The complaints that arrived before this snapshot.

    Returns:
        An account-kind ActionCase whose decided_at_minute is the snapshot time in whole minutes since epoch.
    """
    return ActionCase(
        case_id=f"{world_id}:{account_id}:{row.snapshot_time.isoformat()}",
        bank_id=row.bank_id,
        account_id=account_id,
        case_kind="account",
        account_type=row.account_type,
        mule_probability=row.mule_probability,
        balance_paise=row.balance_paise,
        payment_amount_paise=None,
        complaints=complaints,
        decided_at_minute=int(row.snapshot_time.timestamp() // 60),
    )


def _least_harm_decision(case: ActionCase, costs: DecisionCosts, policy: Policy) -> tuple[str, int]:
    """
    Purpose:
        Runs the real chooser with the restriction-day price multiplied by the policy's k.

    Inputs:
        case: The account case to decide.
        costs: The committed decision costs.
        policy: The least_harm policy point.

    Returns:
        (chosen_action, protected_paise) of the winning candidate.

    Side effects / errors:
        Lets ValueError from choose_action out; it can only happen when no_action is missing from the costs.
    """
    scaled_costs = replace(costs, restriction_day_cost_paise=round(costs.restriction_day_cost_paise * policy.param))
    choice = choose_action(case, scaled_costs)
    winner = next(candidate for candidate in choice.candidates if candidate.action == choice.chosen_action)
    return choice.chosen_action, winner.protected_paise


def _freeze_only_decision(case: ActionCase, costs: DecisionCosts, policy: Policy) -> tuple[str, int]:
    """
    Purpose:
        Runs the freeze-only baseline: freeze when the account has at least two complaints and its mule
        probability reaches the threshold, otherwise do nothing.

    Inputs:
        case: The account case to decide.
        costs: The committed decision costs.
        policy: The freeze_only policy point; its param is the probability threshold t.

    Returns:
        (chosen_action, protected_paise): the freeze protects the whole balance, no_action protects nothing.
    """
    if len(case.complaints) >= MIN_COMPLAINTS_FOR_FREEZE_BASELINE and case.mule_probability >= policy.param:
        freeze_candidate = compute_candidate(case, costs.actions[FREEZE_ACTION_NAME], costs)
        return FREEZE_ACTION_NAME, freeze_candidate.protected_paise
    return NO_ACTION_NAME, 0


def simulate_policy(
    rows_by_account: Mapping[AccountKey, Sequence[SnapshotRow]],
    labels_by_account: Mapping[AccountKey, Sequence[LabelRow]],
    disputed_by_label: Mapping[str, int],
    roles: RoleLookup,
    personas: PersonaLookup,
    costs: DecisionCosts,
    policy: Policy,
    *,
    persona_weights: Mapping[str, float] | None = None,
    default_persona_weight: float | None = None,
) -> PolicyOutcome:
    """
    Purpose:
        Simulates one policy point on hand-made or loaded account-day rows and returns its outcome.

    Inputs:
        rows_by_account: Daily snapshots per (world_id, account_id); each account's rows are walked in time order.
        labels_by_account: Label rows per (world_id, account_id), in arrival order.
        disputed_by_label: Summed credit amount for every fraud complaint label, by label id.
        roles: Callable roles(world_id, account_id, snapshot_time) returning the truth role at that snapshot.
        personas: Callable personas(world_id, account_id) returning the account's persona name.
        costs: The committed decision costs.
        policy: The policy point to run.
        persona_weights: Optional weight map; None reads config/evaluation.yaml.
        default_persona_weight: Optional default weight; None reads config/evaluation.yaml.

    Key logic:
        1. Walk each account's snapshots in time order. Skip a day while an earlier non-no_action decision is
           still active (decided_at + expiry_days > snapshot_time). Pending-approval actions count as
           restrictions (worst case).
        2. Build an account ActionCase from the snapshot and the complaints that arrived strictly before it.
        3. Decide with least_harm(k) through the real chooser, or with the freeze_only(t) baseline.
        4. Count the chosen action and record a new active until time for any action other than no_action.
        5. On a mule/collector/cash_out account keep the maximum protected_paise of any one decision for that
           account (never a sum over days), and count the account as actioned if any action is not no_action.
        6. On genuine/victim accounts add restriction_days x restricted_share x persona weight to
           genuine_restriction_days, count a lien on a shop as a genuine_shop_liens, and count the account in
           the restrictive or warned-or-delayed set.

    Returns:
        A PolicyOutcome for this policy point.

    Side effects / errors:
        Raises ValueError for a missing disputed payment amount, an unknown truth role, or a snapshot list that
        is not in time order (two snapshots at the same time).
    """
    if persona_weights is None or default_persona_weight is None:
        loaded_weights, loaded_default = load_persona_weights()
        persona_weights = loaded_weights if persona_weights is None else persona_weights
        default_persona_weight = loaded_default if default_persona_weight is None else default_persona_weight

    active_until: dict[AccountKey, datetime] = {}
    decisions_by_action: dict[str, int] = {}
    accounts_with_action: set[AccountKey] = set()
    illicit_max_protected: dict[AccountKey, int] = {}
    illicit_accounts_total: set[AccountKey] = set()
    illicit_accounts_actioned: set[AccountKey] = set()
    genuine_restrictive: set[AccountKey] = set()
    genuine_warned_or_delayed: set[AccountKey] = set()
    genuine_restriction_days = 0.0
    genuine_shop_liens = 0

    for key, rows in rows_by_account.items():
        world_id, account_id = key
        labels = labels_by_account.get(key, ())
        ordered_rows = sorted(rows, key=lambda snapshot: snapshot.snapshot_time)
        for index in range(1, len(ordered_rows)):
            if ordered_rows[index].snapshot_time == ordered_rows[index - 1].snapshot_time:
                raise ValueError(
                    f"account {account_id!r} in world {world_id!r} has two snapshots at "
                    f"{ordered_rows[index].snapshot_time.isoformat()}"
                )
        for row in ordered_rows:
            action_until = active_until.get(key)
            if action_until is not None and action_until > row.snapshot_time:
                continue
            complaints = _complaints_for_day(labels, row.snapshot_time, disputed_by_label)
            case = _case_for_snapshot(world_id, account_id, row, complaints)
            if policy.name == LEAST_HARM:
                chosen_action, protected_paise = _least_harm_decision(case, costs, policy)
            else:
                chosen_action, protected_paise = _freeze_only_decision(case, costs, policy)

            decisions_by_action[chosen_action] = decisions_by_action.get(chosen_action, 0) + 1
            if chosen_action != NO_ACTION_NAME:
                accounts_with_action.add(key)
                expiry_days = costs.actions[chosen_action].expiry_days
                active_until[key] = row.snapshot_time + timedelta(days=expiry_days)

            truth_role = roles(world_id, account_id, row.snapshot_time)
            if truth_role not in ALL_ROLES:
                raise ValueError(f"unknown truth role {truth_role!r} for account {account_id!r} in world {world_id!r}")
            if truth_role in MULE_ROLES:
                illicit_accounts_total.add(key)
                if chosen_action != NO_ACTION_NAME:
                    illicit_accounts_actioned.add(key)
                previous = illicit_max_protected.get(key, 0)
                if protected_paise > previous:
                    illicit_max_protected[key] = protected_paise
                else:
                    illicit_max_protected.setdefault(key, 0)
            elif truth_role in GENUINE_ROLES:
                if chosen_action in RESTRICTIVE_ACTION_NAMES:
                    genuine_restrictive.add(key)
                elif chosen_action in WARN_OR_DELAY_ACTION_NAMES:
                    genuine_warned_or_delayed.add(key)
                action_policy = costs.actions[chosen_action]
                share = restricted_share(action_policy, protected_paise, row.balance_paise)
                persona = personas(world_id, account_id)
                weight = float(persona_weights.get(persona, default_persona_weight))
                genuine_restriction_days += action_policy.restriction_days * share * weight
                if chosen_action == LIEN_ACTION_NAME and row.account_type == "shop":
                    genuine_shop_liens += 1

    return PolicyOutcome(
        param=policy.param,
        money_protected_paise=sum(illicit_max_protected.values()),
        genuine_restriction_days=genuine_restriction_days,
        decisions_by_action=decisions_by_action,
        accounts_touched=len(accounts_with_action),
        genuine_shop_liens=genuine_shop_liens,
        illicit_accounts_total=len(illicit_accounts_total),
        illicit_accounts_actioned=len(illicit_accounts_actioned),
        genuine_accounts_actioned_restrictive=len(genuine_restrictive),
        genuine_accounts_warned_or_delayed=len(genuine_warned_or_delayed),
    )


# ---------------------------------------------------------------------------------------------------------------------
# Command-line loading: test datasets, amount cache, snapshots scored by the frozen account model
# ---------------------------------------------------------------------------------------------------------------------


def load_test_manifest(dataset_dir: Path) -> dict[str, Any]:
    """
    Purpose:
        Reads one dataset's manifest.json and refuses it unless its split is exactly "test".

    Inputs:
        dataset_dir: The dataset folder with manifest.json, snapshots.parquet, labels.parquet.

    Returns:
        The parsed manifest dictionary.

    Side effects / errors:
        Raises FileNotFoundError when manifest.json is missing and ValueError when the split is not "test" or
        the manifest lists no worlds.
    """
    manifest_path = Path(dataset_dir) / "manifest.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    split = manifest.get("split")
    if split != "test":
        raise ValueError(f"refusing dataset {Path(dataset_dir).name}: manifest split is {split!r}, not 'test'")
    worlds = manifest.get("worlds")
    if not isinstance(worlds, list) or not worlds:
        raise ValueError(f"dataset {Path(dataset_dir).name} manifest lists no worlds")
    return manifest


def load_world_amounts(amounts_dir: Path, world_id: str) -> dict[str, int]:
    """
    Purpose:
        Reads one world's cached credits from runs/level21/amounts/<world_id>.parquet.

    Inputs:
        amounts_dir: Folder holding one parquet file per regenerated world.
        world_id: The world whose amount cache is read.

    Returns:
        Mapping payment_id -> amount_paise for successful credits.

    Side effects / errors:
        Raises FileNotFoundError when the cache file is missing, and ValueError for a malformed or duplicate row.
    """
    path = Path(amounts_dir) / f"{world_id}.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"amount cache for world {world_id} not found at {path}; regenerate the test worlds first"
        )
    table = pq.read_table(path, columns=["payment_id", "amount_paise"])
    amounts: dict[str, int] = {}
    for payment_id, amount_paise in zip(
        table.column("payment_id").to_pylist(), table.column("amount_paise").to_pylist(), strict=True
    ):
        if not isinstance(payment_id, str) or not payment_id:
            raise ValueError(f"amount cache {path} has a bad payment_id {payment_id!r}")
        if isinstance(amount_paise, bool) or not isinstance(amount_paise, int) or amount_paise < 0:
            raise ValueError(f"amount cache {path} has a bad amount for payment {payment_id!r}: {amount_paise!r}")
        if payment_id in amounts:
            raise ValueError(f"amount cache {path} lists payment {payment_id!r} more than once")
        amounts[payment_id] = amount_paise
    return amounts


def _load_labels_and_disputed(
    dataset_dir: Path,
    manifest: dict[str, Any],
    amounts_by_world: Mapping[str, Mapping[str, int]],
) -> tuple[dict[AccountKey, list[LabelRow]], dict[str, int]]:
    """
    Purpose:
        Reads labels.parquet and builds the per-account label rows and the disputed amount of every fraud
        complaint label from the amount cache.

    Inputs:
        dataset_dir: The dataset folder.
        manifest: Its manifest, whose worlds must be in amounts_by_world.
        amounts_by_world: world_id -> payment_id -> amount_paise for every manifest world.

    Returns:
        (labels_by_account, disputed_by_label): label rows grouped by (world_id, account_id) in arrival order,
        and the summed disputed paise of every fraud complaint label by label id.

    Side effects / errors:
        Raises ValueError when a label names a payment id missing from the amount cache, so a missing amount
        is never counted as zero.
    """
    manifest_worlds = {str(world["world_id"]) for world in manifest["worlds"]}
    table = pq.read_table(
        dataset_dir / "labels.parquet",
        columns=["world_id", "account_id", "label_id", "source", "verdict", "arrival_time", "payment_ids"],
    )
    labels_by_account: dict[AccountKey, list[LabelRow]] = {}
    disputed_by_label: dict[str, int] = {}
    for record in table.to_pylist():
        world_id = str(record["world_id"])
        if world_id not in manifest_worlds:
            raise ValueError(f"label world_id {world_id!r} is not listed in the manifest of {dataset_dir.name}")
        account_id = str(record["account_id"])
        label_id = str(record["label_id"])
        arrival_time = record["arrival_time"]
        if not isinstance(arrival_time, datetime) or arrival_time.tzinfo is None:
            raise ValueError(f"label {label_id!r} has no timezone-aware arrival_time: {arrival_time!r}")
        payment_ids = tuple(str(payment_id) for payment_id in (record["payment_ids"] or ()))
        source = str(record["source"])
        verdict = str(record["verdict"])
        label = LabelRow(
            label_id=label_id,
            arrival_time=arrival_time,
            source=source,
            verdict=verdict,
            payment_ids=payment_ids,
        )
        labels_by_account.setdefault((world_id, account_id), []).append(label)
        if source in COMPLAINT_SOURCES and verdict == FRAUD_VERDICT:
            world_amounts = amounts_by_world[world_id]
            disputed_paise = 0
            for payment_id in payment_ids:
                if payment_id not in world_amounts:
                    raise ValueError(
                        f"label {label_id!r} in world {world_id} names payment {payment_id!r} that is missing "
                        f"from the amount cache"
                    )
                disputed_paise += world_amounts[payment_id]
            disputed_by_label[label_id] = disputed_paise
    for labels in labels_by_account.values():
        labels.sort(key=lambda label: (label.arrival_time, label.label_id))
    return labels_by_account, disputed_by_label


def _calibrator_sha256_from_model_card() -> str:
    """
    Purpose:
        Reads the expected account calibrator sha256 from the committed account model card.

    Returns:
        The 64-character sha256 string the model card records for account_isotonic.json.
    """
    card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    sha: str = card["data"]["calibration"]["calibrator"]["sha256"]
    if not isinstance(sha, str) or len(sha) != 64:
        raise ValueError(f"model card {MODEL_CARD_PATH} has no 64-character calibrator sha256")
    return sha


def _load_snapshot_rows(
    dataset_dir: Path,
    manifest: dict[str, Any],
    costs: DecisionCosts,
    session: Any,
    calibrator: Any,
) -> tuple[dict[AccountKey, list[SnapshotRow]], int]:
    """
    Purpose:
        Reads the dataset's daily snapshots, scores every row with the frozen account model and calibrator, and
        groups the rows into SnapshotRow lists per (world_id, account_id).

    Inputs:
        dataset_dir: The dataset folder holding snapshots.parquet.
        manifest: Its parsed manifest (world ids and listed worlds).
        costs: The decision costs holding the bank product type to segment mapping.
        session: An open ONNX Runtime session for the frozen account model.
        calibrator: The loaded account isotonic calibrator.

    Returns:
        (rows_by_account, skipped_missing_balance): the snapshot rows grouped by account, and the number of
        snapshot rows skipped because current_balance_paise is null (a missing balance cannot be priced).

    Side effects / errors:
        Raises ValueError for a missing model feature column, a world id not in the manifest, an unknown bank
        account type, a non-datetime snapshot_time, or a raw score the calibrator refuses.
    """
    model_names = account_model_feature_names()
    schema_names = pq.read_schema(dataset_dir / "snapshots.parquet").names
    missing_features = [name for name in model_names if name not in schema_names]
    if missing_features:
        raise ValueError(f"{dataset_dir.name} snapshots lack account model features: {missing_features}")
    required_columns = list(
        dict.fromkeys(
            [
                "world_id",
                "bank_id",
                "account_id",
                "snapshot_time",
                "current_balance_paise",
                "account_type",
                *model_names,
            ]
        )
    )
    table = pq.read_table(dataset_dir / "snapshots.parquet", columns=required_columns)
    manifest_worlds = {str(world["world_id"]) for world in manifest["worlds"]}
    segments = costs.bank_account_type_segments
    rows_by_account: dict[AccountKey, list[SnapshotRow]] = {}
    skipped_missing_balance = 0

    for offset in range(0, table.num_rows, SCORE_BATCH_ROWS):
        batch = table.slice(offset, SCORE_BATCH_ROWS)
        records = batch.to_pylist()
        feature_rows = [{name: record[name] for name in model_names} for record in records]
        matrix = np.asarray(account_score_matrix(feature_rows), dtype=np.float64)
        raw_scores = onnx_probabilities(session, matrix)
        for record, raw_score in zip(records, raw_scores, strict=True):
            world_id = str(record["world_id"])
            if world_id not in manifest_worlds:
                raise ValueError(f"snapshot world_id {world_id!r} is not listed in the manifest of {dataset_dir.name}")
            snapshot_time = record["snapshot_time"]
            if not isinstance(snapshot_time, datetime) or snapshot_time.tzinfo is None:
                raise ValueError(f"snapshot row has no timezone-aware snapshot_time: {snapshot_time!r}")
            bank_product = record["account_type"]
            if bank_product not in segments:
                raise ValueError(f"snapshot account_type {bank_product!r} has no segment in bank_account_type_segments")
            balance_paise = record["current_balance_paise"]
            if balance_paise is None:
                skipped_missing_balance += 1
                continue
            probability = calibrate_account_score(calibrator, float(raw_score))
            account_id = str(record["account_id"])
            row = SnapshotRow(
                bank_id=str(record["bank_id"]),
                snapshot_time=snapshot_time,
                mule_probability=probability,
                balance_paise=int(balance_paise),
                account_type=str(segments[bank_product]),
            )
            rows_by_account.setdefault((world_id, account_id), []).append(row)
    return rows_by_account, skipped_missing_balance


def _truth_roles_and_personas(
    manifest: dict[str, Any],
    truth_root: Path,
) -> tuple[RoleLookup, PersonaLookup]:
    """
    Purpose:
        Builds the role and persona lookups for every world in one dataset manifest from the hidden truth.

    Inputs:
        manifest: The dataset manifest, whose world entries carry run_id and clock_start.
        truth_root: Root folder holding one truth folder per run_id.

    Returns:
        (roles, personas): roles(world_id, account_id, snapshot_time) gives the role at that snapshot's world
        minute; personas(world_id, account_id) gives the persona name from the truth store.
    """
    stores_by_run: dict[str, TruthStore] = {}
    stores_by_world: dict[str, TruthStore] = {}
    clock_starts: dict[str, date] = {}
    for world in manifest["worlds"]:
        world_id = str(world["world_id"])
        run_id = str(world["run_id"])
        if run_id not in stores_by_run:
            stores_by_run[run_id] = load_truth(Path(truth_root), run_id)
        stores_by_world[world_id] = stores_by_run[run_id]
        clock_starts[world_id] = date.fromisoformat(str(world["clock_start"]))

    def role_lookup(world_id: str, account_id: str, moment: datetime) -> str:
        """Returns the account's truth role at the snapshot's world minute."""
        store = stores_by_world.get(world_id)
        if store is None:
            raise ValueError(f"world_id {world_id!r} is not listed in the manifest")
        return store.role_at(account_id, ist_to_world_minute(moment, clock_starts[world_id]))

    def persona_lookup(world_id: str, account_id: str) -> str:
        """Returns the account's persona name from the truth store of its world."""
        store = stores_by_world.get(world_id)
        if store is None:
            raise ValueError(f"world_id {world_id!r} is not listed in the manifest")
        return store.persona_of(account_id)

    return role_lookup, persona_lookup


def run_tradeoff(
    dataset_dirs: Sequence[Path],
    truth_root: Path,
    out_path: Path,
    amounts_dir: Path = DEFAULT_AMOUNTS_DIR,
) -> dict[str, Any]:
    """
    Purpose:
        Runs all twelve policy points over the given test datasets and writes the JSON result.

    Inputs:
        dataset_dirs: Test dataset folders; any manifest whose split is not "test" is refused.
        truth_root: Root folder holding one hidden-truth folder per run_id.
        out_path: Where to write the JSON result.
        amounts_dir: Folder holding runs/level21/amounts/<world_id>.parquet with payment amounts.

    Key logic:
        1. Read and check every dataset manifest; refuse a non-test split.
        2. Load every world's amount cache; read labels and compute disputed amounts from the cache.
        3. Open the frozen account model, load the calibrator (checked against the model card), score every
           snapshot, group rows by account, and build truth role and persona lookups.
        4. Run simulate_policy once for each of the six least_harm k values and six freeze_only thresholds.
        5. Write the JSON document (SIMULATED, split test, datasets, hashes, policies, notes, worlds used and
           available, world ids). The chart is drawn by scripts/level21_tradeoff_chart.py.

    Returns:
        The JSON document that was written.

    Side effects:
        Reads dataset files and truth, writes out_path.
    """
    costs = load_decision_costs()
    calibrator_sha256 = _calibrator_sha256_from_model_card()
    calibrator = load_account_calibrator(CALIBRATOR_PATH, calibrator_sha256)
    actual_calibrator_sha256 = hashlib.sha256(CALIBRATOR_PATH.read_bytes()).hexdigest()
    if actual_calibrator_sha256 != calibrator_sha256:
        raise ValueError("account calibrator sha256 does not match the model card")
    session = open_session(MODEL_PATH)

    rows_by_account: dict[AccountKey, list[SnapshotRow]] = {}
    labels_by_account: dict[AccountKey, list[LabelRow]] = {}
    disputed_by_label: dict[str, int] = {}
    datasets_json: list[dict[str, Any]] = []
    world_ids: list[str] = []
    roles_lookup: dict[str, RoleLookup] = {}
    personas_lookup: dict[str, PersonaLookup] = {}
    skipped_missing_balance = 0

    for dataset_dir in dataset_dirs:
        dataset_path = Path(dataset_dir)
        manifest = load_test_manifest(dataset_path)
        content_hash = manifest.get("content_hash")
        if not isinstance(content_hash, str) or not content_hash:
            raise ValueError(f"dataset {dataset_path.name} manifest has no content_hash")
        amounts_by_world = {
            str(world["world_id"]): load_world_amounts(Path(amounts_dir), str(world["world_id"]))
            for world in manifest["worlds"]
        }
        dataset_world_ids = [str(world["world_id"]) for world in manifest["worlds"]]
        world_ids.extend(dataset_world_ids)
        datasets_json.append(
            {"name": dataset_path.name, "content_hash": content_hash, "worlds": len(dataset_world_ids)}
        )
        labels, disputed = _load_labels_and_disputed(dataset_path, manifest, amounts_by_world)
        labels_by_account.update(labels)
        for label_id, amount in disputed.items():
            if label_id in disputed_by_label:
                raise ValueError(f"label id {label_id!r} appears in more than one dataset")
            disputed_by_label[label_id] = amount
        snapshot_rows, skipped = _load_snapshot_rows(dataset_path, manifest, costs, session, calibrator)
        skipped_missing_balance += skipped
        rows_by_account.update(snapshot_rows)
        dataset_roles, dataset_personas = _truth_roles_and_personas(manifest, Path(truth_root))
        for world_id in dataset_world_ids:
            if world_id in roles_lookup:
                raise ValueError(f"world_id {world_id!r} appears in more than one dataset")
            roles_lookup[world_id] = dataset_roles
            personas_lookup[world_id] = dataset_personas

    def roles(world_id: str, account_id: str, moment: datetime) -> str:
        """Looks up the truth role of an account at a snapshot time in its own world."""
        lookup = roles_lookup.get(world_id)
        if lookup is None:
            raise ValueError(f"world_id {world_id!r} is not part of the simulation")
        return lookup(world_id, account_id, moment)

    def personas(world_id: str, account_id: str) -> str:
        """Looks up the persona name of an account in its own world."""
        lookup = personas_lookup.get(world_id)
        if lookup is None:
            raise ValueError(f"world_id {world_id!r} is not part of the simulation")
        return lookup(world_id, account_id)

    persona_weights, default_persona_weight = load_persona_weights()
    least_harm_outcomes: list[PolicyOutcome] = []
    for k_value in LEAST_HARM_KS:
        least_harm_outcomes.append(
            simulate_policy(
                rows_by_account,
                labels_by_account,
                disputed_by_label,
                roles,
                personas,
                costs,
                Policy(LEAST_HARM, k_value),
                persona_weights=persona_weights,
                default_persona_weight=default_persona_weight,
            )
        )
    freeze_only_outcomes: list[PolicyOutcome] = []
    for threshold in FREEZE_ONLY_THRESHOLDS:
        freeze_only_outcomes.append(
            simulate_policy(
                rows_by_account,
                labels_by_account,
                disputed_by_label,
                roles,
                personas,
                costs,
                Policy(FREEZE_ONLY, threshold),
                persona_weights=persona_weights,
                default_persona_weight=default_persona_weight,
            )
        )

    worlds_used = len(world_ids)
    worlds_available = worlds_used
    document: dict[str, Any] = {
        "simulated": True,
        "split": "test",
        "datasets": datasets_json,
        "costs_sha256": costs_file_sha256(DEFAULT_COSTS_PATH),
        "account_calibrator_sha256": calibrator_sha256,
        "worlds_used": worlds_used,
        "worlds_available": worlds_available,
        "world_ids": world_ids,
        "policies": {
            LEAST_HARM: [outcome.to_json() for outcome in least_harm_outcomes],
            FREEZE_ONLY: [outcome.to_json() for outcome in freeze_only_outcomes],
        },
        "notes": [
            "SIMULATED on test worlds only; no threshold or cost was tuned on these worlds.",
            f"freeze_only: {FREEZE_ONLY_LABEL}.",
            "Pending-approval actions count as restrictions (worst case).",
            "money_protected_paise sums, once per illicit account (truth role mule/collector/cash_out at "
            "decision time), the maximum protected_paise of any single decision on that account while illicit; "
            "it never sums over days.",
            "genuine_restriction_days sums restriction_days x restricted_share x persona weight on decisions "
            "whose truth role is genuine/victim; a wrong lien's 30 waiting days count here (N4).",
            "accounts_touched counts accounts with at least one action other than no_action.",
            "illicit_accounts_total counts accounts with at least one decision while the truth role is "
            "mule/collector/cash_out.",
            "illicit_accounts_actioned counts illicit accounts given any action other than no_action.",
            "genuine_accounts_actioned_restrictive counts genuine/victim accounts given a restrictive action "
            "(hold, lien, suspend, debit hold or freeze).",
            "genuine_accounts_warned_or_delayed counts genuine/victim accounts given a warning or a delay.",
            "decisions_by_action counts every decided account-day, including no_action.",
            "A decision with any action other than no_action blocks a re-decision while decided_at + expiry_days "
            "is after the snapshot time.",
            f"snapshot rows skipped because current_balance_paise is null: {skipped_missing_balance}.",
            "Payment amounts come from regenerating the same test worlds with the production builder; the cache "
            "lives under runs/level21/amounts and stays out of the repository.",
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return document


def main(argv: Sequence[str] | None = None) -> int:
    """
    Purpose:
        Command-line entry point for the SIMULATED trade-off curve.

    Inputs:
        argv: Argument list, or None to read sys.argv.

    Returns:
        0 when the JSON was written.
    """
    parser = argparse.ArgumentParser(description="SIMULATED least-harm vs freeze-only trade-off on test worlds")
    parser.add_argument("--datasets", nargs="+", required=True, help="test dataset folders to simulate")
    parser.add_argument("--truth-root", required=True, help="root folder holding one hidden-truth folder per run_id")
    parser.add_argument("--out", required=True, help="where to write tradeoff.json")
    parser.add_argument(
        "--amounts-dir",
        default=str(DEFAULT_AMOUNTS_DIR),
        help="folder holding runs/level21/amounts/<world_id>.parquet payment amounts",
    )
    args = parser.parse_args(argv)
    document = run_tradeoff(
        [Path(item) for item in args.datasets],
        Path(args.truth_root),
        Path(args.out),
        Path(args.amounts_dir),
    )
    print(f"wrote {args.out}: SIMULATED on {document['worlds_used']} of {document['worlds_available']} test worlds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
