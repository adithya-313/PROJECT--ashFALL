# File: showcase/level_21_checks.py
# Purpose: The six Level 21 part-b showcase checks. They prove the action chooser's choices on constructed
#          cases, the refusal of an unlawful lien, the freeze approval and webhook path, the SIMULATED
#          trade-off JSON and chart, and stacked liens applied to a tiny world through run_action_replay.
"""
WHAT: Each check_21_N function is one Level 21 part-b showcase check. Checks 21-1, 21-4 and 21-6 save real
chooser answers with decisions.action_store in the showcase's isolated schema; 21-2 and 21-3 run the real
chooser on hand-built cases; 21-5 reads the committed SIMULATED trade-off JSON and links its chart.

WHY: The chooser's promise is least harm: the worked example gets a lien, a weak tea stall is left alone, a
strong mule without a complaint cannot be liened, a freeze waits for an analyst, and a real lien reaches the
world as an encumbrance. The checks exercise those promises with the committed costs, legal actions and
persona weights, and never retype a number that lives in a config file.

QUICK mode runs all six checks for real; 21-5 never needs the laptop datasets because it verifies the committed
JSON and only compares dataset content hashes when those dataset folders exist on the laptop.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import orjson
from pydantic import SecretStr

from core.config import config
from core.config_validator import load_yaml
from core.event_clock import ManualClock
from decisions.action_chooser import (
    LIEN_ACTION_NAME,
    NO_ACTION_NAME,
    ActionCase,
    ActionChoice,
    CandidateAction,
    ComplaintRef,
    choose_action,
)
from decisions.action_config import DEFAULT_COSTS_PATH, DecisionCosts, load_decision_costs
from decisions.action_store import (
    StoredAction,
    StoredDecision,
    costs_file_sha256,
    load_stored_decision,
    save_action_choice,
)
from decisions.action_webhooks import build_action_webhook
from showcase.framework import CheckOutcome
from world.action_replay import action_payloads_to_outside_events, run_action_replay
from world.clock import WORLD_START_DATE
from world.fast_mode import FastRunSettings
from world.interactive_records import RunnerSettings

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_PATH: str = "config/showcase_level_21.yaml"
DATASETS_ROOT: Path = REPO_ROOT / "runs" / "full" / "datasets"

COSTS: DecisionCosts = load_decision_costs()
COSTS_SHA256: str = costs_file_sha256(DEFAULT_COSTS_PATH)

BANK_ID: str = "bank_0"
ACCOUNT_ID: str = "acc_person_000001"
SHOP_ACCOUNT_ID: str = "acc_shop_000001"
DECIDED_AT: datetime = datetime(2026, 9, 10, 12, 0, tzinfo=timezone.utc)

RUN_ID_1: str = "run-l21b-check-1"
RUN_ID_4: str = "run-l21b-check-4"
RUN_ID_6: str = "run-l21b-check-6"

EXPECTED_CASES: tuple[tuple[str, str, int], ...] = (
    ("worked example", "lien_on_disputed_amount", 1_162_500),
    ("strong mule no complaint", "short_payment_delay", 760_100),
    ("freeze case", "full_account_freeze", 75_000),
    ("Mohan", "no_action", 6_000),
    ("stacked liens", "lien_on_disputed_amount", 350_000),
)


def setting(name: str) -> Any:
    """Returns the value of one showcase setting from config/showcase_level_21.yaml."""
    return load_yaml(REPO_ROOT / CONFIG_PATH)["showcase_level_21"][name]["value"]


def _account_case(
    case_id: str,
    account_type: str,
    mule_probability: float,
    balance_paise: int,
    complaints: tuple[ComplaintRef, ...],
    *,
    account_id: str = ACCOUNT_ID,
) -> ActionCase:
    """Builds one valid account case for the committed chooser, decided at minute 100."""
    return ActionCase(
        case_id=case_id,
        bank_id=BANK_ID,
        account_id=account_id,
        case_kind="account",
        account_type=account_type,
        mule_probability=mule_probability,
        balance_paise=balance_paise,
        payment_amount_paise=None,
        complaints=complaints,
        decided_at_minute=100,
    )


def constructed_cases() -> list[tuple[str, ActionCase, str, int]]:
    """
    WHAT: Builds the five constructed cases of check 21-1 with their hand-checked chosen action and harm.
    The numbers come from the committed cost policy and the same hand calculations as
    tests/unit/decisions/test_action_chooser.py.
    """
    cases: list[tuple[str, ActionCase, str, int]] = [
        (
            "worked example",
            _account_case(
                "worked-example",
                "person",
                0.7,
                2_000_000,
                (ComplaintRef("c1", 500_000, False),),
            ),
            "lien_on_disputed_amount",
            1_162_500,
        ),
        (
            "strong mule no complaint",
            _account_case("strong-mule", "person", 0.95, 1_000_000, ()),
            "short_payment_delay",
            760_100,
        ),
        (
            "freeze case",
            _account_case(
                "freeze-case",
                "person",
                0.97,
                5_000_000,
                (
                    ComplaintRef("c1", 100_000, False),
                    ComplaintRef("c2", 150_000, False),
                    ComplaintRef("c3", 50_000, False),
                ),
            ),
            "full_account_freeze",
            75_000,
        ),
        (
            "Mohan",
            _account_case("mohan", "shop", 0.02, 300_000, (), account_id=SHOP_ACCOUNT_ID),
            "no_action",
            6_000,
        ),
        (
            "stacked liens",
            _account_case(
                "stacked-liens",
                "person",
                0.85,
                1_000_000,
                (ComplaintRef("c1", 400_000, False), ComplaintRef("c2", 400_000, False)),
            ),
            "lien_on_disputed_amount",
            350_000,
        ),
    ]
    return cases


def _candidate(choice: ActionChoice, action_name: str) -> CandidateAction:
    """Returns the one candidate for the named action, refusing a missing or repeated entry."""
    matches = [candidate for candidate in choice.candidates if candidate.action == action_name]
    if len(matches) != 1:
        raise ValueError(f"expected one candidate for {action_name}, found {len(matches)}")
    return matches[0]


def _webhook_document(run_id: str, stored_action: StoredAction, nonce: str) -> dict[str, Any]:
    """
    WHAT: Builds the signed webhook for one saved action row with a temporary showcase signing secret,
    restores the previous secret, and returns the parsed {"event_type", "payload"} document.
    """
    bank_id = str(setting("webhook_bank"))
    secret_field = f"bank_signing_secret_{bank_id}"
    saved = getattr(config, secret_field, None)
    try:
        setattr(config, secret_field, SecretStr(str(setting("webhook_secret"))))
        body, _headers = build_action_webhook(bank_id, run_id, stored_action, ManualClock(DECIDED_AT), nonce)
    finally:
        setattr(config, secret_field, saved)
    document: dict[str, Any] = orjson.loads(body)
    return document


async def _save_and_load(
    workspace: Any, run_id: str, case: ActionCase, choice: ActionChoice
) -> StoredDecision:
    """Saves one chooser answer in the isolated showcase schema and reads the stored decision back."""
    await save_action_choice(workspace.connection, run_id, case, choice, DECIDED_AT, COSTS_SHA256)
    return await load_stored_decision(workspace.connection, run_id, BANK_ID, case.case_id)


async def check_21_1_normal(workspace: Any) -> CheckOutcome:
    """
    21-1 normal: five constructed cases get their expected action, reason and harm, are stored with
    save_action_choice in the isolated schema, and the stored expected_harm equals the chooser's.
    """
    cases = constructed_cases()
    evidence_cases: list[dict[str, Any]] = []
    for (name, case, expected_action, expected_harm), (declared_name, declared_action, declared_harm) in zip(
        cases, EXPECTED_CASES, strict=True
    ):
        if name != declared_name or expected_action != declared_action or expected_harm != declared_harm:
            raise ValueError(f"constructed case {name} does not match its declared expectation")
        choice = choose_action(case, COSTS)
        if choice.chosen_action != expected_action or choice.expected_harm_paise != expected_harm:
            raise ValueError(
                f"case {name}: chooser chose {choice.chosen_action} at {choice.expected_harm_paise}, "
                f"expected {expected_action} at {expected_harm}"
            )
        if not choice.reasons:
            raise ValueError(f"case {name}: the chooser gave no reasons")
        stored = await _save_and_load(workspace, RUN_ID_1, case, choice)
        if stored.chosen_action != choice.chosen_action or stored.expected_harm_paise != choice.expected_harm_paise:
            raise ValueError(
                f"case {name}: stored decision says {stored.chosen_action} at {stored.expected_harm_paise}, "
                f"chooser says {choice.chosen_action} at {choice.expected_harm_paise}"
            )
        if stored.expected_harm_paise != expected_harm:
            raise ValueError(f"case {name}: stored expected_harm {stored.expected_harm_paise} != {expected_harm}")
        evidence_cases.append(
            {
                "name": name,
                "chosen_action": choice.chosen_action,
                "expected_harm_paise": choice.expected_harm_paise,
                "stored_decision_id": stored.decision_id,
                "stored_expected_harm_paise": stored.expected_harm_paise,
                "stored_actions": len(stored.actions),
                "reasons": list(choice.reasons),
            }
        )
    key = "5 of 5 constructed cases chosen and stored; stored expected_harm equals the chooser's"
    return CheckOutcome(key, {"cases": evidence_cases})


async def check_21_2_edge(workspace: Any) -> CheckOutcome:
    """
    21-2 edge: Mohan's tea stall (shop, p=0.02, balance 300,000, no complaints) gets no_action, and the
    reasons line that saved him (warning 6,380 / delay 8,720 vs no_action 6,000) is printed.
    """
    del workspace
    case = _account_case("mohan-tea-stall", "shop", 0.02, 300_000, (), account_id=SHOP_ACCOUNT_ID)
    choice = choose_action(case, COSTS)
    if choice.chosen_action != NO_ACTION_NAME or choice.expected_harm_paise != 6_000:
        raise ValueError(
            f"Mohan got {choice.chosen_action} at {choice.expected_harm_paise}, expected no_action at 6,000"
        )
    warning = _candidate(choice, "pre_payment_warning")
    delay = _candidate(choice, "short_payment_delay")
    if warning.expected_harm_paise != 6_380 or delay.expected_harm_paise != 8_720:
        raise ValueError(
            f"Mohan: warning {warning.expected_harm_paise}, delay {delay.expected_harm_paise}, "
            "expected 6,380 and 8,720"
        )
    no_action = _candidate(choice, NO_ACTION_NAME)
    printed_line = (
        f"Mohan's tea stall: no_action {no_action.expected_harm_paise:,} paise vs pre_payment_warning "
        f"{warning.expected_harm_paise:,} / short_payment_delay {delay.expected_harm_paise:,}; "
        f"{choice.reasons[0]}"
    )
    print(printed_line)
    key = f"Mohan no_action 6,000 paise (warning 6,380, delay 8,720); chosen {choice.chosen_action}"
    return CheckOutcome(
        key,
        {
            "printed_line": printed_line,
            "reasons": list(choice.reasons),
            "no_action_paise": no_action.expected_harm_paise,
            "warning_paise": warning.expected_harm_paise,
            "delay_paise": delay.expected_harm_paise,
        },
    )


async def check_21_3_negative(workspace: Any) -> CheckOutcome:
    """
    21-3 negative: a strong mule without a complaint (p=0.95, balance 1,000,000) cannot be liened: the lien
    candidate is unmet with its reason and the chosen fallback is short_payment_delay at 760,100 paise.
    """
    del workspace
    case = _account_case("strong-mule-no-complaint", "person", 0.95, 1_000_000, ())
    choice = choose_action(case, COSTS)
    lien = _candidate(choice, LIEN_ACTION_NAME)
    if lien.precondition_met or lien.unmet_reason != "no complaint: a lien needs a disputed amount":
        raise ValueError(
            f"lien should be refused with its reason, got met={lien.precondition_met} "
            f"reason={lien.unmet_reason!r}"
        )
    if choice.chosen_action != "short_payment_delay" or choice.expected_harm_paise != 760_100:
        raise ValueError(
            f"strong mule without a complaint chose {choice.chosen_action} at {choice.expected_harm_paise}, "
            "expected short_payment_delay at 760,100"
        )
    key = f"lien refused ({lien.unmet_reason}); chosen short_payment_delay 760,100 paise"
    return CheckOutcome(
        key,
        {
            "lien_precondition_met": lien.precondition_met,
            "lien_unmet_reason": lien.unmet_reason,
            "chosen_action": choice.chosen_action,
            "expected_harm_paise": choice.expected_harm_paise,
        },
    )


async def check_21_4_edge(workspace: Any) -> CheckOutcome:
    """
    21-4 edge: the freeze case stores one pending_approval action and one open approval task; its webhook is
    action.pending_approval, and action_payloads_to_outside_events places NO world event for it.
    """
    freeze_case = next(case for name, case, _, _ in constructed_cases() if name == "freeze case")
    choice = choose_action(freeze_case, COSTS)
    if not choice.needs_approval or choice.chosen_action != "full_account_freeze":
        raise ValueError(
            f"freeze case should need approval, chose {choice.chosen_action} needs={choice.needs_approval}"
        )
    stored = await _save_and_load(workspace, RUN_ID_4, freeze_case, choice)
    if len(stored.actions) != 1:
        raise ValueError(f"freeze case stored {len(stored.actions)} action rows, expected 1")
    action_row = stored.actions[0]
    if action_row.status != "pending_approval":
        raise ValueError(f"stored freeze action status is {action_row.status!r}, expected 'pending_approval'")
    task_rows = await workspace.connection.fetch(
        "SELECT status FROM approval_tasks WHERE action_id = $1", action_row.id
    )
    if len(task_rows) != 1 or task_rows[0]["status"] != "open":
        raise ValueError(f"expected one open approval task, got {[row['status'] for row in task_rows]}")
    document = _webhook_document(RUN_ID_4, action_row, "l21b-4-nonce")
    event_type = document.get("event_type")
    if event_type != "action.pending_approval":
        raise ValueError(f"pending approval webhook event_type is {event_type!r}, expected 'action.pending_approval'")
    payload = document["payload"]
    events, counts = action_payloads_to_outside_events([payload], WORLD_START_DATE)
    if events or counts.get("pending_approval_not_applied") != 1:
        raise ValueError(f"pending approval payload should place no world event, got events={events} counts={counts}")
    key = (
        f"1 pending_approval action + 1 open task; webhook action.pending_approval; "
        f"0 world events placed (counts {counts})"
    )
    return CheckOutcome(
        key,
        {
            "decision_id": stored.decision_id,
            "action_id": action_row.id,
            "action_status": action_row.status,
            "approval_tasks": [row["status"] for row in task_rows],
            "webhook_event_type": event_type,
            "outside_events": len(events),
            "counts": counts,
        },
    )


def _require_non_negative_number(value: Any, label: str) -> float:
    """Refuses a value that is not a finite non-negative real number, naming where it came from."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a finite non-negative number, got {value!r}")
    return float(value)


async def check_21_5_normal(workspace: Any) -> CheckOutcome:
    """
    21-5 normal: reports/level_21/tradeoff.json is SIMULATED, split test, both policies have six points,
    every number is finite and non-negative, and (when the laptop datasets exist) each dataset content_hash
    equals its manifest. Prints the curve as a table and links the PNG.
    """
    del workspace
    tradeoff_path = REPO_ROOT / str(setting("tradeoff_file"))
    if not tradeoff_path.is_file():
        raise ValueError(f"{tradeoff_path} does not exist; run the trade-off CLI and commit it")
    document: dict[str, Any] = json.loads(tradeoff_path.read_text(encoding="utf-8"))
    if document.get("simulated") is not True:
        raise ValueError(f"tradeoff.json simulated is {document.get('simulated')!r}, expected true")
    if document.get("split") != "test":
        raise ValueError(f"tradeoff.json split is {document.get('split')!r}, expected 'test'")
    points_per_policy = int(setting("points_per_policy"))
    policies = document.get("policies")
    if not isinstance(policies, dict):
        raise ValueError("tradeoff.json has no policies mapping")
    table_rows: list[dict[str, Any]] = []
    for policy_name in ("least_harm", "freeze_only"):
        points = policies.get(policy_name)
        if not isinstance(points, list) or len(points) != points_per_policy:
            raise ValueError(
                f"policy {policy_name} has {len(points) if isinstance(points, list) else 'no'} points, "
                f"expected {points_per_policy}"
            )
        for index, point in enumerate(points):
            if not isinstance(point, dict):
                raise ValueError(f"{policy_name}[{index}] is not an object")
            label = f"{policy_name}[{index}]"
            for field_name in (
                "param",
                "money_protected_paise",
                "genuine_restriction_days",
                "accounts_touched",
                "genuine_shop_liens",
            ):
                _require_non_negative_number(point.get(field_name), f"{label}.{field_name}")
            decisions = point.get("decisions_by_action")
            if not isinstance(decisions, dict):
                raise ValueError(f"{label}.decisions_by_action is not an object")
            for action_name, count in decisions.items():
                _require_non_negative_number(count, f"{label}.decisions_by_action[{action_name!r}]")
            table_rows.append({"policy": policy_name, **point})
    worlds_used = _require_non_negative_number(document.get("worlds_used"), "worlds_used")
    worlds_available = _require_non_negative_number(document.get("worlds_available"), "worlds_available")
    world_ids = document.get("world_ids")
    if worlds_available != int(setting("expected_worlds_available")):
        raise ValueError(
            f"worlds_available is {worlds_available}, expected {setting('expected_worlds_available')}"
        )
    if not isinstance(world_ids, list) or len(world_ids) != int(worlds_used) or len(set(world_ids)) != len(world_ids):
        raise ValueError("world_ids must be a unique list with one entry per world used")
    datasets = document.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("tradeoff.json lists no datasets")
    checked_hashes: list[str] = []
    for entry in datasets:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise ValueError(f"bad dataset entry in tradeoff.json: {entry!r}")
        manifest_path = DATASETS_ROOT / entry["name"] / "manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("split") != "test":
            raise ValueError(f"dataset {entry['name']} manifest split is {manifest.get('split')!r}, not 'test'")
        if manifest.get("content_hash") != entry.get("content_hash"):
            raise ValueError(
                f"dataset {entry['name']} content_hash {entry.get('content_hash')!r} != manifest "
                f"{manifest.get('content_hash')!r}"
            )
        checked_hashes.append(entry["name"])
    chart_rel = str(setting("tradeoff_chart"))
    chart_path = REPO_ROOT / chart_rel
    if not chart_path.is_file():
        raise ValueError(f"chart {chart_path} does not exist; run the trade-off CLI and commit it")
    lines = [
        "policy       param  money_protected_paise  genuine_restriction_days  accounts_touched  shop_liens",
    ]
    for row in table_rows:
        lines.append(
            f"{row['policy']:<12} {float(row['param']):<6g} {int(row['money_protected_paise']):<22d} "
            f"{float(row['genuine_restriction_days']):<25.2f} {int(row['accounts_touched']):<17d} "
            f"{int(row['genuine_shop_liens'])}"
        )
    lines.append(f"chart: {chart_rel}")
    printed_table = "\n".join(lines)
    print(printed_table)
    key = (
        f"SIMULATED, split test, {points_per_policy} points per policy, {int(worlds_used)} of "
        f"{int(worlds_available)} test worlds; dataset hashes checked {len(checked_hashes)} of {len(datasets)}"
    )
    return CheckOutcome(
        key,
        {
            "table": table_rows,
            "chart": chart_rel,
            "chart_link": chart_rel,
            "dataset_hashes_checked": checked_hashes,
            "printed_table": printed_table,
        },
    )


async def check_21_6_edge(workspace: Any) -> CheckOutcome:
    """
    21-6 edge: stacked liens on one mule account produce two action rows with separate complaint_ids and,
    through run_action_replay on the tiny world, both encumbrance ids appear in encumbrance_log; a shop
    with one complaint is limited to an amount-scoped action; a wrong lien's 30 waiting days appear in its
    genuine_harm_paise.
    """
    stacked_case = next(case for name, case, _, _ in constructed_cases() if name == "stacked liens")
    stacked_choice = choose_action(stacked_case, COSTS)
    stored = await _save_and_load(workspace, RUN_ID_6, stacked_case, stacked_choice)
    if len(stored.actions) != 2:
        raise ValueError(f"stacked liens stored {len(stored.actions)} action rows, expected 2")
    complaint_ids = [action_row.complaint_id for action_row in stored.actions]
    encumbrance_ids = [action_row.encumbrance_id for action_row in stored.actions]
    if complaint_ids != ["c1", "c2"] or encumbrance_ids != ["lien_c1", "lien_c2"]:
        raise ValueError(
            f"stacked liens rows are complaints {complaint_ids} encumbrances {encumbrance_ids}, "
            "expected ['c1', 'c2'] / ['lien_c1', 'lien_c2']"
        )
    payloads: list[dict[str, Any]] = []
    for index, action_row in enumerate(stored.actions):
        if action_row.status != "active":
            raise ValueError(f"stacked lien row status is {action_row.status!r}, expected 'active'")
        document = _webhook_document(RUN_ID_6, action_row, f"l21b-6-nonce-{index}")
        if document.get("event_type") != "action.applied":
            raise ValueError(
                f"active lien webhook event_type is {document.get('event_type')!r}, expected action.applied"
            )
        payloads.append(document["payload"])
    events, counts = action_payloads_to_outside_events(payloads, WORLD_START_DATE)
    if counts or len(events) != 2:
        raise ValueError(f"expected two lien events and no skipped counts, got {len(events)} events, counts {counts}")
    world_block = setting("quick_world")
    settings = FastRunSettings(
        int(world_block["seed"]),
        int(world_block["n_people"]),
        int(world_block["n_shops"]),
        int(world_block["n_days"]),
        str(world_block["range_name"]),
    )
    output = run_action_replay(settings, payloads, runner_settings=RunnerSettings(fraud_enabled=True))
    log = output.result.encumbrance_log
    placed_ids = {encumbrance_id for _minute, action_name, encumbrance_id in log if action_name == "place_lien"}
    missing = [encumbrance_id for encumbrance_id in encumbrance_ids if encumbrance_id not in placed_ids]
    if missing:
        raise ValueError(f"run_action_replay encumbrance_log lacks place_lien for {missing}")

    shop_case = _account_case(
        "genuine-shop-one-complaint",
        "shop",
        0.9,
        1_000_000,
        (ComplaintRef("c1", 500_000, False),),
        account_id=SHOP_ACCOUNT_ID,
    )
    shop_choice = choose_action(shop_case, COSTS)
    chosen_scope = COSTS.actions[shop_choice.chosen_action].scope
    if chosen_scope != "amount_only":
        raise ValueError(
            f"shop with one complaint chose {shop_choice.chosen_action} with scope {chosen_scope!r}, "
            "expected an amount_only action"
        )
    freeze_candidate = _candidate(shop_choice, "full_account_freeze")
    if freeze_candidate.precondition_met or "A2: a shop is limited to amount-scoped actions" not in str(
        freeze_candidate.unmet_reason
    ):
        raise ValueError(f"shop freeze should be refused by A2, got met={freeze_candidate.precondition_met}")
    lien_candidate = _candidate(shop_choice, LIEN_ACTION_NAME)
    if lien_candidate.genuine_harm_paise != 150_000:
        raise ValueError(
            f"wrong lien genuine_harm_paise is {lien_candidate.genuine_harm_paise}, expected 150,000 "
            "(0.1 innocent x 30 waiting days x Rs 500 x shop weight 2 x 0.5 share)"
        )
    waiting_days = COSTS.actions[LIEN_ACTION_NAME].restriction_days
    if waiting_days != 30:
        raise ValueError(f"lien restriction_days is {waiting_days}, expected 30 waiting days (N4)")
    key = (
        f"2 lien rows (lien_c1, lien_c2) and both in encumbrance_log; shop limited to "
        f"{shop_choice.chosen_action} (amount_only); wrong lien 30 days = 150,000 paise genuine harm"
    )
    return CheckOutcome(
        key,
        {
            "decision_id": stored.decision_id,
            "complaint_ids": complaint_ids,
            "encumbrance_ids": encumbrance_ids,
            "placed_in_encumbrance_log": sorted(placed_ids & set(encumbrance_ids)),
            "shop_chosen_action": shop_choice.chosen_action,
            "shop_chosen_scope": chosen_scope,
            "wrong_lien_genuine_harm_paise": lien_candidate.genuine_harm_paise,
            "wrong_lien_waiting_days": waiting_days,
        },
    )
