# File: showcase/level_21.py
# Purpose: Level 21 part-b showcase: the action chooser's least-harm choices, the freeze approval and webhook
#          path, the SIMULATED trade-off curve and chart, and stacked liens applied to a tiny world.
"""
WHAT: Level 21 part b proves the action chooser's behaviour on six checks: 21-1 stores five constructed
choices with their expected harm, 21-2 shows Mohan's tea stall left alone, 21-3 proves an unlawful lien is
refused, 21-4 proves a freeze waits for approval and places no world event, 21-5 verifies and prints the
committed SIMULATED trade-off curve, and 21-6 applies stacked liens to the tiny world and checks a genuine
shop is limited to an amount-scoped action.

WHY: The chooser must pick the least harmful lawful action, store its reasoning, tell the bank through a
signed webhook, and make its liens real inside the world. The trade-off curve shows what that costs innocent
people; it is SIMULATED on the 120 test worlds and is not tuned.

QUICK mode runs all six checks for real except that 21-5 verifies the committed JSON and never needs the
laptop test datasets; it needs Postgres only.
"""

from __future__ import annotations

from typing import Any

from showcase import level_21_checks as c
from showcase import level_21_u as u
from showcase.framework import CheckDefinition
from showcase.isolation import get_showcase_database_url
from showcase.preconditions import check_database

LEVEL_NUMBER = 21
LEVEL_TITLE = "Actions in the world: least-harm chooser, trade-off curve and liens (SIMULATED)"
NEEDS_DATABASE = True

WHAT_YOU_SAW = (
    "Level 21 part b exercised ashFALL's action chooser end to end. Five constructed cases (the worked lien, a "
    "strong mule without a complaint, the freeze case, Mohan's tea stall and stacked liens) got the expected "
    "actions and harms and were stored in a throwaway schema with the chooser's own expected_harm. Mohan's tea "
    "stall stayed no_action because the warning (6,380) and delay (8,720) cost more than doing nothing (6,000). "
    "A strong mule without a complaint could not be liened and got a short delay (760,100). The freeze case "
    "waited as pending_approval with one open approval task, sent an action.pending_approval webhook and placed "
    "no world event. The committed trade-off chart and JSON are SIMULATED on 120 of 120 test worlds: they show "
    "money protected against weighted genuine restriction-days for six least-harm k values and six freeze-only "
    "thresholds. Stacked liens made two action rows with separate complaints and both encumbrances appeared in "
    "the tiny world's encumbrance log; a shop with one complaint was limited to an amount-scoped action, and a "
    "wrong lien's 30 waiting days showed as 150,000 paise of genuine harm."
)


async def find_missing_preconditions() -> list[str]:
    """What the checks need: Postgres only; 21-5 reads the committed trade-off JSON without laptop datasets."""
    problems: list[str] = []
    database_problem = await check_database(get_showcase_database_url(), "docker compose up -d postgres")
    if database_problem is not None:
        problems.append(database_problem)
    return problems


def get_checks(quick: bool) -> list[CheckDefinition]:
    """Returns the six Level 21 part-b checks, in Section 6 order, all tagged part='b'."""
    del quick

    def d(name: str, kind: str, proves: str, run: Any, cause: str, where: str) -> CheckDefinition:
        """Builds one part-b check definition with part='b' and the given fields."""
        return CheckDefinition(
            name=name,
            kind=kind,
            proves=proves,
            run=run,
            likely_cause=cause,
            where_to_look=where,
            part="b",
        )

    return [
        d(
            "21-1 five constructed cases store the chooser's expected harm",
            "normal",
            "Five constructed cases (worked example, strong mule no complaint, freeze case, Mohan, stacked liens) "
            "get their expected action, reasons and expected harm; each is stored with save_action_choice in the "
            "isolated schema and the stored expected_harm equals the chooser's.",
            c.check_21_1_normal,
            "A case got another action or harm, or the stored decision disagrees with the chooser.",
            "decisions/action_chooser.py, decisions/action_store.py, showcase/level_21_checks.py",
        ),
        d(
            "21-2 Mohan's tea stall gets no_action",
            "edge",
            "A shop with p=0.02, balance 300,000 and no complaints gets no_action at 6,000 paise, and the reasons "
            "line (warning 6,380 / delay 8,720 vs no_action 6,000) is printed.",
            c.check_21_2_edge,
            "The chooser picked a restriction for a weak shop case, or a cost number changed.",
            "decisions/action_chooser.py, config/decision_costs.yaml",
        ),
        d(
            "21-3 strong mule without a complaint cannot be liened",
            "negative",
            "A strong mule (p=0.95, balance 1,000,000) with no complaint has its lien candidate unmet with the "
            "reason that a lien needs a disputed amount, and the chosen action is short_payment_delay at 760,100.",
            c.check_21_3_negative,
            "An unlawful lien was allowed, or the payment-level fallback changed.",
            "decisions/action_chooser.py (check_precondition), config/legal_actions.yaml",
        ),
        d(
            "21-4 freeze case waits for approval and places no world event",
            "edge",
            "The freeze case stores one pending_approval action and one open approval task; its webhook is "
            "action.pending_approval; action_payloads_to_outside_events places NO world event for it.",
            c.check_21_4_edge,
            "The freeze acted without approval, the task was missing, or a pending payload became a world event.",
            "decisions/action_store.py, decisions/action_webhooks.py, world/action_replay.py",
        ),
        d(
            "21-5 SIMULATED trade-off curve JSON and chart are complete",
            "normal",
            "reports/level_21/tradeoff.json is simulated, split test, both policies have six points, every number "
            "is finite and non-negative, and (when the laptop datasets exist) each dataset content_hash equals its "
            "manifest; the curve is printed as a table and the PNG is linked.",
            c.check_21_5_normal,
            "The committed trade-off result is missing, incomplete, negative, or stale against a dataset manifest.",
            "evaluation/level21_tradeoff.py, reports/level_21/tradeoff.json, reports/level_21/tradeoff.png",
        ),
        d(
            "21-6 stacked liens reach the world and a shop stays amount-scoped",
            "edge",
            "Stacked liens on one account store two action rows with separate complaint_ids and, through "
            "run_action_replay on the tiny world, both encumbrance ids appear in encumbrance_log; a shop with one "
            "complaint is limited to an amount-scoped action; a wrong lien's 30 waiting days appear in its "
            "genuine_harm_paise (150,000).",
            c.check_21_6_edge,
            "A lien row or complaint id was lost, the world did not log an encumbrance, or a shop got a broader "
            "action than amount_only.",
            "decisions/action_store.py, world/action_replay.py, decisions/action_chooser.py, "
            "config/decision_costs.yaml",
        ),
        CheckDefinition(
            "21u-1 normal",
            "normal",
            "Seeded cases visible on /engine/actions with reasons tab and expiry.",
            u.check_u_1,
            "Missing rows.",
            "showcase/level_21_u.py",
            part="u",
        ),
        CheckDefinition(
            "21u-2 consistency",
            "consistency",
            "Named values equal the API response.",
            u.check_u_2,
            "Mismatch.",
            "showcase/level_21_u.py",
            part="u",
        ),
        CheckDefinition(
            "21u-3 edge",
            "edge",
            "Stacked liens two segments; freeze approval only; empty and large state.",
            u.check_u_3,
            "Mismatch.",
            "showcase/level_21_u.py",
            part="u",
        ),
        CheckDefinition(
            "21u-4 negative",
            "negative",
            "API stopped shows Unavailable.",
            u.check_u_4,
            "Leak.",
            "showcase/level_21_u.py",
            part="u",
        ),
        CheckDefinition(
            "21u-5 gates",
            "normal",
            "Gates pass.",
            u.check_u_5,
            "Gate failure.",
            "showcase/level_21_u.py",
            part="u",
        ),
    ]
