# File: tests/integration/test_simulated_analyst.py
# Purpose: Prove that the simulated analyst works the real queue in order, never past its capacity or its shift, and
#          leaves exactly one label per finished case.

from dataclasses import replace
from datetime import datetime, timedelta

import asyncpg
import numpy as np
import pytest

from api.v1.bank_scope import bank_scoped_transaction
from decisions.analyst_cases import read_case_queue
from evaluation.simulated_analyst import (
    evidence_strength,
    load_complaints_for_full_evidence,
    whole_cases_per_day,
    work_one_day,
)
from tests.integration.test_analyst_cases import BANK, COSTS, DECIDED_AT, RUN_ID, account_case, open_case
from world.analyst import AnalystParams

pytestmark = pytest.mark.anyio

SHIFT_START: datetime = DECIDED_AT + timedelta(hours=1)
#: Two analysts, 200 minutes per case, a 480-minute shift: two whole cases each, although the average rate is 4.8.
SMALL_TEAM = AnalystParams(
    accuracy_base=1.0, drop_weak_evidence=0.0, drop_overload=0.0, follows_score_share=0.0, minutes_per_case=200,
    analysts_on_shift=2, shift_minutes=480, accuracy_floor=0.5, score_threshold=0.5,
)


class ScriptedDraws:
    """Stands in for the random generator: hands out the given numbers in order, so a test can choose each draw."""

    def __init__(self, *draws: float) -> None:
        self.draws = list(draws)

    def random(self) -> float:
        """Returns the next scripted number."""
        return self.draws.pop(0)


async def open_liens(connection: asyncpg.Connection, count: int) -> list[int]:
    """Opens count lien cases whose harm falls from the first to the last, and returns their ids in queue order."""
    return [
        await open_case(connection, account_case(f"n{number}", 0.7, 2_000_000 - number * 10_000, (500_000,)))
        for number in range(count)
    ]


def test_evidence_strength_takes_the_stronger_of_complaints_and_model() -> None:
    assert evidence_strength(0, 0.5, 2) == 0.0
    assert evidence_strength(1, 0.5, 2) == 0.5
    assert evidence_strength(3, 0.5, 2) == 1.0
    assert evidence_strength(0, 0.9, 2) == pytest.approx(0.8)
    assert evidence_strength(0, 0.1, 2) == pytest.approx(0.8)
    assert evidence_strength(1, 0.9, 2) == pytest.approx(0.8)
    for bad in ((-1, 0.5, 2), (0, 1.1, 2), (0, 0.5, 0)):
        with pytest.raises(ValueError):
            evidence_strength(*bad)


def test_full_evidence_is_the_complaint_count_of_the_freeze_rule() -> None:
    assert load_complaints_for_full_evidence() == COSTS.min_complaints_for_freeze


def test_part_cases_of_several_analysts_never_add_up_to_an_extra_case() -> None:
    """Three analysts at 2.4 cases each average 7.2 a day, but only 6 are finished within the shift."""
    assert whole_cases_per_day(replace(SMALL_TEAM, analysts_on_shift=3)) == 6


async def test_a_day_stops_at_whole_cases_inside_the_shift(isolated_schema) -> None:
    """Seven waiting cases, room for four: the four worst are closed in pairs, the last pair within the shift."""
    connection, _ = isolated_schema
    case_ids = await open_liens(connection, 7)
    truth = {f"acc-n{number}": number % 2 == 0 for number in range(7)}
    before = await read_case_queue(connection, BANK, RUN_ID, 4, 100)

    async with bank_scoped_transaction(connection, BANK) as scoped:
        day = await work_one_day(scoped, BANK, RUN_ID, SMALL_TEAM, truth, np.random.default_rng(1), SHIFT_START)

    assert (day.capacity, day.open_at_start) == (whole_cases_per_day(SMALL_TEAM), 7) == (4, 7)
    assert day.queue_load == pytest.approx(7 / 4.8)
    assert [case.case_id for case in day.decided] == case_ids[:4]
    assert [(case.decided_at - SHIFT_START).total_seconds() / 60 for case in day.decided] == [200, 200, 400, 400]
    assert (day.overflow_count, day.overflow_harm_paise) == (3, before.overflow_harm_paise)
    assert day.overflow_harm_paise == sum(case.waiting_harm_paise for case in before.cases[4:])
    labels = await connection.fetch("SELECT account_id, verdict, via, arrival_time FROM labels ORDER BY account_id")
    assert [tuple(row)[:3] for row in labels] == [
        ("acc-n0", "fraud", "simulated_analyst"), ("acc-n1", "not_fraud", "simulated_analyst"),
        ("acc-n2", "fraud", "simulated_analyst"), ("acc-n3", "not_fraud", "simulated_analyst"),
    ]
    assert labels[3]["arrival_time"] == SHIFT_START + timedelta(minutes=400)
    reasons = await connection.fetch("SELECT reason FROM analyst_cases WHERE status = 'closed'")
    assert all(row["reason"].startswith("SIMULATED analyst judged") for row in reasons)

    next_day = await work_one_day(
        connection, BANK, RUN_ID, SMALL_TEAM, truth, np.random.default_rng(2), SHIFT_START + timedelta(days=1)
    )
    assert [case.case_id for case in next_day.decided] == case_ids[4:]
    assert next_day.overflow_count == 0
    assert await connection.fetchval("SELECT count(*) FROM labels") == 7


async def test_score_evidence_and_load_reach_the_analyst(isolated_schema) -> None:
    """
    Draws are bias then accuracy, per case. Case 1 copies the 0.7 score and so calls an innocent account a mule.
    Its accuracy would have been 0.65: base 0.9, less 0.1 for one complaint of two (strength 0.5), less 0.2 x 3/4
    for a load of 4. Case 2 judges for itself the next day at load 3, so 0.9 - 0.1 - 0.2 x 2/3 = 0.667, and a draw
    of 0.7 is a mistake.
    """
    connection, _ = isolated_schema
    await open_liens(connection, 4)
    team = replace(
        SMALL_TEAM, accuracy_base=0.9, drop_weak_evidence=0.2, drop_overload=0.2, follows_score_share=0.3,
        analysts_on_shift=1, minutes_per_case=480,
    )
    truth = {f"acc-n{number}": False for number in range(4)}

    first = await work_one_day(
        connection, BANK, RUN_ID, team, truth, ScriptedDraws(0.29, 0.0), SHIFT_START  # type: ignore[arg-type]
    )
    assert first.queue_load == 4.0
    assert (first.decided[0].followed_score, first.decided[0].said_mule) == (True, True)
    assert first.decided[0].accuracy == pytest.approx(0.65)

    second = await work_one_day(
        connection, BANK, RUN_ID, team, truth, ScriptedDraws(0.3, 0.7), SHIFT_START  # type: ignore[arg-type]
    )
    assert (second.decided[0].followed_score, second.decided[0].said_mule) == (False, True)


async def test_a_shift_cannot_work_on_a_case_from_the_future(isolated_schema) -> None:
    connection, _ = isolated_schema
    await open_liens(connection, 1)
    with pytest.raises(ValueError, match="before case"):
        await work_one_day(
            connection, BANK, RUN_ID, SMALL_TEAM, {"acc-n0": True}, np.random.default_rng(1),
            DECIDED_AT - timedelta(days=1),
        )
    assert await connection.fetchval("SELECT count(*) FROM labels") == 0


async def test_an_empty_queue_and_a_case_longer_than_the_shift(isolated_schema) -> None:
    connection, _ = isolated_schema
    day = await work_one_day(connection, BANK, RUN_ID, SMALL_TEAM, {}, np.random.default_rng(1), SHIFT_START)
    assert (day.decided, day.queue_load, day.overflow_harm_paise) == ((), 0.0, 0)
    with pytest.raises(ValueError, match="longer than"):
        await work_one_day(
            connection, BANK, RUN_ID, replace(SMALL_TEAM, minutes_per_case=481), {}, np.random.default_rng(1),
            SHIFT_START,
        )
