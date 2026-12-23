# File: evaluation/simulated_analyst.py
# Purpose: Let the simulated analyst work one day of a bank's case queue, with human limits and human mistakes.
"""
What this file does
    world/analyst.py decides ONE case as a pure function: accuracy falls when the evidence is weak and when the
    queue is longer than the team can handle, and sometimes the analyst just copies the model's score. This file
    connects that function to the real queue. It takes the cases in queue order, stops when the team's working day
    is full, and records each verdict with the same function a person's verdict goes through.

Why it lives in evaluation/
    The analyst function needs to know whether the account really is a mule, because it models being right or wrong
    about it. Only evaluation, showcase and tests may read that hidden truth, so neither decisions/ nor api/ may
    import this file. The truth is used for nothing but the draw; what is stored is only the analyst's verdict.

Every result here is SIMULATED: the labels carry via = 'simulated_analyst' and the reasons start with that word.

Who does what, and when
    Each analyst takes the next case when the last one is finished, so with A analysts the first A cases end one
    case-length into the shift, the next A cases two case-lengths in, and so on. An analyst never starts a case that
    would end after the shift, so the day holds A x floor(shift / minutes per case) cases.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import asyncpg
import numpy as np

from core.config_validator import load_yaml
from decisions.analyst_cases import (
    CASE_QUEUE_CONFIG_PATH,
    SIMULATED_REVIEWER,
    QueuedCase,
    decide_case_verdict,
    read_case_queue,
)
from world.analyst import AnalystOutcome, AnalystParams, daily_capacity_cases, decide_case

__all__ = [
    "AnalystDay",
    "DecidedCase",
    "evidence_strength",
    "load_complaints_for_full_evidence",
    "whole_cases_per_day",
    "work_one_day",
]


@dataclass(frozen=True)
class DecidedCase:
    """
    Purpose:
        One case the simulated analyst finished, with what is needed to judge the analyst afterwards.

    Fields:
        case_id: The analyst_cases row id.
        account_id: The account the verdict is about.
        said_mule: The verdict: True for "fraud".
        is_mule: The hidden truth. It is returned to evaluation code only and never stored.
        followed_score: True when the analyst copied the model's score.
        accuracy: The chance of a right judgement that applied to this case.
        decided_at: When the case was finished, in event time.
    """

    case_id: int
    account_id: str
    said_mule: bool
    is_mule: bool
    followed_score: bool
    accuracy: float
    decided_at: datetime


@dataclass(frozen=True)
class AnalystDay:
    """
    Purpose:
        What one simulated working day did to the queue.

    Fields:
        capacity: How many cases the team could finish.
        queue_load: Open cases at the start of the shift divided by the team's daily capacity.
        open_at_start: Open cases when the shift began.
        overflow_count: Cases ranked beyond the capacity, which nobody reached.
        overflow_harm_paise: The harm those cases leave waiting, in whole paise.
        decided: The finished cases, in queue order.
    """

    capacity: int
    queue_load: float
    open_at_start: int
    overflow_count: int
    overflow_harm_paise: int
    decided: tuple[DecidedCase, ...]


def load_complaints_for_full_evidence(path: Path = CASE_QUEUE_CONFIG_PATH) -> int:
    """
    Purpose:
        Reads how many complaints make the evidence of a case complete.

    Inputs:
        path: The queue settings file, normally config/case_queue.yaml.

    Returns:
        complaints_for_full_evidence.value, a whole number of at least 1.

    Side effects / errors:
        Reads the file. Raises ValueError when the entry is missing or is not a whole number of at least 1.
    """
    data = load_yaml(path)
    entry = data.get("complaints_for_full_evidence") if isinstance(data, dict) else None
    value = entry.get("value") if isinstance(entry, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{path}: complaints_for_full_evidence.value must be a whole number of at least 1")
    return value


def evidence_strength(complaint_count: int, mule_probability: float, complaints_for_full: int) -> float:
    """
    Purpose:
        Says how clear the evidence of a case is, from 0 (nothing to go on) to 1 (complete).

    Inputs:
        complaint_count: How many complaints the decision was based on.
        mule_probability: The calibrated probability stored on the decision, between 0 and 1.
        complaints_for_full: How many complaints count as complete evidence.

    Key logic:
        max(min(complaints / complaints_for_full, 1), |2 x probability - 1|). Either source is enough on its own:
        several victims, or a model that is sure one way or the other. A probability of 0.5 says nothing and gives
        0; both 0 and 1 give full strength, because certainty that an account is innocent is evidence too.

    Returns:
        A number between 0 and 1.

    Side effects / errors:
        None. Raises ValueError for a negative count, a probability outside 0 to 1, or complaints_for_full below 1.
    """
    if complaint_count < 0:
        raise ValueError(f"complaint_count must not be negative, got {complaint_count}")
    if not 0.0 <= mule_probability <= 1.0:
        raise ValueError(f"mule_probability must be between 0 and 1, got {mule_probability}")
    if complaints_for_full < 1:
        raise ValueError(f"complaints_for_full must be at least 1, got {complaints_for_full}")
    from_complaints = min(complaint_count / complaints_for_full, 1.0)
    from_model = abs(2.0 * mule_probability - 1.0)
    return max(from_complaints, from_model)


def whole_cases_per_day(params: AnalystParams) -> int:
    """
    Purpose:
        Counts the cases the team can FINISH in one shift.

    Inputs:
        params: The analyst parameters drawn for the world.

    Key logic:
        Each analyst finishes floor(shift minutes / minutes per case) cases. daily_capacity_cases in world/analyst.py
        returns the average rate, which may contain part of a case; it is right for the queue load, but counting with
        it could let the last case end after the shift.

    Returns:
        Analysts on shift times whole cases per analyst; 0 when one case is longer than the shift.
    """
    return params.analysts_on_shift * (params.shift_minutes // params.minutes_per_case)


def _simulated_reason(outcome: AnalystOutcome, strength: float, queue_load: float) -> str:
    """
    Purpose:
        Writes the reason stored with a simulated verdict, from the numbers that led to it.

    Inputs:
        outcome: What the analyst function answered.
        strength: The evidence strength of the case.
        queue_load: The load of the queue that day.

    Returns:
        One sentence starting with "SIMULATED", so nobody can mistake it for a person's reason. It never says
        whether the verdict was right, because that is hidden truth.
    """
    how = "copied the model's score" if outcome.followed_score else "judged the evidence"
    return f"SIMULATED analyst {how} (evidence strength {strength:.2f}, queue load {queue_load:.2f})"


async def work_one_day(
    connection: asyncpg.Connection,
    bank_id: str,
    run_id: str,
    params: AnalystParams,
    truth: Mapping[str, bool],
    rng: np.random.Generator,
    shift_start: datetime,
) -> AnalystDay:
    """
    Purpose:
        Works one shift of the bank's queue and stores one verdict, and so one label, per finished case.

    Inputs:
        connection: An open connection; the caller owns it and sets app.bank_id.
        bank_id: The bank whose queue is worked.
        run_id: The run whose cases are worked.
        params: The analyst parameters drawn for this world.
        truth: account_id -> True when the account really is a mule. Every worked account must be in it.
        rng: The analyst's own random stream; exactly two draws are taken per finished case.
        shift_start: When the shift begins, in event time and with a timezone.

    Key logic:
        1. Read the queue as it stands at the start of the shift. The order is fixed for the day, and cases beyond
           the capacity stay open for the next one.
        2. The queue load is the open cases divided by the team's daily rate. A long queue tires everybody, so the
           same load applies to every case of the day.
        3. For each case in order: work out its finishing time, its evidence strength and two random draws, ask
           decide_case for the verdict, and store it with decide_case_verdict.

    Returns:
        The AnalystDay.

    Side effects / errors:
        Closes cases and writes labels, one transaction per case. Raises ValueError when the team cannot finish a
        single case, KeyError when an account has no truth, and whatever decide_case_verdict raises, for example for
        a case that opened after its finishing time: a shift may only work on cases that already exist.
    """
    capacity = whole_cases_per_day(params)
    if capacity < 1:
        raise ValueError(
            f"one case takes {params.minutes_per_case} minutes, longer than the {params.shift_minutes}-minute shift"
        )
    complaints_for_full = load_complaints_for_full_evidence()
    queue = await read_case_queue(connection, bank_id, run_id, capacity, limit=capacity)
    queue_load = queue.total_open / daily_capacity_cases(params)

    decided: list[DecidedCase] = []
    for position, case in enumerate(queue.cases):
        finished_rounds = position // params.analysts_on_shift + 1
        decided_at = shift_start + timedelta(minutes=finished_rounds * params.minutes_per_case)
        decided.append(
            await _decide_one(
                connection, bank_id, case, params, truth[case.account_id], rng, queue_load, complaints_for_full,
                decided_at,
            )
        )
    return AnalystDay(
        capacity=capacity,
        queue_load=queue_load,
        open_at_start=queue.total_open,
        overflow_count=queue.overflow_count,
        overflow_harm_paise=queue.overflow_harm_paise,
        decided=tuple(decided),
    )


async def _decide_one(
    connection: asyncpg.Connection,
    bank_id: str,
    case: QueuedCase,
    params: AnalystParams,
    is_mule: bool,
    rng: np.random.Generator,
    queue_load: float,
    complaints_for_full: int,
    decided_at: datetime,
) -> DecidedCase:
    """
    Purpose:
        Decides one case of the day and stores the verdict.

    Inputs:
        connection, bank_id, params, rng: As in work_one_day.
        case: The case at its place in the queue.
        is_mule: The hidden truth about the account, used only by the analyst function.
        queue_load: The load that applies to the whole day.
        complaints_for_full: How many complaints count as complete evidence.
        decided_at: When the analyst finishes this case.

    Key logic:
        Both draws are always taken, first the one for copying the score and then the one for being right, so the
        random stream moves on by the same amount whatever the analyst does.

    Returns:
        The DecidedCase.

    Side effects / errors:
        Closes the case and writes its label through decide_case_verdict.
    """
    strength = evidence_strength(case.complaint_count, case.mule_probability, complaints_for_full)
    bias_draw = float(rng.random())
    accuracy_draw = float(rng.random())
    outcome = decide_case(is_mule, strength, queue_load, case.mule_probability, params, bias_draw, accuracy_draw)
    await decide_case_verdict(
        connection,
        bank_id,
        case.case_id,
        "fraud" if outcome.verdict_is_mule else "not_fraud",
        _simulated_reason(outcome, strength, queue_load),
        SIMULATED_REVIEWER,
        decided_at,
    )
    return DecidedCase(
        case_id=case.case_id,
        account_id=case.account_id,
        said_mule=outcome.verdict_is_mule,
        is_mule=is_mule,
        followed_score=outcome.followed_score,
        accuracy=outcome.accuracy,
        decided_at=decided_at,
    )
