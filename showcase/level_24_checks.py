# File: showcase/level_24_checks.py
# Purpose: The five checks of the Level 24 showcase: load, overload, a quiet topic, a dead model server, saved charts.
"""
WHAT: Checks 24-1 to 24-4 need the whole live plant with its model, which CI does not have. In FULL mode, on the
laptop, measure_plant() starts one plant, does everything the four checks need, removes it, and writes
reports/showcase/level_24/laptop_evidence.json. In QUICK mode the checks read that file, judge it again by the same
rules, and refuse it when one of the files it speaks for has changed. Check 24-5 reads the committed load report and
its saved charts in both modes.

WHY: A check that only looked at "status: PASS" in a file would believe anything. So every judge_... function gets the
bare numbers and decides by itself, today as on the day of the run.
"""

from __future__ import annotations

import asyncio
import platform
import secrets
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import orjson

from api.v1.bank_clients import SignedHttpBankClient
from api.v1.signing import SIGNATURE_SCHEME
from benchmarks.burst_capacity import ask
from benchmarks.decision_latency import load_latency_budget
from benchmarks.load_run import ANSWER_KINDS, REPORT_PATH, judge_step, load_plan, peak_rate, read_part
from core.config_validator import load_yaml
from features.live_risk_store import newest_live_moment
from scripts.build_live_dashboard import SECTIONS
from showcase.framework import PASS, CheckOutcome
from showcase.level_22_u import file_sha256, is_quick
from showcase.level_23_checks import require

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config" / "showcase_level_24.yaml"
EVIDENCE_PATH = REPO_ROOT / "reports" / "showcase" / "level_24" / "laptop_evidence.json"
#: The numbers of the last FULL run, whether they passed or not. No check reads them; they are for finding a cause.
UNJUDGED_PATH = EVIDENCE_PATH.with_name("laptop_numbers_unjudged.json")
RUN_COMMAND = "py -3.12 -m showcase --level 24 --part b"

#: The files the evidence speaks for. When one of them changes, the plant has to be measured again.
COVERED_FILES: tuple[str, ...] = (
    "showcase/level_24_checks.py",
    "showcase/level_24_plant.py",
    "benchmarks/k6/live_plant.js",
    "api/v1/bank_service.py",
    "api/v1/decision_scoring.py",
    "decisions/payment_scorer.py",
    "features/registry_prefetch.py",
    "features/idle_partitions.py",
    "features/live_account_risk.py",
    "infra/docker/gunicorn_conf.py",
)

#: The numbers of the one measurement of this run, once it was made.
_MEASURED: dict[str, Any] = {}


def setting(name: str) -> Any:
    """One value of config/showcase_level_24.yaml."""
    return load_yaml(CONFIG_PATH)["showcase_level_24"][name]["value"]


# ---------------------------------------------------------------------------------------------------------------------
# Measuring, on the laptop only
# ---------------------------------------------------------------------------------------------------------------------


async def measure_plant() -> dict[str, Any]:
    """Starts one plant with every part on, makes the four measurements, and removes it again."""
    # Imported here: only a FULL run needs Docker.
    from showcase.level_24_plant import DockerPlant

    plant = await DockerPlant.start(secrets.token_hex(8))
    try:
        await plant.use_configuration(pipeline=True, live_facts=True)
        return {
            # The quiet payment comes first, while nothing else has been sent.
            "24-3": await send_one_payment_into_silence(plant),
            "24-1": await short_load(plant),
            "24-2": await bursts(plant),
            "24-4": await stop_the_model_under_load(plant),
        }
    finally:
        await plant.stop()


async def short_load(plant: Any) -> dict[str, Any]:
    """The full measurement in small, see benchmarks/load_run.py. "beyond" and "after" are used by check 24-2."""
    plan = {**load_plan()[0], **setting("short_load")}
    summary = await plant.run_k6({
        "plan": plan, "run_id": plant.run_id, "api_url": plant.api_url_for_k6, "signature_scheme": SIGNATURE_SCHEME,
        "answer_kinds": list(ANSWER_KINDS), "feed": True, "complaints": True, **plant.bank_access(),
    })
    return {
        "steps_per_second": {str(rate): read_part(summary, f"step_{rate}") for rate in plan["step_rates"]},
        "beyond_per_second": plan["beyond_rate"],
        "beyond": read_part(summary, "beyond"),
        "after": read_part(summary, "after"),
    }


async def bursts(plant: Any) -> dict[str, Any]:
    """Sends bursts of 8, 16 and 32 decisions at the same moment, several times, and ten calm ones after each size."""
    signed = plant.bank_client
    by_size: dict[str, Any] = {}
    # No limit on our side. Otherwise the requests would queue here, and the burst would not be one.
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(base_url=plant.api_url, timeout=10, limits=limits) as http:
        client = SignedHttpBankClient(http, signed.bank_id, signed.api_key, signed.clock)
        for size in setting("burst_sizes"):
            answers: Counter[str] = Counter()
            for _ in range(setting("burst_repetitions")):
                burst = await asyncio.gather(*(ask(client, plant.run_id, number) for number in range(size)))
                answers.update(answer.outcome for answer in burst)
                await asyncio.sleep(1)
            calm = Counter([(await ask(client, plant.run_id, number)).outcome for number in range(10)])
            by_size[str(size)] = {"answers": dict(answers), "ten_calm_ones_after": dict(calm)}
    return {"repetitions": setting("burst_repetitions"), "bursts": by_size}


async def send_one_payment_into_silence(plant: Any) -> dict[str, Any]:
    """
    Reports one payment to an account nobody has used, and then sends nothing more. Waits until the account has a live
    score. The payment's partition gets no later message that could move the time forward; only the idle rule can.
    """
    account = f"acc_quiet_{uuid.uuid4().hex[:8]}"
    payment = {
        "payment_id": f"{plant.run_id}-{uuid.uuid4().hex}", "side": "credit", "account_id": account,
        "sender_bank_id": "bank_1", "receiver_bank_id": "bank_0", "counterparty_bank_id": "bank_1",
        "amount_paise": 500_000, "event_time": plant.now().isoformat(), "status": "success", "payee_type": "person",
        "channel": "upi_app", "balance_after_paise": 500_000,
    }
    await plant.bank_client.post("/v1/transactions", orjson.dumps(payment), uuid.uuid4().hex)
    sent, moment = time.monotonic(), None
    while moment is None and time.monotonic() - sent < setting("quiet_payment_max_wait_seconds"):
        await asyncio.sleep(0.2)
        moment = await asyncio.to_thread(newest_live_moment, plant.redis, plant.run_id, "bank_0", account)
    return {
        "scored_after_seconds": round(time.monotonic() - sent, 1) if moment else None,
        "score_includes_facts_up_to": moment.isoformat() if moment else None,
        "payment_time": payment["event_time"],
        "payments_sent_to_the_topic": 1,
    }


async def stop_the_model_under_load(plant: Any) -> dict[str, Any]:
    """Decisions and payments at the festival peak, in three phases: model server up, stopped, and up again."""
    seconds = setting("outage_phase_seconds")
    phases = {"before": await paced_payments(plant, seconds)}
    await asyncio.to_thread(plant.stop_model_server)
    try:
        scored_before = plant.pipeline_output().count("accounts scored")
        phases["while_stopped"] = await paced_payments(plant, seconds)
        refused = plant.pipeline_output().count("no answer from the model server, trying again")
        scored_while_stopped = plant.pipeline_output().count("accounts scored") - scored_before
    finally:
        await plant.start_model_server()
    phases["after"] = await paced_payments(plant, seconds)
    scored_after = plant.pipeline_output().count("accounts scored") - scored_before - scored_while_stopped
    return {
        "phases": phases,
        "live_scoring": {
            "tries_without_the_model": refused, "rounds_after_it_came_back": scored_after,
            "pipeline_still_running": plant.pipeline_running(),
        },
    }


async def paced_payments(plant: Any, seconds: int) -> dict[str, int]:
    """
    Sends decisions at a fixed pace and one completed payment with each, so live scoring has work too. Returns how the
    decisions were made, for example {"model": 80}.
    """
    per_second, pending = setting("outage_pace_per_second"), []
    begin = time.monotonic()
    for number in range(per_second * seconds):
        await asyncio.sleep(max(begin + number / per_second - time.monotonic(), 0))
        # Started without waiting for the answer: a slow answer must not slow the load down.
        pending.append(asyncio.create_task(ask(plant.bank_client, plant.run_id, number)))
        pending.append(asyncio.create_task(report_payment(plant, number)))
    answers = await asyncio.gather(*pending)
    return dict(Counter(answer.outcome for answer in answers if answer is not None))


async def report_payment(plant: Any, number: int) -> None:
    """One completed payment into one of twenty accounts."""
    payment = {
        "payment_id": f"{plant.run_id}-{uuid.uuid4().hex}", "side": "credit", "account_id": f"acc_outage_{number % 20}",
        "sender_bank_id": "bank_1", "receiver_bank_id": "bank_0", "counterparty_bank_id": "bank_1",
        "amount_paise": 1000 + number, "event_time": plant.now().isoformat(), "status": "success",
        "payee_type": "person", "channel": "upi_app", "balance_after_paise": 500_000,
    }
    await plant.bank_client.post("/v1/transactions", orjson.dumps(payment), uuid.uuid4().hex)


# ---------------------------------------------------------------------------------------------------------------------
# Judging, in both modes
# ---------------------------------------------------------------------------------------------------------------------


def lost_answers(answers: dict[str, int]) -> int:
    """How many requests got no answer. "lost:ReadError" and "lost:429" both count; so does k6's plain "lost"."""
    return sum(count for name, count in answers.items() if name.startswith("lost"))


def judge_short_load(numbers: dict[str, Any]) -> str:
    """24-1: with every part on, every step is within the budget and made by the model."""
    budget_ms, share = float(load_latency_budget()["max_ms"]), load_plan()[2]
    steps = numbers["steps_per_second"]
    wanted = [str(rate) for rate in setting("short_load")["step_rates"]]
    require(list(steps) == wanted, f"the steps are {list(steps)}, not {wanted}")
    for rate, step in steps.items():
        reasons = judge_step(step, budget_ms, share)
        require(not reasons, f"{rate} per second with everything on: {'; '.join(reasons)}")
    return ", ".join(
        f"{rate}/s: p50 {step['p50_ms']} ms, p99 {step['p99_ms']} ms" for rate, step in steps.items()
    ) + f" (budget {budget_ms:.0f} ms)"


def judge_overload(load: dict[str, Any], burst: dict[str, Any]) -> str:
    """
    24-2: no request of a burst is dropped; far beyond the capacity decisions move to the rules; afterwards the model
    makes them again.
    """
    sizes = [str(size) for size in setting("burst_sizes")]
    require(list(burst["bursts"]) == sizes, f"the bursts are {list(burst['bursts'])}, not {sizes}")
    for size, result in burst["bursts"].items():
        sent, answers = int(size) * burst["repetitions"], result["answers"]
        require(sum(answers.values()) == sent, f"{sum(answers.values())} results for {sent} requests of size {size}")
        require(lost_answers(answers) == 0, f"bursts of {size} dropped requests: {answers}")
        calm = result["ten_calm_ones_after"]
        require(calm == {"model": 10}, f"after the bursts of {size} the model did not take over again: {calm}")
    by_rules = sum(count for name, count in load["beyond"]["answers"].items() if name.startswith("rules"))
    require(by_rules > 0, f"{load['beyond_per_second']} per second were no overload; raise beyond_rate")
    after = load["after"]
    require(after["requests"] > 0, "nothing was sent after the overload")
    share = after["answers"].get("model", 0) / after["requests"]
    require(share >= load_plan()[2], f"after the overload the model made only {share:.0%} of the decisions")
    return (
        f"bursts of {', '.join(sizes)}: 0 dropped; at {load['beyond_per_second']}/s {by_rules} decisions by the rules, "
        f"{lost_answers(load['beyond']['answers'])} without an answer; afterwards {share:.0%} by the model"
    )


def judge_quiet_payment(numbers: dict[str, Any]) -> str:
    """24-3: the lone payment got a live score, and the score was made from facts that include it."""
    seconds = numbers["scored_after_seconds"]
    require(seconds is not None, "the lone payment never got a live score")
    require(numbers["payments_sent_to_the_topic"] == 1, "another payment was sent, so the topic was not quiet")
    includes = datetime.fromisoformat(numbers["score_includes_facts_up_to"])
    paid = datetime.fromisoformat(numbers["payment_time"])
    require(includes >= paid, f"the score only includes facts up to {includes}, the payment is from {paid}")
    return f"scored {seconds} s after the payment, with no further message"


def judge_outage(numbers: dict[str, Any]) -> str:
    """24-4: the rules take over while the model server is down, live scoring keeps trying, and both come back."""
    phases, live = numbers["phases"], numbers["live_scoring"]
    for name, answers in phases.items():
        require(lost_answers(answers) == 0, f"{name}: requests without an answer: {answers}")
    share = load_plan()[2]
    for name in ("before", "after"):
        made = phases[name].get("model", 0) / sum(phases[name].values())
        require(made >= share, f"{name} the outage the model made only {made:.0%} of the decisions: {phases[name]}")
    stopped = phases["while_stopped"]
    require(stopped.get("model", 0) == 0, f"the model answered although it was stopped: {stopped}")
    require(live["tries_without_the_model"] > 0, "live scoring never noticed the outage, so nothing was shown")
    require(live["pipeline_still_running"], "the pipeline did not survive the outage")
    require(live["rounds_after_it_came_back"] > 0, "no account was scored after the model server came back")
    return (
        f"while stopped {sum(stopped.values())} of {sum(stopped.values())} by the rules; live scoring tried "
        f"{live['tries_without_the_model']} times and made {live['rounds_after_it_came_back']} rounds afterwards"
    )


def judge_report(report: dict[str, Any]) -> str:
    """24-5: the load report has times and a peak for every configuration, and its peaks follow from its own steps."""
    budget_ms, share = float(load_latency_budget()["max_ms"]), load_plan()[2]
    require(report["budget_ms"] == budget_ms, f"the report was judged by {report['budget_ms']} ms, not {budget_ms} ms")
    require(list(report["configurations"]) == list(load_plan()[1]), "a configuration is missing in the report")
    peaks = []
    for name, result in report["configurations"].items():
        steps = {int(rate): step for rate, step in result["steps_per_second"].items()}
        peak = peak_rate({rate: judge_step(step, budget_ms, share) for rate, step in steps.items()})
        require(peak is not None, f"{name} did not even hold the festival peak within the budget")
        require(peak == result["peak_per_second"], f"{name}: the peak is {peak}, the report says otherwise")
        judge_charts(name, result["charts"])
        peaks.append(f"{name.replace('_', ' ')} {peak}/s, p99 {steps[peak]['p99_ms']} ms")  # type: ignore[index]
    pace = report["in_process_mode"]["payments_per_second"]
    require(all(value > 0 for value in pace.values()) and len(pace) == 3, f"the in-process part is incomplete: {pace}")
    return "peaks: " + "; ".join(peaks)


def judge_charts(name: str, charts: dict[str, str]) -> None:
    """Both files of a configuration exist, and every chart of the dashboard is in them."""
    require((REPO_ROOT / charts["picture"]).is_file(), f"{name}: the picture {charts['picture']} is missing")
    saved = orjson.loads((REPO_ROOT / charts["data"]).read_bytes())["sections"]
    titles = {section: [chart["title"] for chart in saved.get(section, [])] for section in SECTIONS}
    wanted = {section: [chart.title for chart in charts_] for section, charts_ in SECTIONS.items()}
    require(titles == wanted, f"{name}: the saved charts are not those of the dashboard")
    require(bool(saved[next(iter(SECTIONS))][0]["lines"]), f"{name}: the chart of the decisions is empty")


JUDGES = {
    "24-1": lambda checks: judge_short_load(checks["24-1"]),
    "24-2": lambda checks: judge_overload(checks["24-1"], checks["24-2"]),
    "24-3": lambda checks: judge_quiet_payment(checks["24-3"]),
    "24-4": lambda checks: judge_outage(checks["24-4"]),
}


# ---------------------------------------------------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------------------------------------------------


def write_evidence(checks: dict[str, Any]) -> None:
    """Writes the numbers of a run in which all four checks pass. Raises on the first that does not; the old stays."""
    for judge in JUDGES.values():
        judge(checks)
    document = {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "recorded_on": platform.platform(),
        "simulated": True,
        "checks": checks,
        "inputs_sha256": {name: file_sha256(REPO_ROOT / name) for name in COVERED_FILES},
    }
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_bytes(orjson.dumps(document, option=orjson.OPT_INDENT_2) + b"\n")


def read_evidence() -> dict[str, Any]:
    """The committed numbers. Refused when a covered file has changed since."""
    require(EVIDENCE_PATH.is_file(), f"{EVIDENCE_PATH} is missing; run {RUN_COMMAND}")
    document: dict[str, Any] = orjson.loads(EVIDENCE_PATH.read_bytes())
    # Our own list is walked, not the recorded one, so evidence that skipped a file cannot pass.
    changed = [
        name for name in COVERED_FILES if document["inputs_sha256"].get(name) != file_sha256(REPO_ROOT / name)
    ]
    require(not changed, f"changed since the evidence was recorded, run {RUN_COMMAND} again: {changed}")
    return document


def plant_check(check_id: str) -> Any:
    """The function of one of the checks 24-1 to 24-4. The first one that runs in FULL mode measures for all four."""

    async def run(workspace: Any) -> CheckOutcome:
        """Judges the numbers of this run, or in QUICK mode the committed ones."""
        del workspace
        if is_quick():
            document = read_evidence()
            key = f"recorded {document['recorded_at'][:10]}: {JUDGES[check_id](document['checks'])}"
            return CheckOutcome(key, document["checks"][check_id], status=PASS)
        if not _MEASURED:
            _MEASURED.update(await measure_plant())
            # Kept before they are judged: a failed check needs its numbers more than a passed one.
            UNJUDGED_PATH.parent.mkdir(parents=True, exist_ok=True)
            UNJUDGED_PATH.write_bytes(orjson.dumps(_MEASURED, option=orjson.OPT_INDENT_2) + b"\n")
        key = JUDGES[check_id](_MEASURED)
        if check_id == list(JUDGES)[-1]:
            write_evidence(_MEASURED)
        return CheckOutcome(key, _MEASURED[check_id], status=PASS)

    return run


async def check_report(workspace: Any) -> CheckOutcome:
    """24-5, the same in both modes: the committed load report and its charts."""
    del workspace
    require(REPORT_PATH.is_file(), f"{REPORT_PATH} is missing; run py -3.12 -m benchmarks.load_run")
    report = orjson.loads(REPORT_PATH.read_bytes())
    key = judge_report(report)
    numbers = {name: result["peak_per_second"] for name, result in report["configurations"].items()}
    return CheckOutcome(f"recorded {report['recorded_at'][:10]}: {key}", {"peak_per_second": numbers})
