# File: evaluation/run_copilot_evaluation.py
# Purpose: Explain about 200 cases from several simulated engine days, check every value, and write the report.
"""
What this file does
    1. Simulates a world (SIMULATED people, payments and gangs) and runs it through the real engine.
    2. Lets the copilot explain the cases that were opened, with the real language model.
    3. Checks every value of every text a second time (evaluation/copilot_scoring.py).
    4. Goes on with the next world until there are enough explanations, and writes the files below. It stops after the
       first world when none of its texts may be shown.

What it writes, in reports/copilot/
    evaluation.json   the numbers, with the model, the prompt and the machine they belong to
    texts.json        every text with its fixed counterpart
    requests.json     what the model was asked, for benchmarks/copilot_soak.py
    review.md         20 pairs of texts to be read by hand; review_key.json says which one is the copilot's
    The first three are written after every world, so a run that is interrupted leaves what it has.

Run it with
    python -m evaluation.run_copilot_evaluation --llm-url http://localhost:8004
    python -m evaluation.run_copilot_evaluation --count-votes     after review.md has been filled in
It needs Postgres, Redis, Kafka, Triton and the LLM server, so it runs on the author's laptop.
Exit code 0 means that the bar was met, 1 that it was not.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from core.config_validator import load_yaml
from core.gpu_monitor import get_gpu_stats
from decisions.account_calibration import load_account_calibrator
from decisions.case_copilot import Copilot
from decisions.case_copilot_worker import PROMPT_NAME, PROMPT_VERSION
from decisions.case_reasons import AccountExplainer, load_case_reasons_config, load_explainer
from decisions.trace_worker import ACCOUNT_CALIBRATOR_PATH, ACCOUNT_CARD_PATH
from evaluation.copilot_cases import CaseCollector, DailyReview
from evaluation.copilot_scoring import Checked, summarize
from evaluation.copilot_template import count_votes, review_sheet
from features.account_keys import get_default_settings
from features.day_close import TritonAccountScorer
from llm.client import LlmClient
from llm.prompts import load_prompt
from llm.settings import load_llm_settings
from replay.engine_day import EngineDayOptions, run_engine_day
from replay.pipeline import feed_with_labels
from showcase.isolation import get_showcase_database_url
from showcase.level_16_support import RejectingTransport, host_redis_factory, host_side_redis_url
from showcase.level_19_live import require_services, running_services
from world.bank_connectors import MockBankConnectors, load_bank_modes
from world.bank_feed import BankFeed, resolve_bank_id
from world.bank_feed_config import load_bank_feed_config
from world.gang_config import gang_config_from_plain
from world.interactive_records import RunnerSettings
from world.interactive_runner import FastRunSettings, prepare_world
from world.replay_recording import RecordedWorld, record_world_for_replay

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config" / "copilot_evaluation.yaml"
GANG_PATH = REPO_ROOT / "showcase" / "fixtures" / "level_23" / "gang_same_day_complaint.yaml"
REPORT_DIR = REPO_ROOT / "reports" / "copilot"


def load_settings() -> dict[str, Any]:
    """The values of config/copilot_evaluation.yaml by name."""
    return {name: block["value"] for name, block in load_yaml(CONFIG_PATH).items()}


def gang_with(receiving_mules: int) -> dict[str, Any]:
    """The gang of Level 23 part c with more mules: this many receive from victims, and all are recruited first."""
    plain: dict[str, Any] = copy.deepcopy(load_yaml(GANG_PATH))
    for step in plain["gang"]["steps"]:
        if step["block"] == "acquire":
            step["params"]["count"] *= receiving_mules
        elif step["block"] == "scam":
            step["params"]["receiving_mules"] = receiving_mules
    return plain


def record_world(seed: int, settings: dict[str, Any]) -> tuple[RecordedWorld, BankFeed]:
    """Simulates one world and returns its records and what each bank gets to see of them. Needs a running loop."""
    run = FastRunSettings(seed, **settings["world_size"])
    prepared = prepare_world(run, None)
    modes, feed_config = load_bank_modes(), load_bank_feed_config()
    connectors = MockBankConnectors(
        # Nothing may be sent to a real address while a world is recorded.
        transports={bank: RejectingTransport() for bank in modes},
        modes=modes,
        account_bank_map={
            account: resolve_bank_id(ledger.bank_index, feed_config)
            for ledger in prepared.world.ledgers for account in ledger.accounts
        },
        clock_start=prepared.plan.clock.start_date,
        feed_config=feed_config,
        decision_timeout_seconds=feed_config.decision_timeout_seconds,
        loop=asyncio.get_running_loop(),
    )
    gang = gang_config_from_plain(gang_with(settings["receiving_mules"]))
    recorded = record_world_for_replay(run, RunnerSettings(fraud_enabled=True), connectors, gang_configs=(gang,))
    return recorded, feed_with_labels(recorded)


async def explain_world(seed: int, settings: dict[str, Any], explainer: AccountExplainer, copilot: Copilot,
                        cases: int) -> CaseCollector:
    """Runs one world through the engine until `cases` cases are explained, or to its end."""
    recorded, feed = record_world(seed, settings)
    review = DailyReview(settings["review_hours"], settings["review_accounts_per_bank"])
    collector = CaseCollector(sorted(load_bank_modes()), explainer, copilot, cases, review)
    await run_engine_day(
        recorded, feed, database_url=get_showcase_database_url(), base_redis_url=host_side_redis_url(),
        redis_client_factory=host_redis_factory, inspect=collector.look, before_drop_hook=collector.finish,
        scorer=TritonAccountScorer(get_default_settings().payee_risk_triton_http_url),
        options=EngineDayOptions(day_close_scores=True, live_scores=True, trace_complaints=True),
    )
    return collector


async def require_model(http: httpx.AsyncClient, model: str) -> None:
    """Raises RuntimeError unless the server answers and has this model. A world takes minutes, so this comes first."""
    try:
        answer = await http.get("/v1/models", timeout=10)
        answer.raise_for_status()
    except httpx.HTTPError as error:
        raise RuntimeError(f"the LLM server at {http.base_url} does not answer: {type(error).__name__}") from error
    served = [entry["id"] for entry in answer.json()["data"]]
    if model not in served:
        raise RuntimeError(f"the LLM server has {served}, not {model}")


def write_json(name: str, content: Any) -> None:
    """Writes one file of the report."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, indent=1, ensure_ascii=False, default=str)
    (REPORT_DIR / name).write_text(text + "\n", encoding="utf-8")


async def evaluate(llm_url: str) -> bool:
    """Runs the evaluation and writes its files. Returns True when the bar was met."""
    settings = load_settings()
    require_services(await asyncio.to_thread(running_services))
    card = json.loads(ACCOUNT_CARD_PATH.read_text(encoding="utf-8"))
    calibrator = load_account_calibrator(ACCOUNT_CALIBRATOR_PATH, card["data"]["calibration"]["calibrator"]["sha256"])
    explainer = load_explainer(load_case_reasons_config(), calibrator)
    llm_settings, prompt = load_llm_settings(), load_prompt(PROMPT_NAME, PROMPT_VERSION)

    checks: list[Checked] = []
    texts: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    worlds: list[dict[str, Any]] = []
    wanted = settings["explanations_wanted"]
    summary: dict[str, Any] = {}
    async with httpx.AsyncClient(base_url=llm_url) as http:
        await require_model(http, llm_settings.model)
        copilot = Copilot(LlmClient(http, llm_settings), llm_settings, prompt)
        for seed in settings["world_seeds"]:
            if len(checks) >= wanted:
                break
            world = await explain_world(seed, settings, explainer, copilot, settings["cases_per_world"])
            checks += world.checks
            texts += world.texts
            requests += world.requests
            worlds.append({"seed": seed, "explanations": len(world.checks), "reasons": world.reasons})
            summary = summarize(checks, wanted)
            print(f"world {seed}: {len(world.checks)} explanations, {len(checks)} of {wanted}", flush=True)
            write_json("evaluation.json", {
                "simulated": True, "written_at": datetime.now(timezone.utc).isoformat(), "machine": platform.node(),
                "model": llm_settings.model, "prompt": f"{prompt.name} v{prompt.version}",
                "prompt_sha256": prompt.sha256, "gpu_use_vram_power": get_gpu_stats(), "worlds": worlds,
                "summary": summary, "checks": [asdict(check) for check in checks],
            })
            write_json("texts.json", texts)
            write_json("requests.json", requests)
            if not any(text["status"] == "grounded" for text in texts):
                # A world takes many minutes. When no text of the first one may be shown, the others would not help.
                break

    page, key = review_sheet(
        [text for text in texts if text["status"] == "grounded"], settings["review_count"], settings["review_seed"]
    )
    (REPORT_DIR / "review.md").write_text(page, encoding="utf-8")
    write_json("review_key.json", key)
    print(json.dumps(summary, indent=1))
    return not summary["problems"]


def report_votes() -> bool:
    """Counts the filled review page. Returns True when the copilot got more votes than the fixed text."""
    key = json.loads((REPORT_DIR / "review_key.json").read_text(encoding="utf-8"))
    votes = count_votes((REPORT_DIR / "review.md").read_text(encoding="utf-8"), key)
    write_json("review_votes.json", votes)
    print(votes)
    return votes["open"] == 0 and votes["copilot"] > votes["template"]


def main() -> int:
    """Reads the command line and runs the chosen part."""
    parser = argparse.ArgumentParser(description="Evaluate the analyst copilot on simulated engine days.")
    parser.add_argument("--llm-url", default="http://localhost:8004")
    parser.add_argument("--count-votes", action="store_true")
    arguments = parser.parse_args()
    passed = report_votes() if arguments.count_votes else asyncio.run(evaluate(arguments.llm_url))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
