# File: tests/unit/test_console_model_facts.py
# Purpose: The Model page names the cuts the engine really uses, and functions that really exist (Console round 4).

import re
from pathlib import Path

import orjson
import pytest

from api.v1.console_model_facts import operating_points, score_readers
from api.v1.decision_scoring import DECISION_THRESHOLDS
from core.config import config

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_the_cuts_are_those_of_the_engine_and_of_the_comparison() -> None:
    comparison = orjson.loads((REPO_ROOT / "reports" / "level_18" / "console" / "comparison.json").read_bytes())
    hold, warn, review = operating_points(comparison)
    assert (hold.cut, warn.cut) == (DECISION_THRESHOLDS.hold, DECISION_THRESHOLDS.warn)
    assert (hold.share, warn.share) == (0.005, 0.02)
    assert review.model == "account" and review.cut == comparison["data"]["decision_cut"]["value"]


def test_every_named_function_exists_where_the_page_says() -> None:
    """A renamed or moved function would leave the page describing code that is gone."""
    for reader in score_readers():
        found = re.fullmatch(r"(\S+\.py) \((\w+)\)", reader.where)
        assert found is not None, reader.where
        assert f"def {found[2]}(" in (REPO_ROOT / found[1]).read_text(encoding="utf-8"), reader.where


@pytest.mark.parametrize(("switch", "words"), [(True, "live or from a closed day"), (False, "switched off")])
def test_the_live_switch_changes_what_liens_read_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch, switch: bool, words: str
) -> None:
    monkeypatch.setattr(config, "live_account_risk_enabled", switch)
    payment, _, liens = score_readers()
    assert words in liens.reads
    assert "never a live one" in payment.reads
