# File: tests/unit/test_write_handoff.py
# Purpose: Verifies the level-aware handoff generator is deterministic and grounded in the repository.

from __future__ import annotations

import re
from pathlib import Path

import pytest

from scripts import write_handoff
from scripts.write_handoff import build_document

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_write_handoff_is_deterministic() -> None:
    first = build_document(21)
    second = build_document(21)
    assert first == second
    assert first.encode("utf-8") == second.encode("utf-8")


def test_architect_line_present() -> None:
    document = build_document(21)
    assert "Account-level risk was not live at the end of this level" in document
    assert "built in Level 23c (amendment A-079)" in document


def test_level_22_lists_its_own_key_endpoints_and_limits() -> None:
    document = build_document(22)
    keys = document.split("## Config keys added in Level 22")[1].split("##")[0]
    assert keys.split() == ["-", "`console_writes_enabled`"]
    assert "- `/v1/console/{bank_id}/shadow-log`" in document
    assert "- `22-1` (deferred)" in document
    assert "clearing a person does not release their lien" in document
    assert "Account-level risk was not live" not in document


def test_config_keys_exist_in_core_config() -> None:
    document = build_document(21)
    config_text = (REPO_ROOT / "core" / "config.py").read_text(encoding="utf-8")
    # Only the config-key section matters; collect keys under that heading.
    section_match = re.search(
        r"## Config keys added in Level 21\n\n(.*?)\n\n## ",
        document,
        flags=re.DOTALL,
    )
    assert section_match is not None
    keys = re.findall(r"^- `([^`]+)`$", section_match.group(1), flags=re.MULTILINE)
    assert keys, "no config keys listed"
    for key in keys:
        assert re.search(rf"^\s*{re.escape(key)}\s*:", config_text, flags=re.MULTILINE), key


def test_generated_file_byte_identical_on_rerun(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(write_handoff, "HANDOFF_DIR", tmp_path)
    write_handoff.main(["--level", "21"])
    first = (tmp_path / "level_21.md").read_bytes()
    write_handoff.main(["--level", "21"])
    second = (tmp_path / "level_21.md").read_bytes()
    assert first == second


def test_level_23_lists_only_its_own_keys_and_says_what_is_missing() -> None:
    document = build_document(23)
    keys = document.split("## Config keys added in Level 23")[1].split("##")[0]
    assert re.findall(r"`(\w+)`", keys) == [
        "money_tracer_enabled", "money_tracer_pause_seconds",
        "live_account_risk_enabled", "live_account_risk_pause_seconds", "live_account_risk_kept_scores",
    ]
    assert "- `/v1/console/{bank_id}/traces/{trace_id}`" in document
    assert "- `23-1` (partial)" in document and "- `23-2` (built)" in document and "- `23-3` (built)" in document
    assert "- `23-4` (built)" in document and "- `23-5` (built)" in document
    assert "50 of them had no score at that moment, and 117 more" in document
    assert "of 25 similar complaints in the search, 12 did" in document
    assert "Held is not returned (L3)" in document
