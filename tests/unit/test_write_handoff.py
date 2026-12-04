# File: tests/unit/test_write_handoff.py
# Purpose: Verifies the Level 20 handoff generator is deterministic and grounded in the repository.

from __future__ import annotations

import re
from pathlib import Path

from scripts.write_handoff import OUTPUT_PATH, build_document

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_write_handoff_is_deterministic(tmp_path: Path) -> None:
    first = build_document()
    second = build_document()
    assert first == second
    assert first.encode("utf-8") == second.encode("utf-8")


def test_architect_line_present() -> None:
    document = build_document()
    assert "Account-level risk is not live" in document
    assert "Level 21's preflight decides where it is built" in document


def test_config_keys_exist_in_core_config() -> None:
    document = build_document()
    config_text = (REPO_ROOT / "core" / "config.py").read_text(encoding="utf-8")
    # Only the config-key section matters; collect keys under that heading.
    section_match = re.search(
        r"## Config keys added in Level 20\n\n(.*?)\n\n## ",
        document,
        flags=re.DOTALL,
    )
    assert section_match is not None
    keys = re.findall(r"^- `([^`]+)`$", section_match.group(1), flags=re.MULTILINE)
    assert keys, "no config keys listed"
    for key in keys:
        assert re.search(rf"^\s*{re.escape(key)}\s*:", config_text, flags=re.MULTILINE), key


def test_generated_file_byte_identical_on_rerun(tmp_path: Path) -> None:
    import subprocess
    import sys

    before = OUTPUT_PATH.read_bytes()
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "write_handoff.py")], check=True, cwd=REPO_ROOT)
    after = OUTPUT_PATH.read_bytes()
    assert before == after
