# File: tests/unit/llm_layer/test_llm_is_guarded.py
# Purpose: Code in llm/ cannot reach the simulator's hidden truth, and the folder is classified as part of the engine.

from pathlib import Path

import pytest

from core import folder_check
from core.config_validator import load_yaml
from core.truth_import_check import find_truth_violations


@pytest.mark.parametrize(
    "forbidden", ["from evaluation.truth import load_truth\n", 'import os\nplace = os.environ["ASHFALL_TRUTH_DIR"]\n']
)
def test_a_file_in_llm_that_reaches_for_the_truth_is_caught(tmp_path: Path, forbidden: str) -> None:
    (tmp_path / "llm").mkdir()
    (tmp_path / "llm" / "copilot.py").write_text(forbidden, encoding="utf-8")
    [violation] = find_truth_violations(tmp_path)
    assert violation.startswith("llm/copilot.py:")


def test_llm_is_an_engine_folder() -> None:
    assert "llm" in load_yaml(folder_check.CLASSIFICATION_FILE)["folder_classification"]["engine"]
    assert "llm/" in load_yaml(folder_check.NEW_ENGINE_PATHS_FILE)["new_engine_paths"]["paths"]
