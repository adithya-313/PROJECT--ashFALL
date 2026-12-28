# File: llm/settings.py
# Purpose: Read config/llm.yaml and refuse values the LLM layer cannot work with.
"""
What this file does
    Turns the settings file into one checked object. A wrong setting stops the program at the start with a clear
    message, instead of failing in the middle of an explanation.

Read next
    llm/client.py, which uses most of these settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.config_validator import load_yaml

__all__ = ["LLM_CONFIG_PATH", "LlmSettings", "load_llm_settings"]

LLM_CONFIG_PATH: Path = Path(__file__).resolve().parent.parent / "config" / "llm.yaml"


@dataclass(frozen=True)
class LlmSettings:
    """
    The values of config/llm.yaml; what each one means and why it has its value is written there.
    "frozen" means that nothing can change the object after it was made.
    """

    model: str
    request_timeout_seconds: int
    max_answer_tokens: int
    max_sentences: int
    trace_queue_size: int
    trace_send_timeout_seconds: int


def _whole_number(data: dict[str, Any], name: str, path: Path) -> int:
    """
    Reads one setting that must be a whole number of at least 1. Raises ValueError otherwise.
    True and False are refused by name, because Python would accept True as the number 1.
    """
    value = data[name].get("value") if isinstance(data.get(name), dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{path}: {name}.value must be a whole number of at least 1, got {value!r}")
    return value


def load_llm_settings(path: Path = LLM_CONFIG_PATH) -> LlmSettings:
    """
    Reads and checks the settings file.

    Returns the settings. Raises ValueError naming the setting that is missing or unusable.
    To change this: a new setting needs an entry in config/llm.yaml, a field in LlmSettings and a line below.
    """
    data = load_yaml(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the file holds no settings")
    model = data["model"].get("value") if isinstance(data.get("model"), dict) else None
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"{path}: model.value must be the name of a model, got {model!r}")
    return LlmSettings(
        model=model,
        request_timeout_seconds=_whole_number(data, "request_timeout_seconds", path),
        max_answer_tokens=_whole_number(data, "max_answer_tokens", path),
        max_sentences=_whole_number(data, "max_sentences", path),
        trace_queue_size=_whole_number(data, "trace_queue_size", path),
        trace_send_timeout_seconds=_whole_number(data, "trace_send_timeout_seconds", path),
    )
