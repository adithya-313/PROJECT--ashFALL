# File: llm/prompts/__init__.py
# Purpose: Load a prompt by its name and version. Every version is a text file of its own in this folder.
"""
To change a prompt
    Copy the newest file to the next version, change the copy, and raise the version where the prompt is loaded. Never
    change a file that has been used: stored explanations name the version they were made with.

The form of a file
    The instruction, and then as many examples as wanted. A line "=== facts" starts the question of an example, written
    the way FactSheet.describe_for_model writes it, and a line "=== answer" starts its good answer.
"""

from pathlib import Path

from llm.grounded_writer import Prompt

__all__ = ["load_prompt"]


def load_prompt(name: str, version: int) -> Prompt:
    """Reads one prompt. Example: ("analyst_copilot", 1) reads analyst_copilot_v1.txt. Raises when there is none."""
    path = Path(__file__).resolve().parent / f"{name}_v{version}.txt"
    text, *examples = path.read_text(encoding="utf-8").split("=== facts\n")
    pairs = [example.split("=== answer\n") for example in examples]
    return Prompt(name, version, text.strip(), tuple((facts.strip(), answer.strip()) for facts, answer in pairs))
