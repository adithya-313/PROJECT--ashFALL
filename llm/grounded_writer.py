# File: llm/grounded_writer.py
# Purpose: Turn a sheet of stored facts into a checked text: ask the model, check the form, fill in, check the values.
"""
What this file does
    This is the one way to get a text from the language model. The copilot and the agent call write_grounded and get
    either a text with the result of every check, or an error. Nobody can use the model and forget the check.

The way of one explanation
    facts -> llm/structured_output.py   the form: one sentence per topic, our facts, words from a list
          -> llm/client.py              the model writes sentences with empty places
          -> llm/structured_output.py   the form is checked again
          -> llm/grounding.py           the values are filled in, and each is read again from its record
          -> llm/tracing.py             the call is recorded, whatever came of it

A text that is not grounded
    It is returned with grounded = False, so it can be counted and studied. The caller decides what to do with it, and
    must not show it as checked.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from llm.client import LlmAnswer, LlmBadAnswer, LlmClient, LlmError, LlmUnavailable
from llm.facts import FactSheet
from llm.grounding import GroundingReport, Piece, ReadStored, check_grounding, fill_sentences
from llm.settings import LlmSettings
from llm.structured_output import AnswerNotInForm, answer_schema, parse_sentences
from llm.tracing import CallRecord, Tracer

__all__ = ["GroundedText", "Prompt", "messages_for", "write_grounded"]


@dataclass(frozen=True)
class Prompt:
    """
    The instruction the model gets before the facts.

    Fields:
        name: What it is for, for example analyst_copilot.
        version: Raised by one with every change of the text, so an explanation says which instruction it came from.
        text: The instruction. Never put a text from the database into it.
        examples: Pairs of a question and its good answer, shown to the model as if it had answered them before.
    """

    name: str
    version: int
    text: str
    examples: tuple[tuple[str, str], ...] = ()

    @property
    def sha256(self) -> str:
        """The fingerprint of everything in it. It shows a change even when somebody forgot to raise the version."""
        parts = [self.text, *(part for example in self.examples for part in example)]
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class GroundedText:
    """
    One explanation with its checks.

    Fields:
        sentences: The text in pieces; a piece with a fact_name is a stored value.
        report: The result of the check of every value.
        answer: What the model call cost.
        prompt: The prompt that was used.
        call_id: Finds the call in the traces.
    """

    sentences: tuple[tuple[Piece, ...], ...]
    report: GroundingReport
    answer: LlmAnswer
    prompt: Prompt
    call_id: str

    @property
    def text(self) -> str:
        """The whole explanation as plain text."""
        return " ".join("".join(piece.text for piece in sentence) for sentence in self.sentences)


def messages_for(prompt: Prompt, sheet: FactSheet) -> tuple[dict[str, str], ...]:
    """What the model is sent for one sheet: the instruction, the examples, and the facts of this case."""
    messages = [{"role": "system", "content": prompt.text}]
    for question, answer in prompt.examples:
        messages += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    return (*messages, {"role": "user", "content": sheet.describe_for_model()})


async def write_grounded(
    client: LlmClient,
    settings: LlmSettings,
    prompt: Prompt,
    sheet: FactSheet,
    read_stored: ReadStored,
    *,
    subject: str,
    tracer: Tracer | None = None,
) -> GroundedText:
    """
    Writes one explanation.

    Inputs:
        client, settings: The LLM server and its limits.
        prompt: The instruction.
        sheet: The facts the text may use.
        read_stored: Reads a value again from where it is stored (see check_grounding).
        subject: What the text is about, for the trace only.
        tracer: Where the call is recorded. None records nothing.

    Returns the text with its checks; look at report.grounded before showing it.
    Raises LlmUnavailable or LlmBadAnswer when there is no text, and whatever read_stored raises when the stored
    records cannot be read. Every call that reached the point of an outcome is recorded.
    """
    messages = messages_for(prompt, sheet)
    record = CallRecord(
        call_id=str(uuid.uuid4()),
        subject=subject,
        prompt_name=prompt.name,
        prompt_version=prompt.version,
        prompt_sha256=prompt.sha256,
        messages=messages,
        started_at=datetime.now(timezone.utc),
        outcome="unavailable",
    )
    try:
        answer = await client.ask(messages, answer_schema(sheet))
        record = replace(
            record, model=answer.model, prompt_tokens=answer.prompt_tokens, answer_tokens=answer.answer_tokens,
            seconds=answer.seconds,
        )
        try:
            written = parse_sentences(answer.content, sheet)
        except AnswerNotInForm as error:
            raise LlmBadAnswer(str(error)) from error
    except LlmError as error:
        outcome = "unavailable" if isinstance(error, LlmUnavailable) else "bad_answer"
        if tracer is not None:
            tracer.record(replace(record, outcome=outcome, problem=str(error)))
        raise

    sentences = fill_sentences(written, sheet)
    report = await check_grounding(sentences, sheet, read_stored)
    if tracer is not None:
        outcome = "grounded" if report.grounded else "not_grounded"
        # Only names of facts and words of the model go into the record, never a hidden value.
        unverified = [claim.fact_name for claim in report.claims if not claim.verified]
        problem = None if report.grounded else (
            f"unverified: {unverified}, invented: {list(report.invented)}, missing: {list(report.missing)}"
        )
        tracer.record(replace(record, outcome=outcome, problem=problem, sentences=written))
    return GroundedText(sentences, report, answer, prompt, record.call_id)
