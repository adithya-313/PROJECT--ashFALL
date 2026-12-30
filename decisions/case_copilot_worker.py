# File: decisions/case_copilot_worker.py
# Purpose: A process of its own that has the language model explain every new case, until it is stopped.
"""
What this file does
    Asks for every bank whether cases have reasons but no explanation yet, and has decisions/case_copilot.py write
    them. The list of open work is the database itself, so a restart simply goes on.

Why it is a process of its own
    The language model may be slow, busy or switched off. The API and the decisions never wait for it: this is the only
    process that talks to it. When this process does not run, cases just have no explanation.

Why it rests after every explanation
    The model and the decisions share one laptop. Writing without a pause made decisions slower, so rest_seconds in
    config/llm.yaml limits the pace. benchmarks/copilot_busy_decisions.py measures the decisions at that pace.

Start it with
    LLM_URL=http://localhost:8004 python -m decisions.case_copilot_worker
It needs DATABASE_URL and the address of the LLM server. Without LLM_URL it does not start: that is its switch.

Tracing
    When LANGFUSE_URL, LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set, every model call is also recorded there.
    Without LANGFUSE_URL nothing is recorded. The explanations are the same either way.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

import asyncpg
import httpx
import structlog

from api.v1.bank_scope import load_known_banks
from core.config import config
from decisions.case_copilot import Copilot, explain_new_cases
from decisions.trace_store import CONNECTION_ERRORS, bank_session
from llm.client import LlmClient, LlmUnavailable
from llm.langfuse_sink import LangfuseSink
from llm.prompts import load_prompt
from llm.settings import LlmSettings, load_llm_settings
from llm.tracing import Tracer

__all__ = ["explain_all_banks", "main"]

logger = structlog.get_logger(__name__)

#: The instruction the model gets. Raise the version together with a new file in llm/prompts/.
PROMPT_NAME, PROMPT_VERSION = "analyst_copilot", 2

#: How long to wait before looking for new cases again, and before trying a server again that did not answer.
PAUSE_SECONDS = 5.0


async def explain_all_banks(pool: asyncpg.Pool, banks: Sequence[str], copilot: Copilot) -> int:
    """
    One round over all banks. Returns how many cases got a row.

    When the model cannot be reached the round ends for every bank, because they all use the same one. Another problem
    ends it for its own bank only, and is logged with its stack.
    """
    explained = 0
    for bank_id in banks:
        try:
            counts = await explain_new_cases(bank_session(pool, bank_id), bank_id, copilot)
        except LlmUnavailable as error:
            logger.warning("copilot_model_unavailable", error=str(error))
            return explained
        except CONNECTION_ERRORS as error:
            logger.warning("copilot_connection_lost", bank_id=bank_id, error=str(error))
        except Exception:
            logger.exception("copilot_round_failed", bank_id=bank_id)
        else:
            explained += sum(counts.values())
            if counts:
                logger.info("copilot_explained", bank_id=bank_id, **counts)
    return explained


@asynccontextmanager
async def tracing(settings: LlmSettings) -> AsyncIterator[Tracer | None]:
    """
    Gives a running tracer for as long as the caller's block lasts, or None when LANGFUSE_URL is not set.

    ("asynccontextmanager" lets this be used with "async with": what stands after yield runs when the block ends.)
    Raises KeyError at the start when the address is set but a key is missing. An unreachable server is no error.
    """
    url = os.environ.get("LANGFUSE_URL")
    if not url:
        yield None
        return
    keys = os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"]
    async with httpx.AsyncClient(base_url=url) as http:
        tracer = Tracer(LangfuseSink(http, *keys), settings)
        tracer.start()
        try:
            yield tracer
        finally:
            await tracer.stop()


async def main() -> None:
    """Works until the process is stopped. Raises RuntimeError at the start when LLM_URL is not set."""
    url = os.environ.get("LLM_URL")
    if not url:
        raise RuntimeError("LLM_URL is not set, for example http://localhost:8004; the copilot stays off")
    settings = load_llm_settings()
    async with (
        asyncpg.create_pool(config.database_url, min_size=1, max_size=2) as pool,
        httpx.AsyncClient(base_url=url) as http,
        tracing(settings) as tracer,
    ):
        copilot = Copilot(
            LlmClient(http, settings), settings, load_prompt(PROMPT_NAME, PROMPT_VERSION), tracer, settings.rest_seconds
        )
        logger.info(
            "copilot_started", model=settings.model, prompt_version=PROMPT_VERSION, traced=tracer is not None
        )
        while True:
            await explain_all_banks(pool, load_known_banks(), copilot)
            await asyncio.sleep(PAUSE_SECONDS)


if __name__ == "__main__":
    asyncio.run(main())
