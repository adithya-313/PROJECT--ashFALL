# File: api/v1/console_copilot_router.py
# Purpose: The console route of the copilot panel. It only reads; the language model is never called from here.

import asyncpg
from fastapi import APIRouter, Request

from api.v1.bank_scope import bank_scoped_transaction
from api.v1.console_copilot import CaseExplanation, get_case_explanation
from api.v1.console_service import require_known_bank

router = APIRouter(prefix="/v1/console", tags=["console"])


@router.get("/{bank_id}/cases/{case_id}/explanation", response_model=CaseExplanation)
async def read_case_explanation(bank_id: str, case_id: int, request: Request) -> CaseExplanation:
    """
    Returns the stored explanation of one case with the check of every value, the score the decision used, and apart
    from it the scores the account got since then.

    `state` is "waiting" when nothing has been written yet and "refused" when a text did not pass its check. Unknown
    bank or case -> 404.
    """
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await get_case_explanation(request, scoped, bank_id, case_id)
