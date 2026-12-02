# File: api/schemas/transactions.py
# Purpose: The transaction request model the outbox writer accepts. It holds the five frozen API-boundary payment
#          fields plus the optional idempotency key, and depends only on pydantic so any part of the API can import it.
from pydantic import BaseModel

# These five request fields are frozen API-boundary fields. Their names and
# types must not be changed without updating all downstream consumers.
# idempotency_key is an OPTIONAL extra (Level 7): callers that retry a request send the same key, and the service
# then treats the retry as the same event instead of storing a second transaction.


class TransactionRequest(BaseModel):
    """Incoming transaction to be scored for fraud risk."""

    amount: float
    account_id: str
    merchant_id: str
    device_fingerprint: str
    geo_coordinates: str
    idempotency_key: str | None = None
