"""
WHAT:
    Canonical visibility boundary reasons for payee account inspection.
    Defines reason codes when a payment receiver's account-day features cannot be evaluated.

WHY:
    Operational decision policies and offline risk evaluation both require identical,
    standardized reason strings when a payee is not visible (unknown bank, interbank payment,
    or lack of prior account history), preventing discrepancies across serving and evaluation.
"""

from __future__ import annotations

__all__ = [
    "REASON_BANK_UNKNOWN",
    "REASON_NO_PRIOR_DAY",
    "REASON_OTHER_BANK",
]

#: Payee bank cannot be identified or payee account is absent from records.
REASON_BANK_UNKNOWN = "receiver_bank_unknown"

#: Payee belongs to another banking institution (interbank payment not visible to sending bank).
REASON_OTHER_BANK = "receiver_at_other_bank"

#: No account-day snapshot exists strictly prior to the payment decision time.
REASON_NO_PRIOR_DAY = "no_prior_account_day"
