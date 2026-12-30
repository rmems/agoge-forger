"""Compatibility alias for :mod:`agoge_forger.data.mixture_ledger_schema`."""

import sys

from .data import mixture_ledger_schema as _implementation
from .data.mixture_ledger_schema import (
    TokenLedger,
    TokenLedgerRecord,
)

__all__ = ["TokenLedger", "TokenLedgerRecord"]

sys.modules[__name__] = _implementation
