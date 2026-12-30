"""Compatibility alias for :mod:`agoge_forger.data.mixture_ledger`."""

import sys

from .data import mixture_ledger as _implementation
from .data.mixture_ledger import (
    ledger_bytes,
    load_token_ledger,
    load_token_statistics,
    require_ledger_matches_statistics,
    write_token_ledger,
)

__all__ = [
    "ledger_bytes",
    "load_token_ledger",
    "load_token_statistics",
    "require_ledger_matches_statistics",
    "write_token_ledger",
]

sys.modules[__name__] = _implementation
