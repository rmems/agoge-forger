"""Compatibility alias for :mod:`agoge_forger.data.mixture_contract`."""

import sys

from .data import mixture_contract as _implementation
from .data.mixture_contract import (
    MIXTURE_ALGORITHM_VERSION,
    MIXTURE_MANIFEST_VERSION,
    TOKEN_LEDGER_VERSION,
    MixtureCompositionSpec,
    MixtureManifest,
    MixturePolicy,
    MixtureSourceSpec,
    TokenLedger,
    allocate_token_quotas,
    compose_mixture,
    load_mixture_spec,
    load_token_ledger,
    write_token_ledger,
)

__all__ = [
    "MIXTURE_ALGORITHM_VERSION",
    "MIXTURE_MANIFEST_VERSION",
    "TOKEN_LEDGER_VERSION",
    "MixtureCompositionSpec",
    "MixtureManifest",
    "MixturePolicy",
    "MixtureSourceSpec",
    "TokenLedger",
    "allocate_token_quotas",
    "compose_mixture",
    "load_mixture_spec",
    "load_token_ledger",
    "write_token_ledger",
]

sys.modules[__name__] = _implementation
