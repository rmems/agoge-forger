"""Compatibility alias for :mod:`agoge_forger.data.mixture_schema`."""

import sys

from .data import mixture_schema as _implementation
from .data.mixture_schema import (
    MIXTURE_ALGORITHM_VERSION,
    MIXTURE_MANIFEST_VERSION,
    TOKEN_LEDGER_VERSION,
    ExclusionReason,
    MixtureCompositionSpec,
    MixturePolicy,
    MixtureSourceSpec,
    MixtureTokenizerPin,
    ProvenanceClass,
    tokenizer_pin_from_statistics,
)

__all__ = [
    "MIXTURE_ALGORITHM_VERSION",
    "MIXTURE_MANIFEST_VERSION",
    "TOKEN_LEDGER_VERSION",
    "ExclusionReason",
    "MixtureCompositionSpec",
    "MixturePolicy",
    "MixtureSourceSpec",
    "MixtureTokenizerPin",
    "ProvenanceClass",
    "tokenizer_pin_from_statistics",
]

sys.modules[__name__] = _implementation
