"""Compatibility alias for :mod:`agoge_forger.data.mixture_load`."""

import sys

from .data import mixture_load as _implementation
from .data.mixture_load import (
    LoadedSource,
    consumed_records,
    load_source,
    require_sidecar_identity,
    require_tokenizer_agreement,
)

__all__ = [
    "LoadedSource",
    "consumed_records",
    "load_source",
    "require_sidecar_identity",
    "require_tokenizer_agreement",
]

sys.modules[__name__] = _implementation
