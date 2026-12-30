"""Compatibility alias for :mod:`agoge_forger.data.mixture_allocate`."""

import sys

from .data import mixture_allocate as _implementation
from .data.mixture_allocate import (
    MixtureGroup,
    SelectableRecord,
    SourceSelection,
    allocate_token_quotas,
    select_groups_for_quota,
)

__all__ = [
    "MixtureGroup",
    "SelectableRecord",
    "SourceSelection",
    "allocate_token_quotas",
    "select_groups_for_quota",
]

sys.modules[__name__] = _implementation
