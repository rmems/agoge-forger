"""Compatibility alias for :mod:`agoge_forger.data.mixture_identity`."""

import sys

from .data import mixture_identity as _implementation
from .data.mixture_identity import (
    reject_reserved_identities,
    reject_reserved_record,
    require_lineage_isolation,
)

__all__ = ["reject_reserved_identities", "reject_reserved_record", "require_lineage_isolation"]

sys.modules[__name__] = _implementation
