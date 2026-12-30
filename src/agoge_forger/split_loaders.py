"""Compatibility alias for :mod:`agoge_forger.data.split_loaders`."""

import sys

from .data import split_loaders as _implementation
from .data.split_loaders import (
    FrozenSplitBinding,
    bind_frozen_split,
    iter_frozen_records,
    iter_materialized_records,
    load_frozen_dataset,
)

__all__ = [
    "FrozenSplitBinding",
    "bind_frozen_split",
    "iter_frozen_records",
    "iter_materialized_records",
    "load_frozen_dataset",
]

sys.modules[__name__] = _implementation
