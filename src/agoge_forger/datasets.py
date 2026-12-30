"""Compatibility alias for :mod:`agoge_forger.data.datasets`."""

import sys

from .data import datasets as _implementation
from .data.datasets import (
    dataset_stats,
    iter_normalized_rows,
    load_jsonl_dataset,
    normalize_row,
)

__all__ = ["dataset_stats", "iter_normalized_rows", "load_jsonl_dataset", "normalize_row"]

sys.modules[__name__] = _implementation
