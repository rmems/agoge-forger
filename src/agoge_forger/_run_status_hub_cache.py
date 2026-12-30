"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_hub_cache`."""

import sys
from importlib import import_module

from .checkpoints._run_status_hub_cache import (
    cached_snapshot,
    cached_weights_usable,
    immutable_hub_revision,
)

__all__ = [
    "cached_snapshot",
    "cached_weights_usable",
    "immutable_hub_revision",
]

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_hub_cache")
