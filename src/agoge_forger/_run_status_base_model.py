"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_base_model`."""

import sys
from importlib import import_module

from .checkpoints._run_status_base_model import (
    causal_lm_shapes,
    local_base_weights_usable,
)

__all__ = [
    "causal_lm_shapes",
    "local_base_weights_usable",
]

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_base_model")
