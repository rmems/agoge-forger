"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_safetensors`."""

import sys
from importlib import import_module

from .checkpoints._run_status_safetensors import (
    has_complete_merged_weights,
    merged_safetensors_shapes,
    safetensors_keys,
    safetensors_shapes,
    safetensors_usable,
)

__all__ = [
    "has_complete_merged_weights",
    "merged_safetensors_shapes",
    "safetensors_keys",
    "safetensors_shapes",
    "safetensors_usable",
]

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_safetensors")
