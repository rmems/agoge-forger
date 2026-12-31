"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_safetensors`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    has_complete_merged_weights = legacy.has_complete_merged_weights
    merged_safetensors_shapes = legacy.merged_safetensors_shapes
    safetensors_keys = legacy.safetensors_keys
    safetensors_shapes = legacy.safetensors_shapes
    safetensors_usable = legacy.safetensors_usable

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_safetensors")
