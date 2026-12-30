"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_validation`."""

import sys
from importlib import import_module

from .checkpoints._run_status_validation import (
    PathLike,
    adapter_config_usable,
    adapter_optimizer_shapes,
    adapter_weight_shapes,
    adapter_weights_usable,
    is_merged_model_dir,
)

__all__ = [
    "PathLike",
    "adapter_config_usable",
    "adapter_optimizer_shapes",
    "adapter_weight_shapes",
    "adapter_weights_usable",
    "is_merged_model_dir",
]

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_validation")
