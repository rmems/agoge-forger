"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_validation`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    PathLike = legacy.PathLike
    adapter_config_usable = legacy.adapter_config_usable
    adapter_optimizer_shapes = legacy.adapter_optimizer_shapes
    adapter_weight_shapes = legacy.adapter_weight_shapes
    adapter_weights_usable = legacy.adapter_weights_usable
    is_merged_model_dir = legacy.is_merged_model_dir

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_validation")
