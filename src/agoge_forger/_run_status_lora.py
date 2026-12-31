"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_lora`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    BaseModuleDimensions = legacy.BaseModuleDimensions
    Shape = legacy.Shape
    TargetSpec = legacy.TargetSpec
    load_lora_config = legacy.load_lora_config
    lora_config_usable = legacy.lora_config_usable
    lora_shapes_usable = legacy.lora_shapes_usable

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_lora")
