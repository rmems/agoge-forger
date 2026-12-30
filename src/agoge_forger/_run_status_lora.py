"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_lora`."""

import sys
from importlib import import_module

from .checkpoints._run_status_lora import (
    BaseModuleDimensions,
    Shape,
    TargetSpec,
    lora_config_usable,
    lora_shapes_usable,
)

__all__ = [
    "BaseModuleDimensions",
    "Shape",
    "TargetSpec",
    "lora_config_usable",
    "lora_shapes_usable",
]

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_lora")
