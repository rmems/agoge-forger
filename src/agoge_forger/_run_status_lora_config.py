"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_lora_config`."""

import sys
from importlib import import_module

from .checkpoints._run_status_lora_config import (
    load_lora_config,
)

__all__ = [
    "load_lora_config",
]

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_lora_config")
