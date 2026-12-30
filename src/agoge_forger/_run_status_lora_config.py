"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_lora_config`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    load_lora_config = legacy.load_lora_config

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_lora_config")
