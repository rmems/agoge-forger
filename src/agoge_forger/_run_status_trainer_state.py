"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_trainer_state`."""

import sys
from importlib import import_module

from .checkpoints._run_status_trainer_state import (
    trainer_state_usable,
)

__all__ = [
    "trainer_state_usable",
]

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_trainer_state")
