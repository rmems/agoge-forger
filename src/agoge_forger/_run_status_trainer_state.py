"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_trainer_state`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    trainer_state_usable = legacy.trainer_state_usable

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_trainer_state")
