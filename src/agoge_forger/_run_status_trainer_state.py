"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_trainer_state`."""

import sys

from .checkpoints import _run_status_trainer_state as _implementation

sys.modules[__name__] = _implementation
