"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_trainer_metadata`."""

import sys

from .checkpoints import _run_status_trainer_metadata as _implementation

sys.modules[__name__] = _implementation
