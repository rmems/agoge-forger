"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_target_pattern`."""

import sys

from .checkpoints import _run_status_target_pattern as _implementation

sys.modules[__name__] = _implementation
