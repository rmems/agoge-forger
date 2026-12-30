"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_optimizer_order`."""

import sys

from .checkpoints import _run_status_optimizer_order as _implementation

sys.modules[__name__] = _implementation
