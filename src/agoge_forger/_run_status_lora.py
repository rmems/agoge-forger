"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_lora`."""

import sys

from .checkpoints import _run_status_lora as _implementation

sys.modules[__name__] = _implementation
