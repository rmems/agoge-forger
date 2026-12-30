"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_base_model`."""

import sys

from .checkpoints import _run_status_base_model as _implementation

sys.modules[__name__] = _implementation
