"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_validation`."""

import sys

from .checkpoints import _run_status_validation as _implementation

sys.modules[__name__] = _implementation
