"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_pretrained`."""

import sys

from .checkpoints import _run_status_pretrained as _implementation

sys.modules[__name__] = _implementation
