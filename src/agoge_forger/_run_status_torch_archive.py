"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_torch_archive`."""

import sys

from .checkpoints import _run_status_torch_archive as _implementation

sys.modules[__name__] = _implementation
