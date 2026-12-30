"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_hub_cache`."""

import sys

from .checkpoints import _run_status_hub_cache as _implementation

sys.modules[__name__] = _implementation
