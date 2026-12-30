"""Compatibility alias for :mod:`agoge_forger.checkpoints.fault_harness`."""

import sys

from ..checkpoints import fault_harness as _implementation

sys.modules[__name__] = _implementation
