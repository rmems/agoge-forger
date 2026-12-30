"""Compatibility alias for :mod:`agoge_forger.checkpoints.fault_harness_export`."""

import sys

from ..checkpoints import fault_harness_export as _implementation

sys.modules[__name__] = _implementation
