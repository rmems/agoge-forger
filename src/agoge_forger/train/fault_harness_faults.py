"""Compatibility alias for :mod:`agoge_forger.checkpoints.fault_harness_faults`."""

import sys

from ..checkpoints import fault_harness_faults as _implementation

sys.modules[__name__] = _implementation
