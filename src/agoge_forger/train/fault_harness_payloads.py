"""Compatibility alias for :mod:`agoge_forger.checkpoints.fault_harness_payloads`."""

import sys

from ..checkpoints import fault_harness_payloads as _implementation

sys.modules[__name__] = _implementation
