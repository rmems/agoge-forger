"""Compatibility alias for :mod:`agoge_forger.checkpoints.fault_harness_export`."""

import sys

from ..checkpoints import fault_harness_export as _implementation
from ..checkpoints.fault_harness_export import (
    export_final_adapter,
)

__all__ = [
    "export_final_adapter",
]

sys.modules[__name__] = _implementation
