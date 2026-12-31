"""Compatibility alias for :mod:`agoge_forger.checkpoints.fault_harness_faults`."""

import sys

from ..checkpoints import fault_harness_faults as _implementation
from ..checkpoints.fault_harness_faults import (
    FaultKind,
    FaultPoint,
    FaultSpec,
    InjectedExportError,
    InjectedInterrupt,
    InjectedOOMError,
    InjectedTermination,
    is_fault,
    raise_if_fault,
    rename_for_fault,
    validate_fault_schedule,
)

__all__ = [
    "FaultKind",
    "FaultPoint",
    "FaultSpec",
    "InjectedExportError",
    "InjectedInterrupt",
    "InjectedOOMError",
    "InjectedTermination",
    "is_fault",
    "raise_if_fault",
    "rename_for_fault",
    "validate_fault_schedule",
]

sys.modules[__name__] = _implementation
