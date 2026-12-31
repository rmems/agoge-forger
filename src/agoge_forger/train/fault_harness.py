"""Compatibility alias for :mod:`agoge_forger.checkpoints.fault_harness`."""

import sys

from ..checkpoints import fault_harness as _implementation
from ..checkpoints.fault_harness import (
    CheckpointSnapshot,
    FaultKind,
    FaultPoint,
    FaultSpec,
    HarnessConfig,
    HarnessResult,
    InjectedExportError,
    InjectedInterrupt,
    InjectedOOMError,
    InjectedTermination,
    last_failure_evidence,
    run_fault_harness,
)

__all__ = [
    "CheckpointSnapshot",
    "FaultKind",
    "FaultPoint",
    "FaultSpec",
    "HarnessConfig",
    "HarnessResult",
    "InjectedExportError",
    "InjectedInterrupt",
    "InjectedOOMError",
    "InjectedTermination",
    "last_failure_evidence",
    "run_fault_harness",
]

sys.modules[__name__] = _implementation
