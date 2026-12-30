"""Compatibility alias for :mod:`agoge_forger.data.split_materialize`."""

import sys

from .data import split_materialize as _implementation
from .data.split_materialize import (
    LeakageAuditBuilder,
    SourceRecord,
    TrainingRepresentationTracker,
    assign_records,
    exclusive_write,
    iter_source_records,
    leakage_audit,
    materialize_split,
    read_source_records,
)

__all__ = [
    "LeakageAuditBuilder",
    "SourceRecord",
    "TrainingRepresentationTracker",
    "assign_records",
    "exclusive_write",
    "iter_source_records",
    "leakage_audit",
    "materialize_split",
    "read_source_records",
]

sys.modules[__name__] = _implementation
