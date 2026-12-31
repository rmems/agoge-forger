"""Compatibility alias for :mod:`agoge_forger.checkpoints.run_status`."""

import sys
from typing import TYPE_CHECKING

from .checkpoints import run_status as _implementation
from .checkpoints.run_status import (
    SCHEMA_VERSION,
    PathLike,
    RunStatusFormat,
    build_run_status,
    find_merged_model_dir,
    format_run_status_table,
)

if TYPE_CHECKING:
    from .checkpoints import legacy

    is_merged_model_dir = legacy.is_merged_model_dir

__all__ = [
    "SCHEMA_VERSION",
    "PathLike",
    "RunStatusFormat",
    "build_run_status",
    "find_merged_model_dir",
    "format_run_status_table",
    "is_merged_model_dir",
]

sys.modules[__name__] = _implementation
