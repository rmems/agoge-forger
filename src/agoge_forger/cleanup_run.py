"""Compatibility alias for :mod:`agoge_forger.checkpoints.cleanup_run`."""

import sys

from .checkpoints import cleanup_run as _implementation
from .checkpoints.cleanup_run import (
    CleanupFormat,
    CleanupOptions,
    execute_cleanup,
    format_cleanup_table,
    log_cleanup,
    plan_cleanup,
)

__all__ = [
    "CleanupFormat",
    "CleanupOptions",
    "execute_cleanup",
    "format_cleanup_table",
    "log_cleanup",
    "plan_cleanup",
]

sys.modules[__name__] = _implementation
