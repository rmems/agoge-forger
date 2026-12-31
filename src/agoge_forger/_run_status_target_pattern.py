"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_target_pattern`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    SafeTargetPattern = legacy.SafeTargetPattern
    parse_safe_target_pattern = legacy.parse_safe_target_pattern

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_target_pattern")
