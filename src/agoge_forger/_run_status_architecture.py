"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_architecture`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    architecture_resources_bounded = legacy.architecture_resources_bounded

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_architecture")
