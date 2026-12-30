"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_architecture`."""

import sys
from importlib import import_module

from .checkpoints._run_status_architecture import (
    architecture_resources_bounded,
)

__all__ = [
    "architecture_resources_bounded",
]

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_architecture")
