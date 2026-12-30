"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_torch_archive`."""

import sys
from importlib import import_module

from .checkpoints._run_status_torch_archive import (
    torch_mapping,
)

__all__ = [
    "torch_mapping",
]

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_torch_archive")
