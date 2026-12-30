"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_zip_directory`."""

import sys
from importlib import import_module

from .checkpoints._run_status_zip_directory import (
    declared_directory_usable,
)

__all__ = [
    "declared_directory_usable",
]

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_zip_directory")
