"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_zip_directory`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    declared_directory_usable = legacy.declared_directory_usable

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_zip_directory")
