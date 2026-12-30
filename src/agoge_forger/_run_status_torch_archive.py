"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_torch_archive`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    torch_mapping = legacy.torch_mapping

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_torch_archive")
