"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_artifact_index`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    artifact_index_usable = legacy.artifact_index_usable

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_artifact_index")
