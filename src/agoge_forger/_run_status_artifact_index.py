"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_artifact_index`."""

import sys
from importlib import import_module

from .checkpoints._run_status_artifact_index import (
    artifact_index_usable,
)

__all__ = [
    "artifact_index_usable",
]

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_artifact_index")
