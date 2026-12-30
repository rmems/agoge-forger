"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_artifact_index`."""

import sys

from .checkpoints import _run_status_artifact_index as _implementation

sys.modules[__name__] = _implementation
