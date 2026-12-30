"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_artifact_index`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_artifact_index")
