"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_zip_directory`."""

import sys

from .checkpoints import _run_status_zip_directory as _implementation

sys.modules[__name__] = _implementation
