"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_safetensors`."""

import sys

from .checkpoints import _run_status_safetensors as _implementation

sys.modules[__name__] = _implementation
