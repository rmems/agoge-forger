"""Compatibility alias for :mod:`agoge_forger.checkpoints.resume_state`."""

import sys

from ..checkpoints import resume_state as _implementation

sys.modules[__name__] = _implementation
