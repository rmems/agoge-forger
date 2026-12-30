"""Compatibility alias for :mod:`agoge_forger.checkpoints.checkpoint_publish`."""

import sys

from ..checkpoints import checkpoint_publish as _implementation

sys.modules[__name__] = _implementation
