"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_base_model`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    causal_lm_shapes = legacy.causal_lm_shapes
    local_base_weights_usable = legacy.local_base_weights_usable

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_base_model")
