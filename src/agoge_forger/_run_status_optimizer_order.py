"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_optimizer_order`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    optimizer_shapes_match = legacy.optimizer_shapes_match
    ordered_trainable_shapes = legacy.ordered_trainable_shapes

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_optimizer_order")
