"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_hub_cache`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    cached_snapshot = legacy.cached_snapshot
    cached_weights_usable = legacy.cached_weights_usable
    immutable_hub_revision = legacy.immutable_hub_revision

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_hub_cache")
