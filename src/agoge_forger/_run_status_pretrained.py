"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_pretrained`."""

import sys
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checkpoints import legacy

    offline_pretrained = legacy.offline_pretrained
    tokenizer_usable = legacy.tokenizer_usable

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_pretrained")
