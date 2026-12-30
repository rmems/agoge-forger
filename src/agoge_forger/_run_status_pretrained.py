"""Compatibility alias for :mod:`agoge_forger.checkpoints._run_status_pretrained`."""

import sys
from importlib import import_module

from .checkpoints._run_status_pretrained import (
    offline_pretrained,
    tokenizer_usable,
)

__all__ = [
    "offline_pretrained",
    "tokenizer_usable",
]

sys.modules[__name__] = import_module("agoge_forger.checkpoints._run_status_pretrained")
