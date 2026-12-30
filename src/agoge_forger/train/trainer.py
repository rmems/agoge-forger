"""Compatibility import for the relocated module."""

import sys

from .sft import trainer
from .sft.trainer import run_training

__all__ = ["run_training"]

sys.modules[__name__] = trainer
