"""Compatibility import for the relocated module."""

import sys

from .sft import trainer

sys.modules[__name__] = trainer
