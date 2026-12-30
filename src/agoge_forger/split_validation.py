"""Compatibility alias for :mod:`agoge_forger.data.split_validation`."""

import sys
from typing import TYPE_CHECKING

from .data import split_validation

if TYPE_CHECKING:
    from .data.split_validation import *

sys.modules[__name__] = split_validation
