"""Compatibility alias for :mod:`agoge_forger.data.split_loaders`."""

import sys
from typing import TYPE_CHECKING

from .data import split_loaders

if TYPE_CHECKING:
    from .data.split_loaders import *

sys.modules[__name__] = split_loaders
