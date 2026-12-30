"""Compatibility alias for :mod:`agoge_forger.data.datasets`."""

import sys
from typing import TYPE_CHECKING

from .data import datasets

if TYPE_CHECKING:
    from .data.datasets import *

sys.modules[__name__] = datasets
