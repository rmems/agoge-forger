"""Compatibility alias for :mod:`agoge_forger.data.mixture_load`."""

import sys
from typing import TYPE_CHECKING

from .data import mixture_load

if TYPE_CHECKING:
    from .data.mixture_load import *

sys.modules[__name__] = mixture_load
