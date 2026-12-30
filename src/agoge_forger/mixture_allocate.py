"""Compatibility alias for :mod:`agoge_forger.data.mixture_allocate`."""

import sys
from typing import TYPE_CHECKING

from .data import mixture_allocate

if TYPE_CHECKING:
    from .data.mixture_allocate import *

sys.modules[__name__] = mixture_allocate
