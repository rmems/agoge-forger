"""Compatibility alias for :mod:`agoge_forger.data.mixture_contract`."""

import sys
from typing import TYPE_CHECKING

from .data import mixture_contract

if TYPE_CHECKING:
    from .data.mixture_contract import *

sys.modules[__name__] = mixture_contract
