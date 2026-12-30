"""Compatibility alias for :mod:`agoge_forger.data.mixture_ledger`."""

import sys
from typing import TYPE_CHECKING

from .data import mixture_ledger

if TYPE_CHECKING:
    from .data.mixture_ledger import *

sys.modules[__name__] = mixture_ledger
