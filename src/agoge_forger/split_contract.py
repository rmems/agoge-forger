"""Compatibility alias for :mod:`agoge_forger.data.split_contract`."""

import sys
from typing import TYPE_CHECKING

from .data import split_contract

if TYPE_CHECKING:
    from .data.split_contract import *

sys.modules[__name__] = split_contract
