"""Compatibility alias for :mod:`agoge_forger.data.split_token_stats`."""

import sys
from typing import TYPE_CHECKING

from .data import split_token_stats

if TYPE_CHECKING:
    from .data.split_token_stats import *

sys.modules[__name__] = split_token_stats
