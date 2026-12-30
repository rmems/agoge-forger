"""Compatibility alias for :mod:`agoge_forger.data.compact_completion`."""

import sys
from typing import TYPE_CHECKING

from .data import compact_completion

if TYPE_CHECKING:
    from .data.compact_completion import *

sys.modules[__name__] = compact_completion
