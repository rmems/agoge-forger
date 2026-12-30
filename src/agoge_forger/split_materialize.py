"""Compatibility alias for :mod:`agoge_forger.data.split_materialize`."""

import sys
from typing import TYPE_CHECKING

from .data import split_materialize

if TYPE_CHECKING:
    from .data.split_materialize import *

sys.modules[__name__] = split_materialize
