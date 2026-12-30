"""Compatibility alias for :mod:`agoge_forger.data.split_schema`."""

import sys
from typing import TYPE_CHECKING

from .data import split_schema

if TYPE_CHECKING:
    from .data.split_schema import *

sys.modules[__name__] = split_schema
