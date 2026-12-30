"""Compatibility alias for :mod:`agoge_forger.data.role_text`."""

import sys
from typing import TYPE_CHECKING

from .data import role_text

if TYPE_CHECKING:
    from .data.role_text import *

sys.modules[__name__] = role_text
