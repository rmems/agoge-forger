"""Compatibility alias for :mod:`agoge_forger.data.compact_json`."""

import sys
from typing import TYPE_CHECKING

from .data import compact_json

if TYPE_CHECKING:
    from .data.compact_json import *

sys.modules[__name__] = compact_json
