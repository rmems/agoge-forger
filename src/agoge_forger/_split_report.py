"""Compatibility alias for :mod:`agoge_forger.data._split_report`."""

import sys
from typing import TYPE_CHECKING

from .data import _split_report

if TYPE_CHECKING:
    from .data._split_report import *

sys.modules[__name__] = _split_report
