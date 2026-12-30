"""Compatibility alias for :mod:`agoge_forger.data._mixture_report`."""

import sys
from typing import TYPE_CHECKING

from .data import _mixture_report

if TYPE_CHECKING:
    from .data._mixture_report import *

sys.modules[__name__] = _mixture_report
