"""Compatibility alias for :mod:`agoge_forger.data.completion_admission`."""

import sys
from typing import TYPE_CHECKING

from .data import completion_admission

if TYPE_CHECKING:
    from .data.completion_admission import *

sys.modules[__name__] = completion_admission
