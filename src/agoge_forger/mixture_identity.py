"""Compatibility alias for :mod:`agoge_forger.data.mixture_identity`."""

import sys
from typing import TYPE_CHECKING

from .data import mixture_identity

if TYPE_CHECKING:
    from .data.mixture_identity import *

sys.modules[__name__] = mixture_identity
