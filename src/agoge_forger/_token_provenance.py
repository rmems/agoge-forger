"""Compatibility alias for :mod:`agoge_forger.data._token_provenance`."""

import sys
from typing import TYPE_CHECKING

from .data import _token_provenance

if TYPE_CHECKING:
    from .data._token_provenance import *

sys.modules[__name__] = _token_provenance
