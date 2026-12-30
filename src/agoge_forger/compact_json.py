"""Compatibility alias for :mod:`agoge_forger.data.compact_json`."""

import sys

from .data import compact_json as _implementation
from .data.compact_json import (
    compact_json_line,
    encode_edit,
)

__all__ = ["compact_json_line", "encode_edit"]

sys.modules[__name__] = _implementation
