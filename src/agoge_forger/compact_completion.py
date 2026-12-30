"""Compatibility alias for :mod:`agoge_forger.data.compact_completion`."""

import sys

from .data import compact_completion as _implementation
from .data.compact_completion import (
    CompletionFormat,
    apply_search_replace,
    render_compact_row,
    search_replace_completion,
)

__all__ = [
    "CompletionFormat",
    "apply_search_replace",
    "render_compact_row",
    "search_replace_completion",
]

sys.modules[__name__] = _implementation
