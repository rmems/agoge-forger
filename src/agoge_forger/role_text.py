"""Compatibility alias for :mod:`agoge_forger.data.role_text`."""

import sys

from .data import role_text as _implementation
from .data.role_text import (
    last_assistant_completion_start_char,
)

__all__ = ["last_assistant_completion_start_char"]

sys.modules[__name__] = _implementation
