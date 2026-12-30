"""Compatibility alias for :mod:`agoge_forger.data._split_report`."""

import sys

from .data import _split_report as _implementation
from .data._split_report import (
    manifest_bytes,
    render_report,
)

__all__ = ["manifest_bytes", "render_report"]

sys.modules[__name__] = _implementation
