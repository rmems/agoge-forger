"""Compatibility alias for :mod:`agoge_forger.data._mixture_report`."""

import sys

from .data import _mixture_report as _implementation
from .data._mixture_report import (
    manifest_bytes,
    render_report,
)

__all__ = ["manifest_bytes", "render_report"]

sys.modules[__name__] = _implementation
