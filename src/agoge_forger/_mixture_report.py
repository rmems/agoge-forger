"""Compatibility alias for :mod:`agoge_forger.data._mixture_report`."""

import sys
from importlib import import_module

from .data._mixture_report import (
    manifest_bytes,
    render_report,
)

__all__ = ["manifest_bytes", "render_report"]

sys.modules[__name__] = import_module("agoge_forger.data._mixture_report")
