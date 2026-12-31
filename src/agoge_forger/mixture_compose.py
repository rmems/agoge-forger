"""Compatibility alias for :mod:`agoge_forger.data.mixture_compose`."""

import sys

from .data import mixture_compose as _implementation
from .data.mixture_compose import (
    compose_mixture,
)

__all__ = ["compose_mixture"]

sys.modules[__name__] = _implementation
