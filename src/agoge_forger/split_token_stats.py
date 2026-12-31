"""Compatibility alias for :mod:`agoge_forger.data.split_token_stats`."""

import sys

from .data import split_token_stats as _implementation
from .data.split_token_stats import (
    TokenStatisticsDerivation,
    measure_rendered_tokens,
    write_token_statistics,
)

__all__ = ["TokenStatisticsDerivation", "measure_rendered_tokens", "write_token_statistics"]

sys.modules[__name__] = _implementation
