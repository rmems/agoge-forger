"""Compatibility alias for :mod:`agoge_forger.data.split_validation`."""

import sys

from .data import split_validation as _implementation
from .data.split_validation import (
    load_split_manifest,
    resolve_split_path,
    validate_split_manifest,
    validate_split_manifest_snapshot,
    verified_split_snapshot,
)

__all__ = [
    "load_split_manifest",
    "resolve_split_path",
    "validate_split_manifest",
    "validate_split_manifest_snapshot",
    "verified_split_snapshot",
]

sys.modules[__name__] = _implementation
