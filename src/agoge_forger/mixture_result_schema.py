"""Compatibility alias for :mod:`agoge_forger.data.mixture_result_schema`."""

import sys

from .data import mixture_result_schema as _implementation
from .data.mixture_result_schema import (
    MixtureArtifact,
    MixtureExclusion,
    MixtureLineageAudit,
    MixtureManifest,
    MixtureMember,
    MixtureSourceResult,
)

__all__ = [
    "MixtureArtifact",
    "MixtureExclusion",
    "MixtureLineageAudit",
    "MixtureManifest",
    "MixtureMember",
    "MixtureSourceResult",
]

sys.modules[__name__] = _implementation
