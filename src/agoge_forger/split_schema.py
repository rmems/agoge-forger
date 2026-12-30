"""Compatibility alias for :mod:`agoge_forger.data.split_schema`."""

import sys

from .data import split_schema as _implementation
from .data.split_schema import (
    IMMUTABLE_REVISION_PATTERN,
    SPLIT_ALGORITHM_VERSION,
    SPLIT_MANIFEST_VERSION,
    SPLIT_NAMES,
    TOKEN_STATS_VERSION,
    CanonicalIdentityPolicy,
    FrozenModel,
    LeakageAudit,
    Serializer,
    SourceFile,
    SplitArtifact,
    SplitManifest,
    SplitMaterializationSpec,
    SplitMember,
    SplitName,
    SplitPolicy,
    TokenizerLike,
    TokenStatistics,
    TokenStatisticsPolicy,
    TokenStatisticsSpec,
    TokenStatSplit,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
    validate_repository_relative_path,
)

__all__ = [
    "IMMUTABLE_REVISION_PATTERN",
    "SPLIT_ALGORITHM_VERSION",
    "SPLIT_MANIFEST_VERSION",
    "SPLIT_NAMES",
    "TOKEN_STATS_VERSION",
    "CanonicalIdentityPolicy",
    "FrozenModel",
    "LeakageAudit",
    "Serializer",
    "SourceFile",
    "SplitArtifact",
    "SplitManifest",
    "SplitMaterializationSpec",
    "SplitMember",
    "SplitName",
    "SplitPolicy",
    "TokenStatSplit",
    "TokenStatistics",
    "TokenStatisticsPolicy",
    "TokenStatisticsSpec",
    "TokenizerLike",
    "canonical_json_bytes",
    "sha256_bytes",
    "sha256_file",
    "validate_repository_relative_path",
]

sys.modules[__name__] = _implementation
