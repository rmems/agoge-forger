"""Compatibility alias for :mod:`agoge_forger.data._token_provenance`."""

import sys

from .data import _token_provenance as _implementation
from .data._token_provenance import (
    SerializerBinding,
    TokenizerBinding,
    attach_pinned_tokenizer_revision,
    derive_serializer_provenance,
    derive_tokenizer_provenance,
    derive_tokenizer_sha256,
)

__all__ = [
    "SerializerBinding",
    "TokenizerBinding",
    "attach_pinned_tokenizer_revision",
    "derive_serializer_provenance",
    "derive_tokenizer_provenance",
    "derive_tokenizer_sha256",
]

sys.modules[__name__] = _implementation
