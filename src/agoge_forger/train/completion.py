"""Compatibility imports for the original completion encoding module."""

from .sft.completion import (
    completion_boundary,
    completion_token_length,
    completion_tokens,
    prepare_completion_dataset,
    require_text_only_completion,
)

__all__ = [
    "completion_boundary",
    "completion_token_length",
    "completion_tokens",
    "prepare_completion_dataset",
    "require_text_only_completion",
]
