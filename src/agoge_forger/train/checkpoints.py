"""Compatibility alias for :mod:`agoge_forger.checkpoints.recovery`."""

import sys

from ..checkpoints import recovery as _implementation
from ..checkpoints.recovery import (
    infer_base_model_from_adapter,
    is_adapter_artifact,
    resolve_export_source,
    resolve_resume_checkpoint,
)

__all__ = [
    "infer_base_model_from_adapter",
    "is_adapter_artifact",
    "resolve_export_source",
    "resolve_resume_checkpoint",
]

sys.modules[__name__] = _implementation
