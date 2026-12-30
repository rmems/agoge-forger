"""Compatibility alias for :mod:`agoge_forger.checkpoints.resume_state`."""

import sys

from ..checkpoints import resume_state as _implementation
from ..checkpoints.resume_state import (
    REQUIRED_RESUME_FIELDS,
    RESUME_SIDECAR_FILENAME,
    ResumeInspection,
    inspect_resume_state,
    select_resume_checkpoint,
)

__all__ = [
    "REQUIRED_RESUME_FIELDS",
    "RESUME_SIDECAR_FILENAME",
    "ResumeInspection",
    "inspect_resume_state",
    "select_resume_checkpoint",
]

sys.modules[__name__] = _implementation
