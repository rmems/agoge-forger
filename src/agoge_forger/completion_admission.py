"""Compatibility alias for :mod:`agoge_forger.data.completion_admission`."""

import sys

from .data import completion_admission as _implementation
from .data.completion_admission import (
    CompletionAdmissionPolicy,
    admit_completions,
)

__all__ = ["CompletionAdmissionPolicy", "admit_completions"]

sys.modules[__name__] = _implementation
