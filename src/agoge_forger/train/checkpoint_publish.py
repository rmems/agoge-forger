"""Compatibility alias for :mod:`agoge_forger.checkpoints.checkpoint_publish`."""

import sys

from ..checkpoints import checkpoint_publish as _implementation
from ..checkpoints.checkpoint_publish import (
    CheckpointWriter,
    IncompleteCheckpointError,
    PublishOptions,
    Rename,
    publish_checkpoint_tree,
    publish_directory_noreplace,
    rollback_run_dir,
)

__all__ = [
    "CheckpointWriter",
    "IncompleteCheckpointError",
    "PublishOptions",
    "Rename",
    "publish_checkpoint_tree",
    "publish_directory_noreplace",
    "rollback_run_dir",
]

sys.modules[__name__] = _implementation
