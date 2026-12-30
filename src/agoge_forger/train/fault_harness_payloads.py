"""Compatibility alias for :mod:`agoge_forger.checkpoints.fault_harness_payloads`."""

import sys

from ..checkpoints import fault_harness_payloads as _implementation
from ..checkpoints.fault_harness_payloads import (
    ADAPTER_FILENAMES,
    LORA_SHAPES,
    OPTIMIZER_SHAPES,
    CheckpointSnapshot,
    advance_optimizer,
    advance_rng,
    advance_scheduler,
    optimizer_state,
    safetensors_bytes,
    scheduler_state,
    seed_rng,
    write_adapter_files,
    write_checkpoint_tree,
    write_torch,
)

__all__ = [
    "ADAPTER_FILENAMES",
    "LORA_SHAPES",
    "OPTIMIZER_SHAPES",
    "CheckpointSnapshot",
    "advance_optimizer",
    "advance_rng",
    "advance_scheduler",
    "optimizer_state",
    "safetensors_bytes",
    "scheduler_state",
    "seed_rng",
    "write_adapter_files",
    "write_checkpoint_tree",
    "write_torch",
]

sys.modules[__name__] = _implementation
