"""Static exports for the original run-status import paths.

The compatibility modules use this interface only during type checking.
At runtime each alias loads just its own implementation.
"""

from ._run_status_architecture import architecture_resources_bounded
from ._run_status_artifact_index import artifact_index_usable
from ._run_status_base_model import causal_lm_shapes, local_base_weights_usable
from ._run_status_hub_cache import cached_snapshot, cached_weights_usable, immutable_hub_revision
from ._run_status_lora import (
    BaseModuleDimensions,
    Shape,
    TargetSpec,
    lora_config_usable,
    lora_shapes_usable,
)
from ._run_status_lora_config import load_lora_config
from ._run_status_optimizer_order import optimizer_shapes_match, ordered_trainable_shapes
from ._run_status_pretrained import offline_pretrained, tokenizer_usable
from ._run_status_safetensors import (
    has_complete_merged_weights,
    merged_safetensors_shapes,
    safetensors_keys,
    safetensors_shapes,
    safetensors_usable,
)
from ._run_status_target_pattern import SafeTargetPattern, parse_safe_target_pattern
from ._run_status_torch_archive import torch_mapping
from ._run_status_trainer_state import trainer_state_usable
from ._run_status_validation import (
    PathLike,
    adapter_config_usable,
    adapter_optimizer_shapes,
    adapter_weight_shapes,
    adapter_weights_usable,
    is_merged_model_dir,
)
from ._run_status_zip_directory import declared_directory_usable

__all__ = [
    "BaseModuleDimensions",
    "PathLike",
    "SafeTargetPattern",
    "Shape",
    "TargetSpec",
    "adapter_config_usable",
    "adapter_optimizer_shapes",
    "adapter_weight_shapes",
    "adapter_weights_usable",
    "architecture_resources_bounded",
    "artifact_index_usable",
    "cached_snapshot",
    "cached_weights_usable",
    "causal_lm_shapes",
    "declared_directory_usable",
    "has_complete_merged_weights",
    "immutable_hub_revision",
    "is_merged_model_dir",
    "load_lora_config",
    "local_base_weights_usable",
    "lora_config_usable",
    "lora_shapes_usable",
    "merged_safetensors_shapes",
    "offline_pretrained",
    "optimizer_shapes_match",
    "ordered_trainable_shapes",
    "parse_safe_target_pattern",
    "safetensors_keys",
    "safetensors_shapes",
    "safetensors_usable",
    "tokenizer_usable",
    "torch_mapping",
    "trainer_state_usable",
]
