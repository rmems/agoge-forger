from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, PrivateAttr, field_validator

from .path_safety import resolve_existing_path
from .profile_window import ProfileWindowConfig


def normalize_revision(value: object) -> str | None:
    """Coerce a YAML/config revision into ``str | None``.

    PyYAML parses unquoted numeric-looking refs (``revision: 123456``) as
    ``int``, and Pydantic 2 will not coerce that into ``str | None``. Empty
    or whitespace-only strings become ``None`` so loaders do not pass ``""``
    to ``from_pretrained``.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("revision must be a Hub commit, tag, or branch name, not a boolean")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    raise TypeError(f"revision must be a string or integer Hub ref, got {type(value).__name__}")


class TrainingConfig(BaseModel):
    completion_only_loss: bool = False
    max_seq_length: int = 2048
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    gradient_checkpointing: bool = True
    learning_rate: float = 0.0002
    num_train_epochs: int = 1
    bf16: bool = True
    seed: int = 42
    save_steps: int = 50
    save_total_limit: int | None = 2
    resume_from_latest_checkpoint: bool = False
    resume_checkpoint_path: str | None = None
    # Existing YAML may still say ``chunked_nll``. TRL 1.15 treats that name as a
    # deprecated alias of ``nll``, and ``nll`` no longer materializes [seq, vocab]
    # logits. ``_build_training_args`` sends ``nll``.
    loss_type: str = "nll"
    activation_offloading: bool = False

    # Qodana PyNestedDecorators: pydantic requires @field_validator above @classmethod.
    # noinspection PyNestedDecorators
    @field_validator("loss_type")
    @classmethod
    def _allowed_loss_type(cls, value: str) -> str:
        if value not in {"nll", "chunked_nll"}:
            raise ValueError("loss_type must be 'nll' or 'chunked_nll'")
        return value


class QuantizationConfig(BaseModel):
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True


class LoraConfigModel(BaseModel):
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = ["q_proj", "v_proj"]
    target_modules_mode: str = "auto_common"


class RuntimeConfig(BaseModel):
    save_safetensors: bool = True
    allow_unsafe_serialization: bool = False
    max_shard_size: str = Field(
        default="4GB",
        description=(
            "Legacy training config field. Training does not use it. "
            "Set agoge export-final-model --max-shard-size to control merged export shards."
        ),
    )
    disk_free_warning_gb: float = 20.0
    checkpoint_disk_buffer_gb: float = 8.0


class TelemetryConfig(BaseModel):
    run_id: str | None = None
    emit_markers: bool = True
    profile_window: ProfileWindowConfig = Field(default_factory=ProfileWindowConfig)
    _environment_resolved: bool = PrivateAttr(default=False)

    @property
    def environment_resolved(self) -> bool:
        return self._environment_resolved

    def mark_environment_resolved(self) -> None:
        self._environment_resolved = True


class ExperimentConfig(BaseModel):
    model_id: str
    revision: str | None = None
    trust_remote_code: bool = False
    dataset_path: str
    dataset_text_field: str = "text"
    output_dir: str = "adapters"
    run_name: str = "run"

    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    lora: LoraConfigModel = Field(default_factory=LoraConfigModel)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)

    # Qodana PyNestedDecorators: pydantic requires @field_validator above @classmethod.
    # noinspection PyNestedDecorators
    @field_validator("revision", mode="before")
    @classmethod
    def _normalize_revision(cls, value: object) -> str | None:
        return normalize_revision(value)


def _validate_config_mapping(data: object, yaml_path: str) -> dict[object, Any]:
    error_prefix = f"Invalid config file '{yaml_path}':"
    match data:
        case {"quantization": _}:
            raise ValueError(
                f"{error_prefix} remove the 'quantization' section and use "
                "top-level YAML keys: load_in_4bit, bnb_4bit_quant_type, bnb_4bit_compute_dtype, "
                "bnb_4bit_use_double_quant."
            )
        case dict():
            for key in ("dataset_path", "model_id"):
                if key not in data:
                    raise ValueError(f"{error_prefix} missing required key '{key}'")
            return data
        case _:
            raise ValueError(f"{error_prefix} expected a YAML mapping, got {type(data).__name__}")


def load_config(yaml_path: str) -> ExperimentConfig:
    config_path = resolve_existing_path(yaml_path, must_be_file=True)
    with config_path.open("r") as f:
        data = _validate_config_mapping(yaml.safe_load(f), yaml_path)

    # Resolve relative `dataset_path` entries against the directory of
    # the config file itself, not the current working directory, so
    # configs are portable and reproducible across environments.
    raw_dataset_path = Path(str(data["dataset_path"])).expanduser()
    if not raw_dataset_path.is_absolute():
        raw_dataset_path = (config_path.parent / raw_dataset_path).resolve()
    dataset_path = str(resolve_existing_path(str(raw_dataset_path), must_be_file=True))

    # Typed models supply defaults for keys absent from the flat YAML.
    # Explicit nulls still go through validation.
    experiment = _flat_fields(ExperimentConfig, data)
    experiment.update(
        dataset_path=dataset_path,
        quantization=QuantizationConfig.model_validate(_flat_fields(QuantizationConfig, data)),
        training=TrainingConfig.model_validate(_flat_fields(TrainingConfig, data)),
        lora=LoraConfigModel.model_validate(_flat_fields(LoraConfigModel, data)),
        runtime=RuntimeConfig.model_validate(_flat_fields(RuntimeConfig, data)),
        telemetry=_load_telemetry(data),
    )
    return ExperimentConfig.model_validate(experiment)


def _flat_fields(model: type[BaseModel], data: dict) -> dict[str, object]:
    return {name: data[name] for name in model.model_fields if name in data}


def _load_telemetry(data: dict) -> TelemetryConfig:
    raw = data.get("telemetry")
    if raw is None:
        return TelemetryConfig()
    if not isinstance(raw, dict):
        raise TypeError("telemetry must be a mapping")
    return TelemetryConfig.model_validate(raw)
