import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from ...artifacts.safetensors_io import assert_no_unsafe_weight_bins, write_artifact_index
from ...eval import ArtifactProducerProvenance
from ...logging import logger
from ...manifests import write_run_manifest
from .preflight import BYTES_PER_GB


@dataclass(frozen=True)
class TrainingFinalization:
    trainer: Any
    out_dir: str
    gpu_report: Mapping[str, object]
    producer_provenance: ArtifactProducerProvenance | Mapping[str, object] | None = None
    telemetry_metrics: Mapping[str, object] | None = None


def finalize_training_run(config, finalization: TrainingFinalization):
    trainer = finalization.trainer
    out_dir = finalization.out_dir
    provenance = _require_training_provenance(finalization.producer_provenance)
    logger.info(f"Saving adapter to {out_dir}")
    trainer.model.save_pretrained(out_dir, safe_serialization=config.runtime.save_safetensors)
    # `Trainer.tokenizer` was removed in Transformers 5; the tokenizer now
    # lives on `processing_class` (still exposes `save_pretrained`).
    tokenizer = trainer.processing_class
    tokenizer.save_pretrained(out_dir)

    if not config.runtime.allow_unsafe_serialization:
        assert_no_unsafe_weight_bins(out_dir)

    index_path = write_artifact_index(out_dir, producer_provenance=provenance)
    logger.info(f"Artifact index written to {index_path}")

    vram_used: float = torch.cuda.max_memory_allocated() / BYTES_PER_GB
    logger.info(f"Max VRAM used: {vram_used:.2f} GiB")

    metrics = {
        "max_vram_gb": vram_used,
        "gpu_report": finalization.gpu_report,
        "artifact_index": index_path,
    }
    if finalization.telemetry_metrics:
        metrics["telemetry"] = dict(finalization.telemetry_metrics)
    write_run_manifest(
        os.path.join("runs", config.run_name),
        config.model_dump(),
        metrics,
        trainer.model,
        tokenizer,
        trainer.train_dataset,
    )


def _require_training_provenance(producer_provenance: Any) -> ArtifactProducerProvenance:
    if producer_provenance is None:
        raise ValueError("training cannot save an adapter without ArtifactProducerProvenance")
    if isinstance(producer_provenance, ArtifactProducerProvenance):
        return producer_provenance
    return ArtifactProducerProvenance.model_validate(producer_provenance)
