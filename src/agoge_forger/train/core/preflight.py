import os
import shutil
from typing import TypedDict

import torch

from ...config import ExperimentConfig
from ...logging import logger
from .filesystem import directory_size_bytes, disk_usage_path

BYTES_PER_GB = 1024**3


class DiskPathUsage(TypedDict):
    path: str
    exists: bool
    size_gb: float


class DiskPressureReport(TypedDict):
    output_dir: str
    free_gb: float
    warning_threshold_gb: float
    checkpoint_buffer_gb: float
    paths: list[DiskPathUsage]


def check_cuda_available(required=True):
    if not torch.cuda.is_available():
        if required:
            raise RuntimeError("CUDA is required but not available.")
        else:
            logger.warning("CUDA is not available.")
            return False
    return True


def get_gpu_report():
    if not torch.cuda.is_available():
        return {}

    # Field names stay *_vram_gb for manifest compatibility; values are binary GiB
    # (1024**3), matching disk preflight — not decimal SI GB (/1e9).
    report = {
        "device_name": torch.cuda.get_device_name(0),
        "compute_capability": torch.cuda.get_device_capability(0),
        "total_vram_gb": torch.cuda.get_device_properties(0).total_memory / BYTES_PER_GB,
        "allocated_vram_gb": torch.cuda.memory_allocated(0) / BYTES_PER_GB,
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }
    return report


def estimate_training_risk(config, gpu_report):
    if not gpu_report:
        return

    vram = gpu_report.get("total_vram_gb", 0)

    if vram <= 16.5:
        if not config.quantization.load_in_4bit:
            logger.warning(
                "RISK: Training on <= 16GB VRAM without load_in_4bit is highly likely to OOM."
            )

        if config.training.batch_size > 1:
            logger.warning(
                "RISK: Batch size > 1 on 16GB VRAM may cause OOM. Consider gradient_accumulation_steps instead."
            )

        if config.training.max_seq_length > 2048:
            logger.warning("RISK: max_seq_length > 2048 on 16GB VRAM may cause OOM.")


def _disk_path_usage(path: str) -> DiskPathUsage:
    exists = os.path.exists(path)
    size_gb = directory_size_bytes(path) / BYTES_PER_GB if exists else 0.0
    return {"path": path, "exists": exists, "size_gb": size_gb}


def collect_disk_pressure_report(
    config: ExperimentConfig, monitored_paths: list[str] | None = None
) -> DiskPressureReport:
    """Report disk usage; override ``monitored_paths`` to replace the HF cache/run output defaults."""
    output_root = os.path.abspath(config.output_dir)
    run_output = os.path.join(output_root, config.run_name)
    if monitored_paths is None:
        monitored_paths = [
            os.path.expanduser("~/.cache/huggingface"),
            run_output,
        ]
    disk = shutil.disk_usage(disk_usage_path(output_root))
    return {
        "output_dir": output_root,
        "free_gb": disk.free / BYTES_PER_GB,
        "warning_threshold_gb": config.runtime.disk_free_warning_gb,
        "checkpoint_buffer_gb": config.runtime.checkpoint_disk_buffer_gb,
        "paths": [_disk_path_usage(path) for path in monitored_paths],
    }


def warn_on_disk_pressure(
    config: ExperimentConfig, monitored_paths: list[str] | None = None
) -> DiskPressureReport:
    report = collect_disk_pressure_report(config, monitored_paths=monitored_paths)
    free_gb = report["free_gb"]

    for entry in report["paths"]:
        if entry["exists"]:
            logger.info(f"Disk preflight: {entry['path']} currently uses {entry['size_gb']:.2f} GB")
        else:
            logger.info(f"Disk preflight: {entry['path']} does not exist yet")

    if free_gb < report["warning_threshold_gb"]:
        logger.warning(
            f"Disk preflight: only {free_gb:.2f} GB free under {report['output_dir']}; "
            f"configured warning threshold is {report['warning_threshold_gb']:.2f} GB."
        )

    if free_gb < report["checkpoint_buffer_gb"]:
        logger.warning(
            f"Disk preflight: free space {free_gb:.2f} GB is below the checkpoint buffer "
            f"of {report['checkpoint_buffer_gb']:.2f} GB. Checkpoint saves may fail."
        )

    return report
