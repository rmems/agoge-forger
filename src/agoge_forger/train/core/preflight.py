import os
import shutil
from typing import TypedDict

import torch

from ...config import ExperimentConfig
from ...logging import logger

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


def directory_size_bytes(path: str, *, follow_symlinks: bool = True) -> int:
    """Sum file sizes under a directory tree.

    A non-directory path measures 0 (``os.walk`` yields nothing). Symlinked
    directories are never descended. Unreadable or vanished files are logged
    and counted as zero rather than raising, so callers should treat the total
    as an estimate.

    With ``follow_symlinks=True`` (the default, used by disk preflight) a
    symlink-to-file counts its target's size; a broken symlink counts 0.
    Cleanup passes ``follow_symlinks=False`` so a link's own size is counted —
    ``rmtree`` only unlinks it and does not free the target.
    """
    total = 0
    for root, _, files in os.walk(path):
        for filename in files:
            file_path = os.path.join(root, filename)
            try:
                if follow_symlinks or not os.path.islink(file_path):
                    total += os.path.getsize(file_path)
                else:
                    total += os.lstat(file_path).st_size
            except OSError:
                logger.warning(f"Could not read file size for {file_path}")
    return total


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
    disk_path = output_root
    if not os.path.exists(disk_path):
        parent = os.path.dirname(disk_path) or "."
        disk_path = parent if os.path.exists(parent) else "."
    disk = shutil.disk_usage(disk_path)
    report: DiskPressureReport = {
        "output_dir": output_root,
        "free_gb": disk.free / BYTES_PER_GB,
        "warning_threshold_gb": config.runtime.disk_free_warning_gb,
        "checkpoint_buffer_gb": config.runtime.checkpoint_disk_buffer_gb,
        "paths": [],
    }

    for path in monitored_paths:
        entry: DiskPathUsage = {"path": path, "exists": os.path.exists(path), "size_gb": 0.0}
        if entry["exists"]:
            entry["size_gb"] = directory_size_bytes(path) / BYTES_PER_GB
        report["paths"].append(entry)

    return report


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
