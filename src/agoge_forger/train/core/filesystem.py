"""Filesystem measurements for training preflight and run cleanup."""

import os

from ...logging import logger


def disk_usage_path(output_root: str) -> str:
    """Probe the output directory, its parent, or the working directory for a fresh run."""
    if os.path.exists(output_root):
        return output_root
    parent = os.path.dirname(output_root)
    return parent if os.path.exists(parent) else "."


def _file_size_bytes(path: str, follow_symlinks: bool) -> int:
    try:
        if follow_symlinks or not os.path.islink(path):
            return os.path.getsize(path)
        return os.lstat(path).st_size
    except OSError:
        logger.warning(f"Could not read file size for {path}")
        return 0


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
    return sum(
        _file_size_bytes(os.path.join(root, filename), follow_symlinks)
        for root, _, files in os.walk(path)
        for filename in files
    )
