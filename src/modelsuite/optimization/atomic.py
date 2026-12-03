"""Small filesystem helpers for publishing multi-file ONNX outputs."""
from __future__ import annotations

import os
from pathlib import Path

from ..core.errors import ModelSuiteError


def publish_onnx_pair(tmp_model: Path, tmp_data: Path, dst: Path, dst_data: Path) -> None:
    """Publish graph+external data with rollback backups.

    ONNX external-data models are two inseparable files, so this cannot be perfectly atomic.
    Existing files are first renamed aside, the weights are moved before the graph, and any
    failure restores the previous pair. Backups use a process-local suffix in the same directory.
    """
    for target in (dst, dst_data):
        if target.exists() and not target.is_file():
            raise ModelSuiteError(f"refusing to replace non-file output path: {target}")
    suffix = f".bak-{os.getpid()}"
    backups: list[tuple[Path, Path]] = []
    try:
        for target in (dst, dst_data):
            if target.exists():
                backup = target.with_name(target.name + suffix)
                if backup.exists():
                    backup.unlink()
                os.replace(target, backup)
                backups.append((target, backup))
        if tmp_data.exists():
            os.replace(tmp_data, dst_data)
        os.replace(tmp_model, dst)
    except Exception:
        for target, backup in reversed(backups):
            try:
                if target.exists():
                    target.unlink()
                if backup.exists():
                    os.replace(backup, target)
            except OSError:
                pass
        raise
    for _, backup in backups:
        if backup.exists():
            backup.unlink()
