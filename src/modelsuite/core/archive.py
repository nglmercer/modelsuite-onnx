"""Portable ZIP archives of conversion artifacts and recipe output directories."""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

from .errors import ArtifactError
from .manifest import Artifact, sha256_file

EXCLUDED_DIRS = {"job"}


def default_zip_path(root: str | Path) -> Path:
    root = Path(root).resolve()
    return root.with_name(root.name + ".zip")


def zip_directory(root: str | Path, dest: str | Path | None = None, *, compression: str = "deflated",
                  compresslevel: int = 1, exclude_dirs: set[str] | None = None) -> tuple[Path, Path, int]:
    """Zip a directory below a top-level folder named after it; writes `<zip>.sha256`.

    Returns `(zip_path, sha256_path, uncompressed_bytes)`. `zip64` is enabled for multi-GB model artifacts.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise ArtifactError(f"directory not found: {root}")
    out = Path(dest).resolve() if dest else default_zip_path(root)
    if out.suffix != ".zip":
        raise ArtifactError(f"archive destination must end in .zip: {out}")
    if compression not in ("deflated", "stored"):
        raise ArtifactError(f"compression must be 'deflated' or 'stored', got {compression!r}")
    exclude = set(exclude_dirs or ())
    zcompression = zipfile.ZIP_DEFLATED if compression == "deflated" else zipfile.ZIP_STORED
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    total = 0
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in exclude)
        for name in sorted(filenames):
            p = Path(dirpath) / name
            rel = p.relative_to(root)
            if rel.parts and rel.parts[0] in exclude:
                continue
            if p.resolve() == out:
                continue
            files.append((p, rel))
    try:
        kwargs = {"compresslevel": compresslevel} if zcompression == zipfile.ZIP_DEFLATED else {}
        with zipfile.ZipFile(tmp, "w", compression=zcompression, allowZip64=True, **kwargs) as zf:
            for p, rel in files:
                total += p.stat().st_size
                zf.write(p, (Path(root.name) / rel).as_posix())
        tmp.replace(out)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    digest = sha256_file(out)
    sha = out.with_name(out.name + ".sha256")
    sha.write_text(f"{digest}  {out.name}\n")
    return out, sha, total


def zip_artifact(root: str | Path, dest: str | Path | None = None, *, compression: str = "deflated",
                 compresslevel: int = 1) -> tuple[Path, Path, int]:
    """Zip a modelsuite artifact for download/redistribution.

    The resumable `job/` directory is deliberately excluded: it can hold rejected or intermediate
    exporter files and is documented as disposable.
    """
    art = Artifact(root)
    if not art.exists():
        raise ArtifactError(f"no manifest.json in {art.root} (is it an artifact directory?)")
    return zip_directory(art.root, dest, compression=compression, compresslevel=compresslevel, exclude_dirs=EXCLUDED_DIRS)
