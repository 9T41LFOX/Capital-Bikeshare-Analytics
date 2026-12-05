"""Raw-data integrity: SHA-256 manifest so raw files can never change silently."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.config import CHECKSUM_FILE, DAY_CSV, HOUR_CSV, README_TXT

RAW_FILES: tuple[Path, ...] = (DAY_CSV, HOUR_CSV, README_TXT)


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(files: tuple[Path, ...] = RAW_FILES) -> dict[str, dict[str, object]]:
    return {p.name: {"sha256": sha256_of(p), "bytes": p.stat().st_size} for p in files}


def write_manifest(path: Path = CHECKSUM_FILE) -> dict[str, dict[str, object]]:
    manifest = build_manifest()
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_manifest(path: Path = CHECKSUM_FILE) -> list[str]:
    """Return a list of problems (empty list means every raw file is intact)."""
    if not path.exists():
        return [f"manifest not found: {path}"]
    expected = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for name, info in expected.items():
        file_path = path.parent / name
        if not file_path.exists():
            problems.append(f"missing raw file: {name}")
        elif sha256_of(file_path) != info["sha256"]:
            problems.append(f"checksum mismatch (file modified?): {name}")
    return problems
