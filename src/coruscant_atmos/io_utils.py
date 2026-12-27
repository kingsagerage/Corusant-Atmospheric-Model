"""Shared atomic I/O, SHA-256 hashing, canonical/sealed JSON, and path safety utilities."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def canonical_json(value: Any) -> str:
    """Serialize *value* deterministically as compact JSON with sorted keys and no NaNs."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def json_digest(value: Any) -> str:
    """Compute the SHA-256 hex digest of the canonical JSON representation of *value*."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            hasher.update(block)
    return hasher.hexdigest()


def safe_child(root: Path | str, relative: Path | str) -> Path:
    """Resolve *relative* under *root* and reject path traversal outside *root*."""
    resolved_root = Path(root).resolve()
    resolved_path = (resolved_root / relative).resolve()
    if resolved_path == resolved_root or not resolved_path.is_relative_to(resolved_root):
        raise ValueError(f"Archive path escapes root directory: {relative!r}")
    return resolved_path


def read_json(path: Path | str) -> Any:
    """Read and parse a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_write_bytes(path: Path | str, data: bytes) -> str:
    """Atomically write *data* to *path* with fsync and post-write SHA-256 verification."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.partial.{uuid.uuid4().hex}")
    expected = hashlib.sha256(data).hexdigest()
    try:
        with temporary.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if sha256_file(temporary) != expected:
            raise OSError(f"Written temporary file checksum differs: {temporary}")
        os.replace(temporary, target)
        if sha256_file(target) != expected:
            raise OSError(f"Published file checksum differs: {target}")
        return expected
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_json(path: Path | str, value: Any, *, pretty: bool = False) -> str:
    """Atomically write *value* as JSON to *path* and return its SHA-256 digest."""
    if pretty:
        payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    else:
        payload = canonical_json(value) + "\n"
    return atomic_write_bytes(path, payload.encode("utf-8"))


def verified_copy(src: Path | str, dst: Path | str) -> str:
    """Copy *src* to *dst* atomically and verify the SHA-256 checksum matches."""
    source = Path(src)
    target = Path(dst)
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = sha256_file(source)
    temporary = target.with_name(f"{target.name}.{uuid.uuid4().hex}.partial")
    try:
        shutil.copyfile(source, temporary)
        if sha256_file(temporary) != expected:
            raise OSError(f"Archive copy checksum mismatch: {target}")
        os.replace(temporary, target)
        return expected
    finally:
        if temporary.exists():
            temporary.unlink()


def sealed_save(path: Path | str, report: dict[str, Any]) -> dict[str, Any]:
    """Attach a SHA-256 ``seal`` over *report* and write it atomically."""
    sealed = dict(report)
    sealed.pop("seal", None)
    sealed["seal"] = json_digest(sealed)
    atomic_write_json(path, sealed)
    return sealed


def sealed_read(path: Path | str) -> dict[str, Any]:
    """Read a JSON object from *path* and verify its embedded SHA-256 ``seal``."""
    raw = read_json(path)
    if not isinstance(raw, dict):
        raise OSError(f"Expected JSON object in sealed file: {path}")
    seal = raw.pop("seal", None)
    if seal != json_digest(raw):
        raise OSError(f"JSON seal checksum mismatch: {path}")
    return raw


def npz_bytes(**arrays: NDArray[Any]) -> bytes:
    """Serialize NumPy arrays into compressed ``.npz`` bytes in memory."""
    stream = io.BytesIO()
    np.savez_compressed(stream, allow_pickle=False, **arrays)
    return stream.getvalue()
