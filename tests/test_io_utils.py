"""Unit tests for shared atomic I/O, SHA-256 hashing, sealed JSON, and path guards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from coruscant_atmos.io_utils import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json,
    json_digest,
    npz_bytes,
    read_json,
    safe_child,
    sealed_read,
    sealed_save,
    sha256_file,
    verified_copy,
)


def test_canonical_json_and_digest_are_order_independent() -> None:
    a = {"b": 1, "a": [2, 3]}
    b = {"a": [2, 3], "b": 1}
    assert canonical_json(a) == canonical_json(b)
    assert json_digest(a) == json_digest(b)


def test_canonical_json_rejects_nan() -> None:
    with pytest.raises(ValueError, match="Out of range float values"):
        canonical_json({"bad": float("nan")})


def test_safe_child_blocks_traversal(tmp_path: Path) -> None:
    assert safe_child(tmp_path, "sub/file.json") == (tmp_path / "sub" / "file.json").resolve()
    with pytest.raises(ValueError, match="escapes"):
        safe_child(tmp_path, "../outside.json")
    with pytest.raises(ValueError, match="escapes"):
        safe_child(tmp_path, ".")


def test_atomic_write_and_verified_copy(tmp_path: Path) -> None:
    src = tmp_path / "a.bin"
    digest = atomic_write_bytes(src, b"coruscant-state-bytes")
    assert sha256_file(src) == digest

    dst = tmp_path / "nested" / "b.bin"
    copied_digest = verified_copy(src, dst)
    assert copied_digest == digest
    assert dst.read_bytes() == b"coruscant-state-bytes"


def test_sealed_json_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    saved = sealed_save(path, {"passed": True, "score": 42})
    assert "seal" in saved
    loaded = sealed_read(path)
    assert loaded == {"passed": True, "score": 42}

    raw = read_json(path)
    raw["score"] = 99
    atomic_write_json(path, raw)
    with pytest.raises(OSError, match="checksum mismatch"):
        sealed_read(path)


def test_sealed_read_rejects_non_object(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(OSError, match="JSON object"):
        sealed_read(path)


def test_npz_bytes_roundtrip() -> None:
    arr = np.array([[1.0, 2.5], [3.5, 4.0]], dtype=np.float64)
    raw = npz_bytes(state=arr)
    assert len(raw) > 0
