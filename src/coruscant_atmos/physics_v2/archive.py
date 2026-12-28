"""Checksummed, recoverable checkpoint archive for Physics V2 integrations."""

from __future__ import annotations

import hashlib
import uuid
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coruscant_atmos.constants import (
    DAY_SECONDS,
    DIAGNOSTIC_NAMES,
    MONTH_SECONDS,
    N_STATE,
    YEAR_SECONDS,
)
from coruscant_atmos.io_utils import (
    atomic_write_bytes,
    atomic_write_json,
    json_digest,
    npz_bytes,
    read_json,
    safe_child,
    sealed_read,
    sealed_save,
    sha256_file,
    utc_now_iso,
)
from coruscant_atmos.physics_v2.config import expand_members, validate_config

FloatArray = NDArray[np.float64]

_PHYSICS_SOURCE_FILES: tuple[str, ...] = (
    "config.py",
    "solver.py",
    "radiation.py",
    "checks.py",
    "archive.py",
    "runner.py",
)


def physics_source_digest() -> str:
    """Compute a deterministic SHA-256 digest over the Physics V2 core source files."""
    pkg_dir = Path(__file__).resolve().parent
    return json_digest({name: sha256_file(pkg_dir / name) for name in _PHYSICS_SOURCE_FILES})


def case_path(root: Path | str, label: str, config: Mapping[str, Any]) -> Path:
    """Derive a safe, content-addressed case directory path for *label* and *config*."""
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
    if not label or any(ch not in allowed for ch in label):
        raise ValueError(f"Unsafe case label: {label!r}")
    key = json_digest({"config": dict(config), "source": physics_source_digest()})[:16]
    return Path(root) / "cases" / f"{label}_{key}"


class PhysicsArchive:
    """Atomic, checksummed, self-recovering checkpoint & monthly diagnostic archive."""

    def __init__(
        self,
        root: Path | str,
        config: Mapping[str, Any],
        *,
        allow_fixtures: bool = False,
    ) -> None:
        self.root = Path(root)
        self.config = validate_config(config)
        self.current: dict[str, Any] | None = None
        self.identity: dict[str, Any] = {
            "config": dict(self.config),
            "source": physics_source_digest(),
            "artifact_kind": "software_fixture" if allow_fixtures else "reduced_physics",
        }
        self.fingerprint = json_digest(self.identity)
        self.root.mkdir(parents=True, exist_ok=True)
        identity_path = self.root / "identity.json"
        if identity_path.exists():
            if read_json(identity_path) != self.identity:
                raise ValueError("Saved case uses different equations or assumptions")
        else:
            if list(self.root.glob("commits/*.json")):
                raise OSError("Missing identity for existing checkpoint archive")
            atomic_write_json(identity_path, self.identity)

    @property
    def final_step(self) -> int:
        """Total number of timesteps for the configured simulation length."""
        return int(self.config["years"] * YEAR_SECONDS // self.config["dt"])

    def verify_commit(
        self, path: Path | str, *, verify_months: bool = True
    ) -> tuple[dict[str, Any], dict[str, FloatArray]]:
        """Validate a sealed commit record, its checkpoint arrays, and monthly history."""
        record = sealed_read(path)
        if record["fingerprint"] != self.fingerprint:
            raise ValueError("Different case fingerprint")
        step = record["step"]
        seconds = step * self.config["dt"]
        if type(step) is not int or not 0 <= step <= self.final_step or seconds % DAY_SECONDS:
            raise ValueError("Invalid saved endpoint")

        checkpoint = safe_child(self.root, record["checkpoint"])
        if sha256_file(checkpoint) != record["checkpoint_sha256"]:
            raise OSError("Checkpoint checksum mismatch")
        with np.load(checkpoint, allow_pickle=False) as archive_npz:
            arrays: dict[str, FloatArray] = {k: archive_npz[k].copy() for k in archive_npz.files}

        count = len(expand_members(self.config))
        nlat = int(self.config["nlat"])
        if arrays["state"].shape != (N_STATE, count, nlat) or arrays["pending"].shape != (
            len(DIAGNOSTIC_NAMES),
            count,
            nlat,
        ):
            raise ValueError("Checkpoint array shape mismatch")
        if any(arr.dtype != np.float64 or not np.all(np.isfinite(arr)) for arr in arrays.values()):
            raise ValueError("Invalid checkpoint precision or nonfinite values")
        for key in ("baseline_energy", "baseline_water", "baseline_external"):
            if arrays[key].shape != (count,):
                raise ValueError(f"Invalid initial inventory shape: {key}")

        months = record["months"]
        if len(months) != seconds // MONTH_SECONDS:
            raise ValueError("Monthly history is incomplete")
        for index, item in enumerate(months, 1):
            if item["month"] != index:
                raise ValueError("Noncontiguous monthly history")
            data_path = safe_child(self.root, item["path"])
            if verify_months and sha256_file(data_path) != item["sha256"]:
                raise OSError("Monthly history checksum mismatch")
        if record["pending_seconds"] != seconds % MONTH_SECONDS:
            raise ValueError("Partial-month duration mismatch")
        return record, arrays

    def load(self) -> tuple[dict[str, Any], dict[str, FloatArray]] | None:
        """Load the newest valid commit, automatically recovering from damaged tail commits."""
        candidates = sorted((self.root / "commits").glob("*.json"), reverse=True)
        if not candidates:
            if (self.root / "latest.json").exists():
                raise OSError("Latest pointer exists but all commit records are missing")
            return None

        rejected: list[tuple[str, str]] = []
        for path in candidates:
            try:
                record, arrays = self.verify_commit(path)
            except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile) as err:
                rejected.append((path.name, str(err)))
                continue

            self.current = record
            pointer = {
                "record": path.relative_to(self.root).as_posix(),
                "record_sha256": sha256_file(path),
                "step": record["step"],
            }
            try:
                unchanged = read_json(self.root / "latest.json") == pointer
            except (OSError, ValueError):
                unchanged = False
            if not unchanged:
                atomic_write_json(self.root / "latest.json", pointer)
            if rejected:
                atomic_write_json(
                    self.root / "recovery_report.json",
                    {"time": utc_now_iso(), "rejected": rejected, "resumed_step": record["step"]},
                )
            return record, arrays

        raise OSError(
            "No valid committed checkpoint remains; nothing was restarted silently: "
            + str(rejected[:3])
        )

    def commit(
        self,
        step: int,
        state: FloatArray,
        pending: FloatArray,
        baseline: dict[str, FloatArray],
        *,
        month_mean: FloatArray | None = None,
        checks: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Atomically persist a verified checkpoint and optional 30-day monthly mean."""
        previous = self.current
        old_step = int(previous["step"]) if previous else 0
        if step < old_step or (previous is not None and step == old_step):
            raise ValueError("Commit would repeat or rewind accepted computation")
        seconds = step * self.config["dt"]
        old_seconds = old_step * self.config["dt"]
        if (
            step > self.final_step
            or seconds % DAY_SECONDS
            or seconds - old_seconds > 5 * DAY_SECONDS
        ):
            raise ValueError("Commit must advance by at most five whole model days")

        months: list[dict[str, Any]] = list(previous["months"]) if previous else []
        expected_months = seconds // MONTH_SECONDS
        if expected_months == len(months) + 1:
            if month_mean is None or seconds % MONTH_SECONDS:
                raise ValueError("Month boundary needs a complete mean")
            month_raw = npz_bytes(mean=np.asarray(month_mean, dtype=np.float64))
            month_hash = hashlib.sha256(month_raw).hexdigest()
            month_rel = f"monthly/{expected_months:04d}_{month_hash[:16]}.npz"
            target = self.root / month_rel
            if not target.exists() or sha256_file(target) != month_hash:
                atomic_write_bytes(target, month_raw)
            months.append({"month": expected_months, "path": month_rel, "sha256": month_hash})
        elif expected_months != len(months) or month_mean is not None:
            raise ValueError("Noncontiguous monthly output")

        raw = npz_bytes(
            state=np.asarray(state, dtype=np.float64),
            pending=np.asarray(pending, dtype=np.float64),
            **{f"baseline_{k}": np.asarray(v, dtype=np.float64) for k, v in baseline.items()},
        )
        stamp = f"{step:012d}_{uuid.uuid4().hex[:12]}"
        checkpoint_rel = f"checkpoints/{stamp}.npz"
        ckpt_hash = atomic_write_bytes(self.root / checkpoint_rel, raw)
        record: dict[str, Any] = {
            "step": int(step),
            "fingerprint": self.fingerprint,
            "checkpoint": checkpoint_rel,
            "checkpoint_sha256": ckpt_hash,
            "months": months,
            "pending_seconds": int(seconds % MONTH_SECONDS),
            "checks": checks or {},
            "saved_utc": utc_now_iso(),
        }
        commit_path = self.root / "commits" / f"{stamp}.json"
        sealed_save(commit_path, record)
        self.verify_commit(commit_path, verify_months=False)
        atomic_write_json(
            self.root / "latest.json",
            {
                "record": commit_path.relative_to(self.root).as_posix(),
                "record_sha256": sha256_file(commit_path),
                "step": int(step),
            },
        )
        self.current = record
        self._prune()
        return record

    def _prune(self) -> None:
        """Retain annual boundaries plus the 24 most recent commits."""
        paths = sorted((self.root / "commits").glob("*.json"), reverse=True)
        keep = set(paths[:24])
        for path in paths:
            try:
                record = sealed_read(path)
            except (OSError, ValueError):
                continue
            if (record["step"] * self.config["dt"]) % YEAR_SECONDS == 0:
                keep.add(path)
        for path in paths:
            if path in keep:
                continue
            try:
                record = sealed_read(path)
                checkpoint = safe_child(self.root, record["checkpoint"])
            except (OSError, ValueError, KeyError):
                continue
            if checkpoint.parent != self.root.resolve() / "checkpoints":
                raise ValueError("Unexpected checkpoint path during pruning")
            path.unlink()
            if checkpoint.exists():
                checkpoint.unlink()

    def load_monthly_means(self) -> FloatArray:
        """Read and checksum-verify all committed 30-day monthly diagnostic arrays."""
        saved = self.load()
        if saved is None:
            raise RuntimeError("No committed data")
        record, _ = saved
        means: list[FloatArray] = []
        for item in record["months"]:
            path = safe_child(self.root, item["path"])
            if sha256_file(path) != item["sha256"]:
                raise OSError(f"Monthly diagnostic checksum mismatch: {item['path']}")
            with np.load(path, allow_pickle=False) as data:
                means.append(data["mean"].copy())
        if not means:
            raise RuntimeError("No complete model month is saved yet")
        return np.stack(means)
