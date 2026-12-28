"""3D ClimaAtmos archive management, GPU preflight checks, benchmark gating, and log excerpting."""

from __future__ import annotations

import csv
import io
import math
import os
import re
import subprocess
import uuid
import zipfile
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from coruscant_atmos.clima_3d.config import (
    MODEL_COMMIT,
    Clima3DConfig,
    fingerprint,
    validate_config,
)
from coruscant_atmos.constants import DAY_SECONDS
from coruscant_atmos.io_utils import (
    atomic_write_json,
    read_json,
    safe_child,
    sha256_file,
    utc_now_iso,
    verified_copy,
)


@dataclass(frozen=True, slots=True)
class GpuInfo:
    """Single-GPU memory telemetry parsed from ``nvidia-smi``."""

    index: str
    uuid: str
    name: str
    total_gib: float
    free_gib: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize GPU telemetry to dictionary."""
        return asdict(self)


def benchmark_config(config: Mapping[str, Any], segment_seconds: int = 3600) -> Clima3DConfig:
    """Derive a two-segment benchmark configuration from *config*."""
    cfg: dict[str, Any] = deepcopy(dict(config))
    cfg["run"].update(
        years=2 * segment_seconds / (cfg["planet"]["year_days"] * DAY_SECONDS),
        segment_seconds=segment_seconds,
        start_seconds=0,
        session_hours=12.0,
    )
    cfg["run"].pop("restart_file", None)
    cfg["run"].pop("baseline", None)
    return validate_config(cfg)


def benchmark_case_name(config: Mapping[str, Any], case_name: str) -> str:
    """Return the deterministic benchmark case directory name."""
    return f"{case_name}_benchmark_{fingerprint(benchmark_config(config))[:10]}"


def gpu_inventory(env: Mapping[str, str] | None = None) -> GpuInfo:
    """Inspect a single visible physical GPU via ``nvidia-smi``."""
    effective_env = dict(os.environ if env is None else env)
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            env=effective_env,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError("Cannot inspect the GPU. Select a GPU runtime and rerun.") from error

    rows: list[GpuInfo] = []
    for row in csv.reader(io.StringIO(raw)):
        if not row:
            continue
        if len(row) != 5:
            raise RuntimeError("Unexpected nvidia-smi memory report: " + raw[:600])
        index, gpu_uuid, name, total, free = (x.strip() for x in row)
        try:
            total_gib, free_gib = float(total) / 1024.0, float(free) / 1024.0
        except ValueError as error:
            raise RuntimeError("GPU memory telemetry is unavailable: " + raw[:600]) from error
        if (
            not all(math.isfinite(x) for x in (total_gib, free_gib))
            or not 0.0 <= free_gib <= total_gib
            or total_gib <= 0.0
        ):
            raise RuntimeError("Invalid GPU memory telemetry: " + raw[:600])
        rows.append(
            GpuInfo(
                index=index,
                uuid=gpu_uuid,
                name=name,
                total_gib=total_gib,
                free_gib=free_gib,
            )
        )

    if len(rows) != 1:
        raise RuntimeError(
            "This resource check requires one physical GPU. "
            "Multiple GPUs need an explicitly configured device mapping."
        )
    visible = effective_env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() not in ("0", rows[0].index, rows[0].uuid):
        raise RuntimeError("CUDA_VISIBLE_DEVICES does not unambiguously select the inspected GPU.")
    return rows[0]


def gpu_preflight(
    config: Mapping[str, Any],
    *,
    report_dir: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Block grids known to OOM on <=16 GiB GPUs before launching the Julia solver."""
    validate_config(config)
    if not config["run"]["require_gpu"]:
        return {"status": "cpu_requested", "gpu_fit_verified": False}
    gpu = gpu_inventory(env)
    n = config["numerics"]
    known_risk = n["h_elem"] >= 30 and n["levels"] >= 63 and gpu.free_gib <= 16.0
    report: dict[str, Any] = {
        "time_utc": utc_now_iso(),
        "gpu": gpu.to_dict(),
        "config_fingerprint": fingerprint(config),
        "numerics": dict(n),
        "status": "blocked_known_memory_risk" if known_risk else "benchmark_required",
        "gpu_fit_verified": False,
        "observation": "h30/L63 initialization exhausted 14.563 GiB in a Colab run",
    }
    if report_dir is not None:
        path = Path(report_dir) / f"{uuid.uuid4().hex}.json"
        atomic_write_json(path, report, pretty=True)
    if known_risk:
        raise RuntimeError(
            "This grid is at least h30 / 63 layers, which already exhausted a 14.56 GiB GPU. "
            "Choose profile='colab' (~256 km, 63 layers) with a new case name or select a larger GPU."
        )
    return report


def error_excerpt(path: Path | str, *, max_lines: int = 12, width: int = 700) -> str:
    """Stream a large solver log and extract the first error/OOM lines with bounded width."""
    selected: list[str] = []
    tail: list[str] = []
    pattern = re.compile(r"ERROR:|Out of GPU memory|CUDA error|signal \(")
    with Path(path).open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            stripped = line.rstrip("\r\n")
            compact = stripped[:width] + (" ..." if len(stripped) > width else "")
            if selected or pattern.search(line):
                selected.append(compact)
                if len(selected) >= max_lines:
                    break
            tail = [*tail, compact][-max_lines:]
    return "\n".join(selected or tail)


def prune_committed_scratch(scratch: Path | str, *, keep_recent: int = 2) -> None:
    """Delete recognized temporary files from older committed scratch segments."""
    segments_root = Path(scratch) / "segments"
    if not segments_root.is_dir():
        return
    committed = sorted(
        (p for p in segments_root.iterdir() if p.is_dir() and (p / "ARCHIVED").exists()),
        key=lambda p: p.name,
    )
    removable_suffixes = {".nc", ".hdf5", ".h5", ".json"}
    for segment in committed[:-keep_recent] if keep_recent > 0 else committed:
        for item in segment.iterdir():
            if item.is_file() and item.suffix in removable_suffixes:
                item.unlink()


class ClimaAtmosArchive:
    """Checksummed, incremental segment archive for 3D ClimaAtmos runs."""

    def __init__(
        self,
        root: Path | str,
        config: Mapping[str, Any],
        *,
        source_digest_value: str = "coruscant-clima-3d-package",
    ) -> None:
        self.root = Path(root).resolve()
        self.config = deepcopy(validate_config(config))
        self.identity: dict[str, Any] = {
            "fingerprint": fingerprint(self.config),
            "source_digest": source_digest_value,
            "model_commit": MODEL_COMMIT,
        }
        self.root.mkdir(parents=True, exist_ok=True)
        lock = self.root / "identity.json"
        if lock.exists() and read_json(lock) != self.identity:
            raise ValueError(
                "Code or physics differs from the archive. Use a new case name; do not mix results."
            )
        if not lock.exists():
            atomic_write_json(lock, self.identity, pretty=True)
            atomic_write_json(self.root / "configuration.json", self.config, pretty=True)

    def _current_endpoint(self) -> int:
        latest = self.root / "latest.json"
        if not latest.exists():
            return 0
        return int(read_json(latest)["endpoint_seconds"])

    def commit(self, segment_dir: Path | str) -> dict[str, Any]:
        """Atomically verify and commit a completed native segment directory."""
        seg = Path(segment_dir)
        ready = read_json(seg / "READY.json")
        if ready["config_fingerprint"] != self.identity["fingerprint"]:
            raise ValueError("Segment configuration fingerprint differs from archive")

        endpoint = int(ready["endpoint_seconds"])
        seg_len = int(self.config["run"]["segment_seconds"])
        current = self._current_endpoint()
        if endpoint == current and (seg / "ARCHIVED").exists():
            pointer = read_json(self.root / "latest.json")
            return dict(read_json(safe_child(self.root, pointer["record"])))
        if endpoint != current + seg_len:
            raise ValueError(f"Expected next endpoint {current + seg_len}, got {endpoint}")

        year_sec = self.config["planet"]["year_days"] * DAY_SECONDS
        year_idx = math.floor((endpoint - 1) / year_sec) + 1
        stem = f"{endpoint:012d}"

        ckpt_src = seg / ready["checkpoint"]
        ckpt_rel = f"checkpoints/{stem}.hdf5"
        ckpt_sha = verified_copy(ckpt_src, self.root / ckpt_rel)

        data_rel = f"data/year_{year_idx:04d}/{stem}.zip"
        data_path = self.root / data_rel
        data_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_zip = data_path.with_name(f"{data_path.name}.{uuid.uuid4().hex}.partial")
        archived_files: list[str] = []
        try:
            with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                for item in sorted(seg.iterdir()):
                    if (
                        item.is_file()
                        and item.name != ready["checkpoint"]
                        and item.name != "ARCHIVED"
                    ):
                        zf.write(item, item.name)
                        archived_files.append(item.name)
            os.replace(tmp_zip, data_path)
        finally:
            if tmp_zip.exists():
                tmp_zip.unlink()
        data_sha = sha256_file(data_path)

        record_rel = f"records/year_{year_idx:04d}/{stem}.json"
        record: dict[str, Any] = {
            **ready,
            "fingerprint": self.identity["fingerprint"],
            "checkpoint_path": ckpt_rel,
            "checkpoint_sha256": ckpt_sha,
            "data_archive": data_rel,
            "data_sha256": data_sha,
            "files": archived_files,
        }
        record_sha = atomic_write_json(self.root / record_rel, record, pretty=True)
        atomic_write_json(
            self.root / "latest.json",
            {
                "endpoint_seconds": endpoint,
                "record": record_rel,
                "record_sha256": record_sha,
            },
            pretty=True,
        )
        (seg / "ARCHIVED").write_text("verified\n", encoding="utf-8")
        self._prune_checkpoints()
        return record

    def _prune_checkpoints(self) -> None:
        """Retain the latest two checkpoints plus the first checkpoint at/after each annual anniversary."""
        ckpts = sorted((self.root / "checkpoints").glob("*.hdf5"))
        if len(ckpts) <= 2:
            return
        year_sec = self.config["planet"]["year_days"] * DAY_SECONDS
        keep = set(ckpts[-2:])
        seen_years: set[int] = set()
        for ckpt in ckpts:
            sec = int(ckpt.stem)
            anniversary = math.floor(sec / year_sec)
            if anniversary >= 1 and anniversary not in seen_years:
                seen_years.add(anniversary)
                keep.add(ckpt)
        for ckpt in ckpts:
            if ckpt not in keep:
                ckpt.unlink()

    def restore(self, run_dir: Path | str) -> dict[str, Any] | None:
        """Verify and stage the latest committed checkpoint into *run_dir* for resume."""
        latest = self.root / "latest.json"
        if not latest.exists():
            return None
        pointer = read_json(latest)
        record_path = safe_child(self.root, pointer["record"])
        if sha256_file(record_path) != pointer["record_sha256"]:
            raise OSError("Invalid latest record checksum")
        record = read_json(record_path)
        if record["fingerprint"] != self.identity["fingerprint"]:
            raise ValueError("Checkpoint case mismatch")
        archive_path = safe_child(self.root, record["data_archive"])
        if sha256_file(archive_path) != record["data_sha256"]:
            raise OSError("Diagnostic archive is damaged")
        checkpoint_path = safe_child(self.root, record["checkpoint_path"])
        if sha256_file(checkpoint_path) != record["checkpoint_sha256"]:
            raise OSError("Restart checkpoint is damaged")

        dest_dir = Path(run_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        staged = dest_dir / checkpoint_path.name
        verified_copy(checkpoint_path, staged)
        return {
            "start_seconds": int(record["endpoint_seconds"]),
            "restart_file": str(staged),
            "baseline": record["baseline"],
            "record": record,
        }
