"""Read-only verification and summary statistics for 3D ClimaAtmos archives."""

from __future__ import annotations

import json
import math
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from coruscant_atmos.clima_3d.config import fingerprint
from coruscant_atmos.constants import DAY_SECONDS
from coruscant_atmos.io_utils import read_json, safe_child, sha256_file


def read_verified_records(
    case: Path | str, *, verify: bool = True
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load and checksum-verify all committed segment records in a 3D ClimaAtmos case."""
    case_dir = Path(case)
    identity = read_json(case_dir / "identity.json")
    cfg: dict[str, Any] = read_json(case_dir / "configuration.json")
    if fingerprint(cfg) != identity["fingerprint"]:
        raise ValueError("Case configuration is damaged or changed")
    latest_path = case_dir / "latest.json"
    if not latest_path.exists():
        raise FileNotFoundError("No completed native segments have been committed yet.")
    pointer = read_json(latest_path)
    latest_record_path = safe_child(case_dir, pointer["record"])
    if sha256_file(latest_record_path) != pointer["record_sha256"]:
        raise OSError("Invalid latest record checksum")

    out: list[dict[str, Any]] = []
    for path in sorted((case_dir / "records").glob("year_*/*.json")):
        if int(path.stem) > pointer["endpoint_seconds"]:
            continue
        row = read_json(path)
        if row["fingerprint"] != identity["fingerprint"]:
            raise ValueError("Mixed experiment archive")
        archive = safe_child(case_dir, row["data_archive"])
        if verify:
            if sha256_file(archive) != row["data_sha256"]:
                raise OSError(f"Damaged data archive: {archive}")
            with zipfile.ZipFile(archive) as zf:
                native = json.loads(zf.read("READY.json"))
            if any(row.get(k) != v for k, v in native.items()):
                raise OSError(f"Record differs from archived native report: {path.name}")
        if row.get("synthetic_fixture", False):
            raise ValueError("Synthetic software fixtures are not climate output")
        out.append(row)

    if not out:
        raise FileNotFoundError("No completed native segments have been archived yet.")
    endpoints = np.array([r["endpoint_seconds"] for r in out], dtype=np.int64)
    seg_len = int(cfg["run"]["segment_seconds"])
    if (
        int(endpoints[-1]) != int(pointer["endpoint_seconds"])
        or int(endpoints[0]) != seg_len
        or bool(np.any(np.diff(endpoints) != seg_len))
    ):
        raise ValueError("Archive contains missing or overlapping intervals")
    return cfg, out


def century_progress(case: Path | str) -> dict[str, Any]:
    """Estimate remaining wall days for a running 3D ClimaAtmos century case."""
    cfg, recs = read_verified_records(case, verify=False)
    done = int(recs[-1]["endpoint_seconds"])
    year_sec = float(cfg["planet"]["year_days"]) * DAY_SECONDS
    total = float(cfg["run"]["years"]) * year_sec
    warm = recs[1:] or recs
    costs = np.array([float(r["wall_seconds"]) for r in warm[-10:]], dtype=np.float64)
    segments_left = (total - done) / float(cfg["run"]["segment_seconds"])
    return {
        "model_years_completed": done / year_sec,
        "percent_complete": 100.0 * done / total,
        "measured_segments": len(warm),
        "remaining_wall_days_at_median": float(np.median(costs) * segments_left / DAY_SECONDS),
        "remaining_wall_days_at_p90": float(np.quantile(costs, 0.9) * segments_left / DAY_SECONDS),
        "estimate_excludes_queue_time_reinstalls_checkpoint_io_and_archiving": True,
    }


def duration_weighted_annual_means(
    cfg: Mapping[str, Any],
    records_list: list[dict[str, Any]],
    *,
    spinup_years: int = 0,
) -> list[dict[str, float]]:
    """Compute exact duration-weighted annual averages (handling fractional ``year_days``)."""
    step = float(cfg["run"]["segment_seconds"])
    year_sec = float(cfg["planet"]["year_days"]) * DAY_SECONDS
    ends = np.array([float(r["stats"]["time_seconds"]) for r in records_list], dtype=np.float64)
    starts = ends - step
    temps = np.array(
        [float(r["stats"]["segment_mean_surface_temperature_k"]) for r in records_list],
        dtype=np.float64,
    )
    water_air = np.array(
        [float(r["stats"]["water_air_kg"]) for r in records_list], dtype=np.float64
    )
    ice = np.array([float(r["stats"]["surface_ice_kg"]) for r in records_list], dtype=np.float64)

    eligible: list[dict[str, float]] = []
    n_years = math.floor((float(ends[-1]) + 1e-6) / year_sec)
    for i in range(n_years):
        if i < spinup_years:
            continue
        weights = np.maximum(
            0.0, np.minimum(ends, (i + 1) * year_sec) - np.maximum(starts, i * year_sec)
        )
        if not math.isclose(float(weights.sum()), year_sec, rel_tol=0.0, abs_tol=1e-6):
            continue
        eligible.append(
            {
                "year": float(i + 1),
                "surface_temperature_k": float(np.dot(weights, temps) / year_sec),
                "water_air_kg": float(np.dot(weights, water_air) / year_sec),
                "surface_ice_kg": float(np.dot(weights, ice) / year_sec),
            }
        )
    if not eligible:
        raise ValueError(
            "No full post-spin-up model years. Short smoke runs cannot establish climate."
        )
    return eligible
