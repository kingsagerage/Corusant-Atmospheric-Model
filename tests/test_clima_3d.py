"""Pytest unit tests for the 3D ClimaAtmos configuration, archive, GPU preflight, and analysis modules."""

from __future__ import annotations

import copy
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from coruscant_atmos.clima_3d.analysis import (
    century_progress,
    duration_weighted_annual_means,
    read_verified_records,
)
from coruscant_atmos.clima_3d.archive import (
    ClimaAtmosArchive,
    GpuInfo,
    benchmark_case_name,
    benchmark_config,
    error_excerpt,
    gpu_inventory,
    gpu_preflight,
    prune_committed_scratch,
)
from coruscant_atmos.clima_3d.config import (
    default_config,
    fingerprint,
    grid_options,
    notebook_config,
    planning_estimate,
    resource_estimate,
    validate_config,
)
from coruscant_atmos.io_utils import atomic_write_json, read_json


def _make_segment_fixture(root: Path, cfg: Any, day: int = 1, *, synthetic: bool = True) -> Path:
    seg = root / f"seg_{day}"
    seg.mkdir(parents=True, exist_ok=True)
    (seg / "state.hdf5").write_bytes(b"SOFTWARE FIXTURE")
    atomic_write_json(
        seg / "READY.json",
        {
            "endpoint_seconds": day * 86_400,
            "checkpoint": "state.hdf5",
            "config_fingerprint": fingerprint(cfg),
            "baseline": {"energy_j": 1.0},
            "stats": {
                "time_seconds": day * 86_400,
                "segment_mean_surface_temperature_k": 280.0,
                "water_air_kg": 1.0,
                "surface_ice_kg": 0.0,
            },
            "device": "SOFTWARE_FIXTURE" if synthetic else "CPU",
            "wall_seconds": 12.0,
            "solver_wall_seconds": 10.0,
            "synthetic_fixture": synthetic,
        },
        pretty=True,
    )
    return seg


def test_3d_config_validation_fingerprint_and_colab_profile() -> None:
    cfg = default_config()
    validate_config(cfg)
    assert resource_estimate(cfg)["model_days"] == 36_000

    # Session hours must not alter scientific fingerprint
    fp_before = fingerprint(cfg)
    cfg["run"]["session_hours"] = 1.0
    assert fingerprint(cfg) == fp_before

    # Physical parameter change must alter fingerprint
    cfg["urban"]["waste_heat"] = 0.0
    assert fingerprint(cfg) != fp_before

    # Colab profile changes only h_elem (12 vs 30 => 16% stored 3D nodes)
    base = default_config()
    colab = notebook_config(profile="colab")
    assert colab["numerics"]["h_elem"] == 12
    ratio = resource_estimate(colab)["stored_3d_nodes"] / resource_estimate(base)["stored_3d_nodes"]
    assert ratio == pytest.approx(0.16)
    assert "memory_illustration_200_fields_gb" not in planning_estimate(colab)
    assert len(grid_options()) == 4

    # Benchmark configuration and deterministic case naming
    bench = benchmark_config(colab, segment_seconds=3600)
    assert bench["run"]["segment_seconds"] == 3600
    assert benchmark_case_name(colab, "demo").startswith("demo_benchmark_")


def test_3d_config_rejects_float32_and_nonphysical_values() -> None:
    cfg = default_config()
    cfg["numerics"]["precision"] = "float32"
    with pytest.raises(ValueError, match="float64"):
        validate_config(cfg)

    for key, bad_val, pattern in (
        ("initial_water_kg_m2", -1.0, "nonnegative"),
        ("capacity_skin", 0.0, "positive"),
        ("material_albedo", 1.0, r"\[0, 1\)"),
        ("longwave_emissivity", 0.0, "Emissivity"),
        ("initial_temperature", 400.0, "Initial surface temperature"),
    ):
        c: dict[str, Any] = copy.deepcopy(dict(default_config()))
        c["urban"][key] = bad_val
        with pytest.raises(ValueError, match=pattern):
            validate_config(c)

    c_commit: dict[str, Any] = copy.deepcopy(dict(default_config()))
    c_commit["model_commit"] = "0" * 40
    with pytest.raises(ValueError, match="source revision"):
        validate_config(c_commit)

    c_cadence: dict[str, Any] = copy.deepcopy(dict(default_config()))
    c_cadence["numerics"]["radiation_seconds"] = 75
    with pytest.raises(ValueError, match="divisible by dt"):
        validate_config(c_cadence)


def test_3d_archive_commit_restore_corruption_and_retention(tmp_path: Path) -> None:
    cfg = default_config()
    archive = ClimaAtmosArchive(tmp_path / "case", cfg)
    assert archive.restore(tmp_path / "empty_resume") is None

    # Commit day 1 and restore
    seg1 = _make_segment_fixture(tmp_path, cfg, day=1)
    archive.commit(seg1)
    # Idempotent commit succeeds
    archive.commit(seg1)
    assert (seg1 / "ARCHIVED").exists()

    restored = archive.restore(tmp_path / "resume")
    assert restored is not None
    assert restored["start_seconds"] == 86_400
    assert Path(restored["restart_file"]).read_bytes() == b"SOFTWARE FIXTURE"

    # Reject skipped interval
    with pytest.raises(ValueError, match="Expected next endpoint"):
        archive.commit(_make_segment_fixture(tmp_path, cfg, day=3))

    # Reject mixed physics
    altered = copy.deepcopy(cfg)
    altered["urban"]["waste_heat"] = 0.0
    with pytest.raises(ValueError, match="differs from the archive"):
        ClimaAtmosArchive(archive.root, altered)

    # Commit days 2 and 3 -> retains latest 2 checkpoints, all 3 data zips
    archive.commit(_make_segment_fixture(tmp_path, cfg, day=2))
    rec3 = archive.commit(_make_segment_fixture(tmp_path, cfg, day=3))
    assert len(list((archive.root / "checkpoints").glob("*.hdf5"))) == 2
    assert len(list((archive.root / "data").glob("year_*/*.zip"))) == 3

    # Corrupt checkpoint -> restore rejects
    (archive.root / rec3["checkpoint_path"]).write_bytes(b"corrupt")
    with pytest.raises(OSError, match="Restart checkpoint is damaged"):
        archive.restore(tmp_path / "resume_bad")


def test_3d_archive_fractional_year_retention_and_record_verification(tmp_path: Path) -> None:
    cfg = default_config()
    cfg["planet"]["year_days"] = 2.5
    archive = ClimaAtmosArchive(tmp_path / "frac", cfg)
    for day in range(1, 6):
        archive.commit(_make_segment_fixture(tmp_path, cfg, day=day))
    # Day 3 (259200s) is the first checkpoint after the 2.5-day anniversary
    assert (archive.root / "checkpoints" / "000000259200.hdf5").exists()

    # Analysis reader rejects synthetic fixtures after passing integrity checks
    with pytest.raises(ValueError, match="Synthetic software fixtures"):
        read_verified_records(archive.root, verify=True)

    # Corrupting a historical record triggers archived native report mismatch
    rec_path = archive.root / "records" / "year_0001" / "000000086400.json"
    row = read_json(rec_path)
    row["stats"] = {"tampered": 1}
    atomic_write_json(rec_path, row, pretty=True)
    with pytest.raises(OSError, match="archived native report"):
        read_verified_records(archive.root, verify=True)


def test_3d_read_verified_records_and_century_progress(tmp_path: Path) -> None:
    cfg = default_config()
    archive = ClimaAtmosArchive(tmp_path / "native", cfg)
    with pytest.raises(FileNotFoundError, match="No completed native segments"):
        read_verified_records(archive.root)

    for day in range(1, 4):
        archive.commit(_make_segment_fixture(tmp_path, cfg, day=day, synthetic=False))

    loaded_cfg, recs = read_verified_records(archive.root, verify=True)
    assert loaded_cfg["schema"] == cfg["schema"]
    assert len(recs) == 3

    prog = century_progress(archive.root)
    assert prog["measured_segments"] == 2
    assert prog["model_years_completed"] == pytest.approx(3.0 / 360.0)
    assert prog["remaining_wall_days_at_median"] > 0.0


def test_gpu_inventory_preflight_error_excerpt_and_scratch_pruning(tmp_path: Path) -> None:
    with patch.object(
        subprocess, "check_output", return_value="0, GPU-test, TEST GPU, 15360, 14336\n"
    ):
        gpu = gpu_inventory({})
    assert gpu.total_gib == pytest.approx(15.0)
    assert gpu.free_gib == pytest.approx(14.0)

    # Multi-GPU and missing nvidia-smi error paths
    with (
        patch.object(subprocess, "check_output", side_effect=OSError("no nvidia-smi")),
        pytest.raises(RuntimeError, match="Cannot inspect the GPU"),
    ):
        gpu_inventory({})
    with (
        patch.object(
            subprocess,
            "check_output",
            return_value="0, GPU-1, A, 15360, 14336\n1, GPU-2, B, 15360, 14336\n",
        ),
        pytest.raises(RuntimeError, match="one physical GPU"),
    ):
        gpu_inventory({})

    # CPU-requested preflight skips GPU inspection
    cpu_cfg = notebook_config(profile="colab")
    cpu_cfg["run"]["require_gpu"] = False
    assert gpu_preflight(cpu_cfg)["status"] == "cpu_requested"

    # Colab profile (h12/L63) is allowed through with benchmark_required status
    colab_cfg = notebook_config(profile="colab")
    with patch(
        "coruscant_atmos.clima_3d.archive.gpu_inventory",
        return_value=GpuInfo("0", "GPU-1", "T4", 14.563, 14.559),
    ):
        ok_report = gpu_preflight(colab_cfg)
    assert ok_report["status"] == "benchmark_required"

    # Known OOM risk (h30/L63 on <=16 GiB) must block before launch
    climate_cfg = notebook_config(profile="climate")
    with (
        patch(
            "coruscant_atmos.clima_3d.archive.gpu_inventory",
            return_value=GpuInfo("0", "GPU-1", "T4", 14.563, 14.559),
        ),
        pytest.raises(RuntimeError, match=r"14\.56 GiB"),
    ):
        gpu_preflight(climate_cfg, report_dir=tmp_path / "checks")
    assert len(list((tmp_path / "checks").glob("*.json"))) == 1

    # Error excerpt streams past giant preamble and isolates ERROR line
    log = tmp_path / "solver.log"
    log.write_text("preamble" * 5000 + "\nERROR: Out of GPU memory\ncontext\n", encoding="utf-8")
    excerpt = error_excerpt(log)
    assert excerpt.startswith("ERROR: Out of GPU memory")

    # Scratch pruning removes only committed old segments' recognized artifacts
    for i in range(4):
        seg = tmp_path / "segments" / f"{i:012d}"
        seg.mkdir(parents=True)
        (seg / "data.nc").write_bytes(b"FIXTURE")
        (seg / "keep.txt").write_text("keep", encoding="utf-8")
        if i > 0:
            (seg / "ARCHIVED").write_text("verified", encoding="utf-8")
    prune_committed_scratch(tmp_path, keep_recent=2)
    assert (tmp_path / "segments" / "000000000000" / "data.nc").exists()
    assert not (tmp_path / "segments" / "000000000001" / "data.nc").exists()
    assert (tmp_path / "segments" / "000000000001" / "keep.txt").exists()
    assert (tmp_path / "segments" / "000000000002" / "data.nc").exists()


def test_duration_weighted_annual_means_fractional_year() -> None:
    cfg = default_config()
    cfg["planet"]["year_days"] = 2.5
    recs = [
        {
            "stats": {
                "time_seconds": 86_400,
                "segment_mean_surface_temperature_k": 280.0,
                "water_air_kg": 1.0,
                "surface_ice_kg": 0.0,
            }
        },
        {
            "stats": {
                "time_seconds": 172_800,
                "segment_mean_surface_temperature_k": 282.0,
                "water_air_kg": 2.0,
                "surface_ice_kg": 0.0,
            }
        },
        {
            "stats": {
                "time_seconds": 259_200,
                "segment_mean_surface_temperature_k": 286.0,
                "water_air_kg": 3.0,
                "surface_ice_kg": 0.0,
            }
        },
    ]
    annual = duration_weighted_annual_means(cfg, recs, spinup_years=0)
    assert len(annual) == 1
    assert annual[0]["surface_temperature_k"] == pytest.approx(282.0)

    with pytest.raises(ValueError, match="No full post-spin-up"):
        duration_weighted_annual_means(cfg, recs, spinup_years=1)
