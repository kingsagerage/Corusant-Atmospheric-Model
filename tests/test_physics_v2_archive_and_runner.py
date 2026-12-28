"""Tests for PhysicsArchive commits, recovery, pruning, ComputeBudget, and refinement metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from coruscant_atmos.constants import DAY_SECONDS, DIAGNOSTIC_NAMES
from coruscant_atmos.physics_v2.archive import PhysicsArchive, case_path
from coruscant_atmos.physics_v2.config import PhysicsV2Config, expand_members
from coruscant_atmos.physics_v2.radiation import GreyRadiation
from coruscant_atmos.physics_v2.runner import (
    ComputeBudget,
    campaign_status,
    comparison_metrics,
    qualify_numerics,
    run_local_experiment,
    saved_qualification,
)
from coruscant_atmos.physics_v2.solver import initial_state, inventories


def test_archive_commit_load_and_recovery_from_damaged_tail(
    tmp_path: Path, fast_v2_config: PhysicsV2Config
) -> None:
    archive = PhysicsArchive(tmp_path / "case", fast_v2_config, allow_fixtures=True)
    state = initial_state(fast_v2_config)
    baseline = inventories(state)
    pending = np.zeros(
        (len(DIAGNOSTIC_NAMES), len(expand_members(fast_v2_config)), fast_v2_config["nlat"]),
        dtype=np.float64,
    )
    steps_per_day = DAY_SECONDS // fast_v2_config["dt"]

    archive.commit(0, state, pending, baseline)
    rec1 = archive.commit(steps_per_day, state, pending, baseline)
    rec2 = archive.commit(2 * steps_per_day, state, pending, baseline)

    # Guard against repeating or jumping >5 days
    with pytest.raises(ValueError, match="repeat or rewind"):
        archive.commit(2 * steps_per_day, state, pending, baseline)
    with pytest.raises(ValueError, match="at most five whole model days"):
        archive.commit(10 * steps_per_day, state, pending, baseline)

    # Corrupt newest checkpoint; load() must recover day 1 and write recovery_report.json
    (archive.root / rec2["checkpoint"]).write_bytes(b"CORRUPTED")
    recovered = archive.load()
    assert recovered is not None
    assert recovered[0]["step"] == rec1["step"]
    assert (archive.root / "recovery_report.json").is_file()


def test_archive_monthly_means_pruning_and_corruption(
    tmp_path: Path, fast_v2_config: PhysicsV2Config
) -> None:
    archive = PhysicsArchive(tmp_path / "monthly", fast_v2_config, allow_fixtures=True)
    with pytest.raises(RuntimeError, match="No committed data"):
        archive.load_monthly_means()

    state = initial_state(fast_v2_config)
    baseline = inventories(state)
    shape = (len(DIAGNOSTIC_NAMES), len(expand_members(fast_v2_config)), fast_v2_config["nlat"])
    pending = np.zeros(shape, dtype=np.float64)
    steps_per_day = DAY_SECONDS // fast_v2_config["dt"]

    archive.commit(0, state, pending, baseline)
    with pytest.raises(RuntimeError, match="No complete model month"):
        archive.load_monthly_means()

    # Advance 30 days (triggers >24 commit pruning and completes month 1)
    for day in range(1, 31):
        month_mean = np.full(shape, 250.0, dtype=np.float64) if day == 30 else None
        archive.commit(day * steps_per_day, state, pending, baseline, month_mean=month_mean)

    # Only latest 24 commits + year-0 boundary are kept
    commit_files = list((archive.root / "commits").glob("*.json"))
    assert len(commit_files) == 25

    means = archive.load_monthly_means()
    assert means.shape == (1, *shape)
    assert float(means[0, 0, 0, 0]) == pytest.approx(250.0)

    # Tamper with monthly file -> direct verify_commit raises checksum mismatch,
    # while load() auto-recovers to day 29 (before month 1) and writes recovery_report.json
    day30_commit = sorted((archive.root / "commits").glob("*.json"))[-1]
    month_file = next((archive.root / "monthly").glob("*.npz"))
    month_file.write_bytes(b"TAMPERED")
    with pytest.raises(OSError, match="checksum mismatch"):
        archive.verify_commit(day30_commit, verify_months=True)
    with pytest.raises(RuntimeError, match="No complete model month"):
        archive.load_monthly_means()
    assert (archive.root / "recovery_report.json").is_file()


def test_archive_rejects_mismatched_config_identity(
    tmp_path: Path, fast_v2_config: PhysicsV2Config
) -> None:
    PhysicsArchive(tmp_path / "locked", fast_v2_config, allow_fixtures=True)
    altered = dict(fast_v2_config, co2_ppm=800.0)
    with pytest.raises(ValueError, match="different equations or assumptions"):
        PhysicsArchive(tmp_path / "locked", altered, allow_fixtures=True)


def test_case_path_rejects_unsafe_labels(tmp_path: Path, fast_v2_config: PhysicsV2Config) -> None:
    with pytest.raises(ValueError, match="Unsafe case label"):
        case_path(tmp_path, "../escape", fast_v2_config)


def test_run_local_experiment_resumes_bit_for_bit_identical(
    tmp_path: Path, fast_v2_config: PhysicsV2Config
) -> None:
    rad = GreyRadiation(fast_v2_config)
    budget = ComputeBudget(tmp_path / "budget", days=1.0)
    # Continuous 4-day run with ComputeBudget
    cont = run_local_experiment(
        tmp_path / "continuous",
        "demo",
        fast_v2_config,
        rad,
        max_days=4,
        allow_fixtures=True,
        budget=budget,
    )
    # Interrupted 2-day + 2-day resumed run
    run_local_experiment(
        tmp_path / "resumed", "demo", fast_v2_config, rad, max_days=2, allow_fixtures=True
    )
    resumed = run_local_experiment(
        tmp_path / "resumed", "demo", fast_v2_config, rad, max_days=2, allow_fixtures=True
    )
    cont_loaded = cont.load()
    res_loaded = resumed.load()
    assert cont_loaded is not None
    assert res_loaded is not None
    assert cont_loaded[0]["step"] == res_loaded[0]["step"]
    assert np.array_equal(cont_loaded[1]["state"], res_loaded[1]["state"])

    status = campaign_status(tmp_path / "status_root", fast_v2_config)
    assert status["model_days"] == 0.0
    assert not status["complete"]


def test_run_local_experiment_saves_rejected_evidence_on_failure(
    tmp_path: Path, fast_v2_config: PhysicsV2Config
) -> None:
    def _exploding_rad(state: np.ndarray[Any, Any], _sec: float) -> np.ndarray[Any, Any]:
        # Violates flux closure and overheats surface beyond temperature_max
        out = np.zeros((5, state.shape[1], state.shape[2]), dtype=np.float64)
        out[0] = 1e6
        out[4] = 1e6
        return out

    with pytest.raises(RuntimeError, match="left the reviewed"):
        run_local_experiment(
            tmp_path, "explode", fast_v2_config, _exploding_rad, max_days=1, allow_fixtures=True
        )
    case_dir = case_path(tmp_path, "explode", fast_v2_config)
    assert len(list((case_dir / "rejected").glob("*.json"))) == 1
    assert len(list((case_dir / "rejected").glob("*.npz"))) == 1


def test_comparison_metrics_pair_averages_doubled_latitude_grid() -> None:
    rng = np.random.default_rng(7)
    ref = rng.uniform(220.0, 260.0, size=(24, 17, 6, 12))
    # Construct doubled-latitude candidate with tiny perturbation
    cand = np.repeat(ref, 2, axis=-1) + 0.01
    metrics = comparison_metrics(ref, cand)
    assert metrics.passed is True
    assert metrics.max_monthly_global_temperature_difference_k == pytest.approx(0.01, abs=1e-12)
    assert metrics.to_dict()["passed"] is True

    # Large temperature divergence must fail gate
    bad = np.repeat(ref, 2, axis=-1) + 2.0
    assert comparison_metrics(ref, bad).passed is False

    # Incompatible shapes raise ValueError
    with pytest.raises(ValueError, match="shapes differ"):
        comparison_metrics(ref, np.zeros((24, 17, 6, 10)))


def test_qualify_numerics_passes_caches_and_blocks_failure(
    tmp_path: Path, fast_v2_config: PhysicsV2Config
) -> None:
    def _mock_runner(
        root: Path | str,
        label: str,
        cfg: Any,
        *,
        perturbation: float = 0.0,
    ) -> PhysicsArchive:
        archive = PhysicsArchive(case_path(root, label, cfg), cfg, allow_fixtures=True)
        state = initial_state(cfg)
        baseline = inventories(state)
        shape = (len(DIAGNOSTIC_NAMES), len(expand_members(cfg)), int(cfg["nlat"]))
        pending = np.zeros(shape, dtype=np.float64)
        archive.commit(0, state, pending, baseline)
        steps_per_day = DAY_SECONDS // int(cfg["dt"])
        # Commit 30 days in 5-day increments to reach month 1
        offset = perturbation if "double_radiation_levels" in label else 0.0
        for day in range(5, 31, 5):
            mean = np.full(shape, 250.0 + offset, dtype=np.float64) if day == 30 else None
            archive.commit(day * steps_per_day, state, pending, baseline, month_mean=mean)
        return archive

    report = qualify_numerics(tmp_path / "ok", fast_v2_config, _mock_runner)
    assert report["passed"] is True
    assert saved_qualification(tmp_path / "ok", fast_v2_config) is not None
    # Cached hit does not re-run
    assert qualify_numerics(tmp_path / "ok", fast_v2_config, _mock_runner)["key"] == report["key"]

    with pytest.raises(RuntimeError, match="Numerical refinement gate failed"):
        qualify_numerics(
            tmp_path / "fail",
            fast_v2_config,
            lambda r, lbl, c: _mock_runner(r, lbl, c, perturbation=5.0),
        )


def test_compute_budget_enforces_forecast_cap_and_persists_sessions(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Budget days"):
        ComputeBudget(tmp_path, days=40.0)
    with pytest.raises(ValueError, match="safety_factor"):
        ComputeBudget(tmp_path, days=1.0, safety_factor=0.5)

    budget = ComputeBudget(tmp_path, days=1.0, safety_factor=1.5)
    assert budget.check(remaining_steps=100, seconds_per_step=1.0) == pytest.approx(150.0)
    with pytest.raises(RuntimeError, match="Compute-budget gate"):
        budget.check(remaining_steps=100_000, seconds_per_step=1.0)

    # Disabled cap returns forecast without raising
    unlimited = ComputeBudget(tmp_path, days=None)
    assert unlimited.previous >= 0.0
    assert unlimited.check(remaining_steps=100_000, seconds_per_step=1.0) == pytest.approx(
        150_000.0
    )
