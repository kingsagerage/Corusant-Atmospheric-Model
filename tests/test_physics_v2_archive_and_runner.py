"""Tests for PhysicsArchive commits, recovery, pruning, ComputeBudget, and refinement metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from coruscant_atmos.constants import DAY_SECONDS, DIAGNOSTIC_NAMES
from coruscant_atmos.physics_v2.archive import PhysicsArchive, case_path
from coruscant_atmos.physics_v2.config import expand_members
from coruscant_atmos.physics_v2.radiation import GreyRadiation
from coruscant_atmos.physics_v2.runner import (
    ComputeBudget,
    campaign_status,
    comparison_metrics,
    run_local_experiment,
)
from coruscant_atmos.physics_v2.solver import initial_state, inventories


def test_archive_commit_load_and_recovery_from_damaged_tail(
    tmp_path: Path, fast_v2_config: dict[str, Any]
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

    # Corrupt newest checkpoint; load() must recover day 1 and write recovery_report.json
    (archive.root / rec2["checkpoint"]).write_bytes(b"CORRUPTED")
    recovered = archive.load()
    assert recovered is not None
    assert recovered[0]["step"] == rec1["step"]
    assert (archive.root / "recovery_report.json").is_file()


def test_archive_rejects_mismatched_config_identity(
    tmp_path: Path, fast_v2_config: dict[str, Any]
) -> None:
    PhysicsArchive(tmp_path / "locked", fast_v2_config, allow_fixtures=True)
    altered = dict(fast_v2_config, co2_ppm=800.0)
    with pytest.raises(ValueError, match="different equations or assumptions"):
        PhysicsArchive(tmp_path / "locked", altered, allow_fixtures=True)


def test_case_path_rejects_unsafe_labels(tmp_path: Path, fast_v2_config: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Unsafe case label"):
        case_path(tmp_path, "../escape", fast_v2_config)


def test_run_local_experiment_resumes_bit_for_bit_identical(
    tmp_path: Path, fast_v2_config: dict[str, Any]
) -> None:
    rad = GreyRadiation(fast_v2_config)
    # Continuous 4-day run
    cont = run_local_experiment(
        tmp_path / "continuous", "demo", fast_v2_config, rad, max_days=4, allow_fixtures=True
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
    assert cont_loaded is not None and res_loaded is not None
    assert cont_loaded[0]["step"] == res_loaded[0]["step"]
    assert np.array_equal(cont_loaded[1]["state"], res_loaded[1]["state"])

    status = campaign_status(tmp_path / "status_root", fast_v2_config)
    assert status["model_days"] == 0.0
    assert not status["complete"]


def test_comparison_metrics_pair_averages_doubled_latitude_grid() -> None:
    rng = np.random.default_rng(7)
    ref = rng.uniform(220.0, 260.0, size=(24, 17, 6, 12))
    # Construct doubled-latitude candidate with tiny perturbation
    cand = np.repeat(ref, 2, axis=-1) + 0.01
    metrics = comparison_metrics(ref, cand)
    assert metrics.passed is True
    assert metrics.max_monthly_global_temperature_difference_k == pytest.approx(0.01, abs=1e-12)

    # Large temperature divergence must fail gate
    bad = np.repeat(ref, 2, axis=-1) + 2.0
    assert comparison_metrics(ref, bad).passed is False


def test_compute_budget_enforces_forecast_cap(tmp_path: Path) -> None:
    budget = ComputeBudget(tmp_path, days=1.0, safety_factor=1.5)
    assert budget.check(remaining_steps=100, seconds_per_step=1.0) == pytest.approx(150.0)
    with pytest.raises(RuntimeError, match="Compute-budget gate"):
        budget.check(remaining_steps=100_000, seconds_per_step=1.0)
