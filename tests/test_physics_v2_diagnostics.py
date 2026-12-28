"""Tests for Physics V2 diagnostics, real dataset verification, bifurcation detection, and plotting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from coruscant_atmos.physics_v2.config import PhysicsV2Config
from coruscant_atmos.physics_v2.diagnostics import (
    checkpoint_residuals,
    compare_campaigns,
    compute_paired_warming,
    detect_bifurcations,
    load_annual_csv,
    parse_scenario_label,
    plot_bifurcation_trajectories,
    scenario_trajectory,
    summarize_window,
    verify_report_manifest,
)
from coruscant_atmos.physics_v2.solver import initial_state, inventories


def test_parse_scenario_label() -> None:
    assert parse_scenario_label("commercial__water_low__heated") == (
        "commercial",
        "water_low",
        True,
    )
    assert parse_scenario_label("low_density_residential__central__control") == (
        "low_density_residential",
        "central",
        False,
    )
    with pytest.raises(ValueError, match="Unrecognized"):
        parse_scenario_label("bad_label")


def test_saved_result_manifests_pass_sha256_verification(repo_root: Path) -> None:
    for rel in ("results/physics_v2_rrtmg", "results/month_budget_v1_grey"):
        status = verify_report_manifest(repo_root / rel)
        assert status["passed"] is True
        assert status["verified_files"] == 10


def test_verify_report_manifest_detects_tampering(tmp_path: Path) -> None:
    (tmp_path / "data.csv").write_text("x\n1\n", encoding="utf-8")
    (tmp_path / "report_manifest.json").write_text(
        json.dumps({"signature": "abc", "files": {"data.csv": "0" * 64}}),
        encoding="utf-8",
    )
    with pytest.raises(OSError, match="checksum verification failed"):
        verify_report_manifest(tmp_path)


def test_physics_v2_dataset_detects_water_low_habitable_bifurcations(repo_root: Path) -> None:
    csv_path = repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv"
    records = load_annual_csv(csv_path)
    assert len(records) == 78 * 100

    summaries = summarize_window(records, start_year=91, end_year=100)
    assert len(summaries) == 78
    assert summaries["commercial__central__heated"].to_dict()["heated"] is True

    pairs = compute_paired_warming(summaries)
    assert len(pairs) == 39

    habitable = [p for p in pairs if p.is_habitable_heated]
    assert {(p.surface, p.variant) for p in habitable} == {
        ("high_density_residential", "water_low"),
        ("commercial", "water_low"),
    }

    outliers = detect_bifurcations(pairs, anomaly_threshold_k=20.0)
    by_surface = {o.surface: o for o in outliers}
    assert set(by_surface) == {"high_density_residential", "commercial"}
    assert by_surface["high_density_residential"].warming_k == pytest.approx(70.325, abs=0.05)
    assert by_surface["commercial"].warming_k == pytest.approx(75.031, abs=0.05)

    with pytest.raises(ValueError, match="No annual records"):
        summarize_window(records, start_year=999, end_year=1000)
    with pytest.raises(KeyError, match="not found"):
        scenario_trajectory(records, "nonexistent__central__heated")


def test_compare_campaigns_v1_grey_vs_v2_rrtmg(repo_root: Path) -> None:
    v1 = load_annual_csv(repo_root / "results" / "month_budget_v1_grey" / "annual_global.csv")
    v2 = load_annual_csv(repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv")
    rows = compare_campaigns(v1, v2, start_year=91, end_year=100)
    by_key = {(r.surface, r.variant): r for r in rows}

    # Central snowballs cooled in V2 RRTMG relative to V1 Grey
    assert by_key[("commercial", "central")].heated_delta_k < -10.0
    assert by_key[("high_density_residential", "central")].control_delta_k < -15.0

    # water_low heated scenarios jumped > +40 K warmer in V2 RRTMG (habitable bifurcation)
    assert by_key[("high_density_residential", "water_low")].heated_delta_k > 45.0
    assert by_key[("commercial", "water_low")].heated_delta_k > 40.0
    assert "heated_delta_k" in by_key[("commercial", "water_low")].to_dict()


def test_high_density_water_low_exhibits_delayed_spontaneous_deglaciation(repo_root: Path) -> None:
    csv_path = repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv"
    records = load_annual_csv(csv_path)
    traj = scenario_trajectory(records, "high_density_residential__water_low__heated")
    by_year = {r.model_year: r for r in traj}

    # Initially freezes deep below 0 C by year 3, then spontaneously thaws above 281 K by year 100
    assert by_year[3].surface_temperature_k < 245.0
    assert by_year[3].surface_albedo is not None
    assert by_year[3].surface_albedo > 0.65
    assert by_year[100].surface_temperature_k > 281.5
    assert by_year[100].surface_albedo is not None
    assert by_year[100].surface_albedo < 0.25


def test_checkpoint_residuals_at_zero_and_nonzero_seconds(
    fast_v2_config: PhysicsV2Config,
) -> None:
    state = initial_state(fast_v2_config)
    inv = inventories(state)
    arrays = {
        "state": state,
        "baseline_energy": inv["energy"],
        "baseline_water": inv["water"],
        "baseline_external": inv["external"],
    }
    res0 = checkpoint_residuals(arrays, 0.0, fast_v2_config)
    assert np.all(np.isnan(res0["energy_residual_w_m2"]))
    assert np.all(res0["water_error_kg_m2"] == 0.0)

    res1 = checkpoint_residuals(arrays, 86_400.0, fast_v2_config)
    assert np.all(res1["energy_residual_w_m2"] == 0.0)
    assert np.all(res1["energy_gate_fraction"] == 0.0)


def test_plot_bifurcation_trajectories_creates_png_for_v2_and_v1(
    repo_root: Path, tmp_path: Path
) -> None:
    v2_records = load_annual_csv(repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv")
    out_v2 = plot_bifurcation_trajectories(v2_records, tmp_path / "bifurcation_v2.png", dpi=100)
    assert out_v2.is_file()
    assert out_v2.stat().st_size > 10_000

    # V1 grey dataset has no surface_albedo column -> falls back cleanly to surface ice
    v1_records = load_annual_csv(
        repo_root / "results" / "month_budget_v1_grey" / "annual_global.csv"
    )
    out_v1 = plot_bifurcation_trajectories(v1_records, tmp_path / "bifurcation_v1.png", dpi=100)
    assert out_v1.is_file()
    assert out_v1.stat().st_size > 10_000
