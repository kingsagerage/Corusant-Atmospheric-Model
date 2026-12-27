"""Tests for Physics V2 diagnostics, real dataset verification, bifurcation detection, and plotting."""

from __future__ import annotations

from pathlib import Path

import pytest

from coruscant_atmos.physics_v2.diagnostics import (
    compute_paired_warming,
    detect_bifurcations,
    load_annual_csv,
    parse_scenario_label,
    plot_bifurcation_trajectories,
    scenario_trajectory,
    summarize_window,
    verify_report_manifest,
)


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


def test_physics_v2_dataset_detects_water_low_habitable_bifurcations(repo_root: Path) -> None:
    csv_path = repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv"
    records = load_annual_csv(csv_path)
    assert len(records) == 78 * 100

    summaries = summarize_window(records, start_year=91, end_year=100)
    assert len(summaries) == 78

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


def test_high_density_water_low_exhibits_delayed_spontaneous_deglaciation(repo_root: Path) -> None:
    csv_path = repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv"
    records = load_annual_csv(csv_path)
    traj = scenario_trajectory(records, "high_density_residential__water_low__heated")
    by_year = {r.model_year: r for r in traj}

    # Initially freezes deep below 0 C by year 3, then spontaneously thaws above 281 K by year 100
    assert by_year[3].surface_temperature_k < 245.0
    assert by_year[3].surface_albedo is not None and by_year[3].surface_albedo > 0.65
    assert by_year[100].surface_temperature_k > 281.5
    assert by_year[100].surface_albedo is not None and by_year[100].surface_albedo < 0.25


def test_plot_bifurcation_trajectories_creates_png(repo_root: Path, tmp_path: Path) -> None:
    csv_path = repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv"
    records = load_annual_csv(csv_path)
    out = plot_bifurcation_trajectories(records, tmp_path / "bifurcation.png", dpi=100)
    assert out.is_file()
    assert out.stat().st_size > 10_000
