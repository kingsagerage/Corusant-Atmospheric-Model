"""End-to-end tests for the ``coruscant`` CLI subcommands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coruscant_atmos.cli import main


def test_cli_summarize_json(repo_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    csv_path = repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv"
    rc = main(["summarize", "--csv", str(csv_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scenario_count"] == 78
    assert payload["habitable_heated_count"] == 2
    assert len(payload["bifurcations"]) == 2


def test_cli_trajectory_json(repo_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    csv_path = repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv"
    rc = main(
        [
            "trajectory",
            "high_density_residential__water_low__heated",
            "--csv",
            str(csv_path),
            "--every",
            "25",
            "--json",
        ]
    )
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["model_year"] == 1
    assert rows[-1]["model_year"] == 100
    assert rows[-1]["surface_temperature_k"] > 281.0


def test_cli_validate_config_both_models(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate-config", "--model", "physics-v2"]) == 0
    v2_out = json.loads(capsys.readouterr().out)
    assert v2_out["valid"] is True
    assert v2_out["scenario_count"] == 78

    assert main(["validate-config", "--model", "clima-3d", "--profile", "colab"]) == 0
    c3d_out = json.loads(capsys.readouterr().out)
    assert c3d_out["valid"] is True
    assert len(c3d_out["fingerprint"]) == 64


def test_cli_verify_results(repo_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "verify-results",
            str(repo_root / "results" / "physics_v2_rrtmg"),
            str(repo_root / "results" / "month_budget_v1_grey"),
        ]
    )
    assert rc == 0
    reports = json.loads(capsys.readouterr().out)
    assert len(reports) == 2
    assert all(r["passed"] for r in reports)


def test_cli_simulate_local_grey(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "simulate",
            "--surface",
            "commercial",
            "--variants",
            "central",
            "water_low",
            "--days",
            "2",
            "--nlat",
            "12",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["conservation"]["max_water_error_kg_m2"] < 1e-12
    assert out["conservation"]["max_cumulative_energy_residual_w_m2"] < 1e-11
    assert len(out["final_states"]) == 4


def test_cli_plot_bifurcation(
    repo_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv"
    out_png = tmp_path / "water_low_bifurcation.png"
    rc = main(["plot", "--csv", str(csv_path), "--output", str(out_png), "--dpi", "100"])
    assert rc == 0
    assert out_png.is_file()
    assert "Wrote bifurcation trajectory plot" in capsys.readouterr().out
