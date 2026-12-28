"""End-to-end tests for the ``coruscant`` CLI subcommands."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from coruscant_atmos import __version__
from coruscant_atmos.cli import main


def test_cli_summarize_json_and_table(repo_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    csv_path = repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv"
    rc = main(["summarize", "--csv", str(csv_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scenario_count"] == 78
    assert payload["habitable_heated_count"] == 2
    assert len(payload["bifurcations"]) == 2

    rc_table = main(["summarize", "--csv", str(csv_path), "--only-central-and-outliers"])
    assert rc_table == 0
    out = capsys.readouterr().out
    assert "Detected bifurcations" in out
    assert "water_low" in out


def test_cli_compare_json_and_table(repo_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    v1 = repo_root / "results" / "month_budget_v1_grey" / "annual_global.csv"
    v2 = repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv"

    rc = main(["compare", "--baseline", str(v1), "--candidate", str(v2), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["matched_pairs"] > 0

    rc_table = main(
        [
            "compare",
            "--baseline",
            str(v1),
            "--candidate",
            str(v2),
            "--only-central-and-outliers",
        ]
    )
    assert rc_table == 0
    out = capsys.readouterr().out
    assert "Campaign comparison:" in out
    assert "water_low" in out


def test_cli_trajectory_json_and_table(repo_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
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

    rc_table = main(
        [
            "trajectory",
            "high_density_residential__water_low__heated",
            "--csv",
            str(csv_path),
            "--every",
            "50",
        ]
    )
    assert rc_table == 0
    assert "Trajectory: high_density_residential__water_low__heated" in capsys.readouterr().out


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


def test_cli_simulate_local_grey_and_resumable_archive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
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

    # Resumable --archive-dir run (1 day, then +1 day)
    arch_args = [
        "simulate",
        "--surface",
        "commercial",
        "--variants",
        "central",
        "--days",
        "1",
        "--nlat",
        "12",
        "--archive-dir",
        str(tmp_path),
        "--label",
        "cli_resume",
    ]
    assert main(arch_args) == 0
    day1 = json.loads(capsys.readouterr().out)
    assert day1["days_completed"] == pytest.approx(1.0)

    assert main(arch_args) == 0
    day2 = json.loads(capsys.readouterr().out)
    assert day2["days_completed"] == pytest.approx(2.0)


def test_cli_plot_bifurcation(
    repo_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv"
    out_png = tmp_path / "water_low_bifurcation.png"
    rc = main(["plot", "--csv", str(csv_path), "--output", str(out_png), "--dpi", "100"])
    assert rc == 0
    assert out_png.is_file()
    assert "Wrote bifurcation trajectory plot" in capsys.readouterr().out


def test_cli_error_handling_and_module_entrypoint(
    repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "trajectory",
            "does_not_exist",
            "--csv",
            str(repo_root / "results" / "physics_v2_rrtmg" / "annual_global.csv"),
        ]
    )
    assert rc == 1
    assert "coruscant: error:" in capsys.readouterr().err

    assert main(["trajectory", "commercial__central__heated", "--every", "0"]) == 1
    assert "positive integer" in capsys.readouterr().err

    assert main(["simulate", "--days", "0"]) == 1
    assert "positive integer" in capsys.readouterr().err

    # Verify `python -m coruscant_atmos --version` and wrapper script invocation
    proc = subprocess.run(
        [sys.executable, "-m", "coruscant_atmos", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert __version__ in proc.stdout

    script_proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "compare_campaigns.py"),
            "--only-central-and-outliers",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert script_proc.returncode == 0
    assert "Campaign comparison:" in script_proc.stdout
