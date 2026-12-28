"""Command-line interface for the Coruscant Atmospheric Model package."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from coruscant_atmos import __version__
from coruscant_atmos.clima_3d import config as clima3d_cfg
from coruscant_atmos.constants import DAY_SECONDS, FREEZING_TEMP_K
from coruscant_atmos.io_utils import read_json
from coruscant_atmos.physics_v2 import config as pv2_cfg
from coruscant_atmos.physics_v2 import diagnostics as pv2_diag
from coruscant_atmos.physics_v2.radiation import GreyRadiation, RadiationBackend, SpectralRadiation
from coruscant_atmos.physics_v2.runner import run_local_experiment
from coruscant_atmos.physics_v2.solver import (
    build_parameters,
    initial_state,
    integrate_days,
    inventories,
    temperatures,
    verify_chunk,
)


def _cmd_summarize(args: argparse.Namespace) -> int:
    records = pv2_diag.load_annual_csv(args.csv)
    summaries = pv2_diag.summarize_window(
        records, start_year=args.start_year, end_year=args.end_year
    )
    pairs = pv2_diag.compute_paired_warming(summaries)
    bifurcations = pv2_diag.detect_bifurcations(pairs, anomaly_threshold_k=args.anomaly_k)

    if args.json:
        payload = {
            "csv": str(args.csv),
            "window": [args.start_year, args.end_year],
            "scenario_count": len(summaries),
            "habitable_heated_count": sum(1 for p in pairs if p.is_habitable_heated),
            "bifurcations": [b.to_dict() for b in bifurcations],
            "pairs": [p.to_dict() for p in pairs],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"Summary for {args.csv} (years {args.start_year}-{args.end_year}, "
        f"{len(summaries)} scenarios)"
    )
    print("-" * 92)
    print(
        f"{'Surface':25s} {'Variant':23s} {'Ctrl(K)':>8s} {'Heat(K)':>8s} "
        f"{'dT(K)':>8s} {'Habitable':>10s}"
    )
    print("-" * 92)
    for pair in pairs:
        if (
            args.only_central_and_outliers
            and pair.variant != "central"
            and pair not in bifurcations
        ):
            continue
        hab = "YES" if pair.is_habitable_heated else "no"
        print(
            f"{pair.surface:25s} {pair.variant:23s} {pair.control_temp_k:8.2f} "
            f"{pair.heated_temp_k:8.2f} {pair.warming_k:+8.2f} {hab:>10s}"
        )
    if bifurcations:
        print(f"\nDetected bifurcations (|dT - central| >= {args.anomaly_k:.1f} K):")
        for b in bifurcations:
            print(
                f"  * {b.surface} / {b.variant}: heated={b.heated_temp_k:.2f} K "
                f"({b.heated_temp_k - FREEZING_TEMP_K:+.2f} C), dT={b.warming_k:+.2f} K"
            )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline_records = pv2_diag.load_annual_csv(args.baseline)
    candidate_records = pv2_diag.load_annual_csv(args.candidate)
    comparisons = pv2_diag.compare_campaigns(
        baseline_records,
        candidate_records,
        start_year=args.start_year,
        end_year=args.end_year,
    )

    if args.json:
        payload = {
            "baseline": str(args.baseline),
            "candidate": str(args.candidate),
            "window": [args.start_year, args.end_year],
            "matched_pairs": len(comparisons),
            "comparisons": [c.to_dict() for c in comparisons],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"Campaign comparison: {args.candidate} minus {args.baseline} "
        f"(years {args.start_year}-{args.end_year}, {len(comparisons)} matched pairs)"
    )
    print("-" * 102)
    print(
        f"{'Surface':25s} {'Variant':18s} {'BaseHeat':>9s} {'CandHeat':>9s} "
        f"{'dHeat(K)':>9s} {'Base_dT':>9s} {'Cand_dT':>9s}"
    )
    print("-" * 102)
    for row in comparisons:
        if (
            args.only_central_and_outliers
            and row.variant != "central"
            and abs(row.heated_delta_k) < 20.0
        ):
            continue
        print(
            f"{row.surface:25s} {row.variant:18s} {row.baseline_heated_temp_k:9.2f} "
            f"{row.candidate_heated_temp_k:9.2f} {row.heated_delta_k:+9.2f} "
            f"{row.baseline_warming_k:+9.2f} {row.candidate_warming_k:+9.2f}"
        )
    return 0


def _cmd_trajectory(args: argparse.Namespace) -> int:
    if args.every < 1:
        raise ValueError("--every must be a positive integer")
    records = pv2_diag.load_annual_csv(args.csv)
    traj = pv2_diag.scenario_trajectory(records, args.label)
    selected = [
        r
        for r in traj
        if r.model_year == 1
        or r.model_year == traj[-1].model_year
        or r.model_year % args.every == 0
    ]

    if args.json:
        print(
            json.dumps(
                [
                    {
                        "model_year": r.model_year,
                        "surface_temperature_k": r.surface_temperature_k,
                        "surface_temperature_c": r.surface_temperature_c,
                        "surface_albedo": r.surface_albedo,
                        "surface_ice_kg_m2": r.surface_ice_kg_m2,
                        "snow_water_kg_m2": r.snow_water_kg_m2,
                        "column_vapor_kg_m2": r.column_vapor_kg_m2,
                        "absorbed_solar_w_m2": r.absorbed_solar_w_m2,
                        "outgoing_longwave_w_m2": r.outgoing_longwave_w_m2,
                        "net_external_energy_w_m2": r.net_external_energy_w_m2,
                    }
                    for r in selected
                ],
                indent=2,
            )
        )
        return 0

    print(f"Trajectory: {args.label} ({len(traj)} years)")
    print(
        f"{'Yr':>4s} {'Ts(K)':>8s} {'Ts(C)':>8s} {'Alb':>7s} {'Ice':>7s} "
        f"{'Snow':>7s} {'Vapor':>7s} {'ASR':>7s} {'OLR':>7s} {'Net':>8s}"
    )
    for r in selected:
        alb = f"{r.surface_albedo:7.3f}" if r.surface_albedo is not None else "    n/a"
        snow = f"{r.snow_water_kg_m2:7.1f}" if r.snow_water_kg_m2 is not None else "    n/a"
        print(
            f"{r.model_year:4d} {r.surface_temperature_k:8.2f} {r.surface_temperature_c:+8.2f} "
            f"{alb} {r.surface_ice_kg_m2:7.1f} {snow} {r.column_vapor_kg_m2:7.3f} "
            f"{r.absorbed_solar_w_m2:7.1f} {r.outgoing_longwave_w_m2:7.1f} "
            f"{r.net_external_energy_w_m2:+8.3f}"
        )
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    records = pv2_diag.load_annual_csv(args.csv)
    out = pv2_diag.plot_bifurcation_trajectories(records, args.output, dpi=args.dpi)
    print(f"Wrote bifurcation trajectory plot: {out}")
    return 0


def _cmd_validate_config(args: argparse.Namespace) -> int:
    result: dict[str, Any]
    if args.model == "physics-v2":
        cfg: Any = read_json(args.config) if args.config else pv2_cfg.production_config()
        pv2_cfg.validate_config(cfg)
        members = pv2_cfg.expand_members(cfg)
        result = {
            "model": cfg["model"],
            "valid": True,
            "nlat": cfg["nlat"],
            "dt_seconds": cfg["dt"],
            "radiation_levels": cfg["radiation_levels"],
            "years": cfg["years"],
            "scenario_count": len(members),
            "effective_canyon_albedos": {
                name: round(surf.effective_canyon_albedo, 4)
                for name, surf in pv2_cfg.SURFACES.items()
            },
        }
    else:
        cfg = (
            read_json(args.config)
            if args.config
            else clima3d_cfg.notebook_config(profile=args.profile)
        )
        clima3d_cfg.validate_config(cfg)
        result = {
            "model": cfg["schema"],
            "valid": True,
            "fingerprint": clima3d_cfg.fingerprint(cfg),
            "planning_estimate": clima3d_cfg.planning_estimate(cfg),
        }
    print(json.dumps(result, indent=2))
    return 0


def _cmd_verify_results(args: argparse.Namespace) -> int:
    reports: list[dict[str, Any]] = []
    for raw_dir in args.dirs:
        result_dir = Path(raw_dir)
        manifest_status = pv2_diag.verify_report_manifest(result_dir)
        prov_path = result_dir / "provenance.json"
        if prov_path.is_file():
            prov = read_json(prov_path)
            manifest_status["model_years"] = prov.get("model_years")
            manifest_status["scenarios"] = prov.get("scenarios")
            manifest_status["max_cumulative_energy_gate_fraction"] = prov.get(
                "max_cumulative_energy_gate_fraction"
            )
            manifest_status["max_water_gate_fraction"] = prov.get("max_water_gate_fraction")
        reports.append(manifest_status)
    print(json.dumps(reports, indent=2))
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    if args.days < 1:
        raise ValueError("--days must be a positive integer")
    cfg = pv2_cfg.default_config(
        years=1,
        nlat=args.nlat,
        dt=args.dt,
        surfaces=[args.surface],
        variants=list(args.variants),
    )
    pv2_cfg.validate_config(cfg)
    rad: RadiationBackend = (
        SpectralRadiation(cfg) if args.radiation == "rrtmg" else GreyRadiation(cfg)
    )

    members = pv2_cfg.expand_members(cfg)
    params = build_parameters(cfg)

    if args.archive_dir is not None:
        archive = run_local_experiment(
            args.archive_dir,
            args.label,
            cfg,
            rad,
            max_days=args.days,
            allow_fixtures=(args.radiation == "grey"),
        )
        loaded = archive.load()
        assert loaded is not None
        record, arrays = loaded
        after = arrays["state"]
        checks = dict(record.get("checks", {}))
        (ts, _, td, tl, tu), _, ice = temperatures(after, params)
        summary: dict[str, Any] = {
            "radiation_backend": args.radiation,
            "archive_case": str(archive.root),
            "committed_step": int(record["step"]),
            "days_completed": int(record["step"]) * cfg["dt"] / DAY_SECONDS,
            "nlat": args.nlat,
            "dt_seconds": args.dt,
            "conservation": checks,
            "final_states": [
                {
                    "label": member.label,
                    "surface_temp_k": float(ts[idx].mean()),
                    "deep_temp_k": float(td[idx].mean()),
                    "lower_air_temp_k": float(tl[idx].mean()),
                    "upper_air_temp_k": float(tu[idx].mean()),
                    "surface_ice_kg_m2": float(ice[idx].mean()),
                }
                for idx, member in enumerate(members)
            ],
        }
        print(json.dumps(summary, indent=2))
        return 0

    state = initial_state(cfg)
    baseline = inventories(state)
    after, _, bad, _, _, _ = integrate_days(state, 0, cfg, rad, days=args.days)
    duration = args.days * DAY_SECONDS
    audit = verify_chunk(state, after, bad, cfg, baseline, duration, duration)
    (ts, _, td, tl, tu), _, ice = temperatures(after, params)

    summary = {
        "radiation_backend": args.radiation,
        "days_integrated": args.days,
        "nlat": args.nlat,
        "dt_seconds": args.dt,
        "conservation": audit.to_dict(),
        "final_states": [
            {
                "label": member.label,
                "surface_temp_k": float(ts[idx].mean()),
                "deep_temp_k": float(td[idx].mean()),
                "lower_air_temp_k": float(tl[idx].mean()),
                "upper_air_temp_k": float(tu[idx].mean()),
                "surface_ice_kg_m2": float(ice[idx].mean()),
            }
            for idx, member in enumerate(members)
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``coruscant`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="coruscant",
        description="Coruscant Atmospheric Model — ecumenopolis climate simulation & analysis CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--traceback",
        action="store_true",
        help="Show full Python tracebacks on command errors.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sum = sub.add_parser("summarize", help="Summarize annual_global.csv and detect bifurcations.")
    p_sum.add_argument(
        "--csv",
        type=Path,
        default=Path("results/physics_v2_rrtmg/annual_global.csv"),
        help="Path to annual_global.csv",
    )
    p_sum.add_argument("--start-year", type=int, default=91)
    p_sum.add_argument("--end-year", type=int, default=100)
    p_sum.add_argument("--anomaly-k", type=float, default=20.0)
    p_sum.add_argument(
        "--only-central-and-outliers",
        action="store_true",
        help="Only display central scenarios and detected bifurcation outliers.",
    )
    p_sum.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_sum.set_defaults(func=_cmd_summarize)

    p_cmp = sub.add_parser(
        "compare",
        help="Compare two annual_global.csv campaigns (defaults to V1 Grey vs V2 RRTMG).",
    )
    p_cmp.add_argument(
        "--baseline",
        type=Path,
        default=Path("results/month_budget_v1_grey/annual_global.csv"),
        help="Path to baseline annual_global.csv",
    )
    p_cmp.add_argument(
        "--candidate",
        type=Path,
        default=Path("results/physics_v2_rrtmg/annual_global.csv"),
        help="Path to candidate annual_global.csv",
    )
    p_cmp.add_argument("--start-year", type=int, default=91)
    p_cmp.add_argument("--end-year", type=int, default=100)
    p_cmp.add_argument(
        "--only-central-and-outliers",
        action="store_true",
        help="Only display central scenarios and pairs with >= 20 K heated shift.",
    )
    p_cmp.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_cmp.set_defaults(func=_cmd_compare)

    p_traj = sub.add_parser(
        "trajectory", help="Print year-by-year trajectory for a scenario label."
    )
    p_traj.add_argument(
        "label",
        help="Scenario label, e.g. high_density_residential__water_low__heated",
    )
    p_traj.add_argument(
        "--csv",
        type=Path,
        default=Path("results/physics_v2_rrtmg/annual_global.csv"),
    )
    p_traj.add_argument("--every", type=int, default=5, help="Print every Nth model year.")
    p_traj.add_argument("--json", action="store_true")
    p_traj.set_defaults(func=_cmd_trajectory)

    p_plot = sub.add_parser(
        "plot", help="Generate the water_low vs central bifurcation trajectory figure."
    )
    p_plot.add_argument(
        "--csv",
        type=Path,
        default=Path("results/physics_v2_rrtmg/annual_global.csv"),
    )
    p_plot.add_argument(
        "--output",
        type=Path,
        default=Path("results/physics_v2_rrtmg/water_low_bifurcation.png"),
    )
    p_plot.add_argument("--dpi", type=int, default=160)
    p_plot.set_defaults(func=_cmd_plot)

    p_val = sub.add_parser(
        "validate-config", help="Validate a Physics V2 or 3D ClimaAtmos configuration."
    )
    p_val.add_argument("--model", choices=("physics-v2", "clima-3d"), default="physics-v2")
    p_val.add_argument(
        "--profile", choices=("smoke", "pilot", "colab", "climate", "fine"), default="colab"
    )
    p_val.add_argument("--config", type=Path, default=None, help="Optional JSON config file.")
    p_val.set_defaults(func=_cmd_validate_config)

    p_ver = sub.add_parser(
        "verify-results", help="Verify SHA-256 report manifests in saved result directories."
    )
    p_ver.add_argument(
        "dirs",
        nargs="*",
        default=["results/physics_v2_rrtmg", "results/month_budget_v1_grey"],
        help="One or more result directories containing report_manifest.json.",
    )
    p_ver.set_defaults(func=_cmd_verify_results)

    p_sim = sub.add_parser("simulate", help="Run a conservation-verified local NumPy simulation.")
    p_sim.add_argument(
        "--surface",
        choices=tuple(pv2_cfg.SURFACES),
        default="high_density_residential",
    )
    p_sim.add_argument(
        "--variants",
        nargs="+",
        default=["central", "water_low"],
        choices=tuple(pv2_cfg.VARIANTS),
    )
    p_sim.add_argument("--days", type=int, default=5)
    p_sim.add_argument("--nlat", type=int, default=24)
    p_sim.add_argument("--dt", type=int, default=900)
    p_sim.add_argument("--radiation", choices=("grey", "rrtmg"), default="grey")
    p_sim.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Optional directory to persist/resume checksummed daily checkpoints.",
    )
    p_sim.add_argument(
        "--label",
        default="local_sim",
        help="Case label used when --archive-dir is supplied.",
    )
    p_sim.set_defaults(func=_cmd_simulate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``coruscant`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    func = args.func
    try:
        return int(func(args))
    except (FileNotFoundError, KeyError, OSError, RuntimeError, ValueError) as exc:
        if args.traceback:
            raise
        print(f"coruscant: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
