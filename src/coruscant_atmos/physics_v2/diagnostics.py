"""Read-only diagnostics, bifurcation analysis, manifest checks, and plotting for saved results."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coruscant_atmos.constants import DAY_SECONDS, FREEZING_TEMP_K
from coruscant_atmos.io_utils import read_json, safe_child, sha256_file
from coruscant_atmos.physics_v2.solver import inventories

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class AnnualRecord:
    """Single annual global-mean record from ``annual_global.csv``."""

    model_year: int
    label: str
    surface: str
    variant: str
    heated: bool
    surface_temperature_k: float
    middle_temperature_k: float
    deep_temperature_k: float
    lower_air_temperature_k: float
    upper_air_temperature_k: float
    surface_water_kg_m2: float
    surface_ice_kg_m2: float
    column_vapor_kg_m2: float
    evaporation_kg_m2_s: float
    precipitation_kg_m2_s: float
    cloud_fraction: float
    absorbed_solar_w_m2: float
    outgoing_longwave_w_m2: float
    net_external_energy_w_m2: float
    cloud_condensate_kg_m2: float | None = None
    snow_water_kg_m2: float | None = None
    surface_albedo: float | None = None

    @property
    def surface_temperature_c(self) -> float:
        """Surface temperature in degrees Celsius."""
        return self.surface_temperature_k - FREEZING_TEMP_K

    @property
    def precipitation_mm_day(self) -> float:
        """Global mean precipitation in mm/day."""
        return self.precipitation_kg_m2_s * DAY_SECONDS


@dataclass(frozen=True, slots=True)
class ScenarioSummary:
    """Window-averaged climate summary for a single scenario label."""

    label: str
    surface: str
    variant: str
    heated: bool
    window_start_year: int
    window_end_year: int
    surface_temperature_k: float
    surface_temperature_c: float
    deep_temperature_k: float
    surface_water_kg_m2: float
    surface_ice_kg_m2: float
    snow_water_kg_m2: float | None
    column_vapor_kg_m2: float
    cloud_fraction: float
    surface_albedo: float | None
    precipitation_mm_day: float
    absorbed_solar_w_m2: float
    outgoing_longwave_w_m2: float
    net_external_energy_w_m2: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to plain dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PairedWarming:
    """Heated-minus-control climate response for a matched ``(surface, variant)`` pair."""

    surface: str
    variant: str
    window_start_year: int
    window_end_year: int
    control_temp_k: float
    heated_temp_k: float
    warming_k: float
    precipitation_change_mm_day: float
    albedo_change: float | None
    is_habitable_heated: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize paired response to plain dictionary."""
        return asdict(self)


def parse_scenario_label(label: str) -> tuple[str, str, bool]:
    """Parse ``'{surface}__{variant}__{heated|control}'`` into typed components."""
    parts = label.split("__")
    if len(parts) != 3 or parts[2] not in ("heated", "control"):
        raise ValueError(f"Unrecognized scenario label format: {label!r}")
    return parts[0], parts[1], parts[2] == "heated"


def load_annual_csv(path: Path | str) -> list[AnnualRecord]:
    """Load an ``annual_global.csv`` file (Physics V2 or V1 Grey) into typed records."""
    records: list[AnnualRecord] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            surface, variant, heated = parse_scenario_label(row["label"])
            records.append(
                AnnualRecord(
                    model_year=round(float(row["model_year"])),
                    label=row["label"],
                    surface=surface,
                    variant=variant,
                    heated=heated,
                    surface_temperature_k=float(row["surface_temperature"]),
                    middle_temperature_k=float(row["middle_temperature"]),
                    deep_temperature_k=float(row["deep_temperature"]),
                    lower_air_temperature_k=float(row["lower_air_temperature"]),
                    upper_air_temperature_k=float(row["upper_air_temperature"]),
                    surface_water_kg_m2=float(row["surface_water"]),
                    surface_ice_kg_m2=float(row["surface_ice"]),
                    column_vapor_kg_m2=float(row["column_vapor"]),
                    evaporation_kg_m2_s=float(row["evaporation"]),
                    precipitation_kg_m2_s=float(row["precipitation"]),
                    cloud_fraction=float(row["cloud_fraction"]),
                    absorbed_solar_w_m2=float(row["absorbed_solar"]),
                    outgoing_longwave_w_m2=float(row["outgoing_longwave"]),
                    net_external_energy_w_m2=float(row["net_external_energy"]),
                    cloud_condensate_kg_m2=(
                        float(row["cloud_condensate"]) if "cloud_condensate" in row else None
                    ),
                    snow_water_kg_m2=(float(row["snow_water"]) if "snow_water" in row else None),
                    surface_albedo=(
                        float(row["surface_albedo"]) if "surface_albedo" in row else None
                    ),
                )
            )
    return records


def summarize_window(
    records: list[AnnualRecord],
    *,
    start_year: int = 91,
    end_year: int = 100,
) -> dict[str, ScenarioSummary]:
    """Compute window-averaged climate summaries keyed by scenario label."""
    grouped: dict[str, list[AnnualRecord]] = defaultdict(list)
    for rec in records:
        if start_year <= rec.model_year <= end_year:
            grouped[rec.label].append(rec)
    if not grouped:
        raise ValueError(f"No annual records found in window [{start_year}, {end_year}]")

    def _mean(values: list[float]) -> float:
        return sum(values) / len(values)

    def _opt_mean(values: list[float | None]) -> float | None:
        present = [v for v in values if v is not None]
        return None if not present else sum(present) / len(present)

    summaries: dict[str, ScenarioSummary] = {}
    for label, group in sorted(grouped.items()):
        first = group[0]
        ts_k = _mean([r.surface_temperature_k for r in group])
        summaries[label] = ScenarioSummary(
            label=label,
            surface=first.surface,
            variant=first.variant,
            heated=first.heated,
            window_start_year=start_year,
            window_end_year=end_year,
            surface_temperature_k=ts_k,
            surface_temperature_c=ts_k - FREEZING_TEMP_K,
            deep_temperature_k=_mean([r.deep_temperature_k for r in group]),
            surface_water_kg_m2=_mean([r.surface_water_kg_m2 for r in group]),
            surface_ice_kg_m2=_mean([r.surface_ice_kg_m2 for r in group]),
            snow_water_kg_m2=_opt_mean([r.snow_water_kg_m2 for r in group]),
            column_vapor_kg_m2=_mean([r.column_vapor_kg_m2 for r in group]),
            cloud_fraction=_mean([r.cloud_fraction for r in group]),
            surface_albedo=_opt_mean([r.surface_albedo for r in group]),
            precipitation_mm_day=_mean([r.precipitation_mm_day for r in group]),
            absorbed_solar_w_m2=_mean([r.absorbed_solar_w_m2 for r in group]),
            outgoing_longwave_w_m2=_mean([r.outgoing_longwave_w_m2 for r in group]),
            net_external_energy_w_m2=_mean([r.net_external_energy_w_m2 for r in group]),
        )
    return summaries


def compute_paired_warming(
    summaries: dict[str, ScenarioSummary],
    *,
    habitable_threshold_k: float = FREEZING_TEMP_K,
) -> list[PairedWarming]:
    """Compute matched heated-minus-control responses from window summaries."""
    by_key: dict[tuple[str, str], dict[bool, ScenarioSummary]] = defaultdict(dict)
    for summary in summaries.values():
        by_key[(summary.surface, summary.variant)][summary.heated] = summary

    pairs: list[PairedWarming] = []
    for (surface, variant), pair in sorted(by_key.items()):
        if False not in pair or True not in pair:
            raise ValueError(f"Missing control or heated member for ({surface}, {variant})")
        ctrl = pair[False]
        heat = pair[True]
        alb_diff = (
            None
            if ctrl.surface_albedo is None or heat.surface_albedo is None
            else heat.surface_albedo - ctrl.surface_albedo
        )
        pairs.append(
            PairedWarming(
                surface=surface,
                variant=variant,
                window_start_year=ctrl.window_start_year,
                window_end_year=ctrl.window_end_year,
                control_temp_k=ctrl.surface_temperature_k,
                heated_temp_k=heat.surface_temperature_k,
                warming_k=heat.surface_temperature_k - ctrl.surface_temperature_k,
                precipitation_change_mm_day=heat.precipitation_mm_day - ctrl.precipitation_mm_day,
                albedo_change=alb_diff,
                is_habitable_heated=heat.surface_temperature_k >= habitable_threshold_k,
            )
        )
    return pairs


def detect_bifurcations(
    pairs: list[PairedWarming], *, anomaly_threshold_k: float = 20.0
) -> list[PairedWarming]:
    """Identify variants whose heated-minus-control warming jumps >= *anomaly_threshold_k* vs central."""
    central_warming = {p.surface: p.warming_k for p in pairs if p.variant == "central"}
    outliers: list[PairedWarming] = []
    for pair in pairs:
        baseline = central_warming.get(pair.surface)
        if baseline is not None and abs(pair.warming_k - baseline) >= anomaly_threshold_k:
            outliers.append(pair)
    return outliers


@dataclass(frozen=True, slots=True)
class CampaignComparison:
    """Matched paired-response shift between two simulation campaigns (candidate minus baseline)."""

    surface: str
    variant: str
    window_start_year: int
    window_end_year: int
    baseline_control_temp_k: float
    candidate_control_temp_k: float
    baseline_heated_temp_k: float
    candidate_heated_temp_k: float
    baseline_warming_k: float
    candidate_warming_k: float

    @property
    def control_delta_k(self) -> float:
        """Candidate minus baseline control surface temperature (K)."""
        return self.candidate_control_temp_k - self.baseline_control_temp_k

    @property
    def heated_delta_k(self) -> float:
        """Candidate minus baseline heated surface temperature (K)."""
        return self.candidate_heated_temp_k - self.baseline_heated_temp_k

    @property
    def warming_delta_k(self) -> float:
        """Candidate minus baseline waste-heat warming response (K)."""
        return self.candidate_warming_k - self.baseline_warming_k

    def to_dict(self) -> dict[str, Any]:
        """Serialize comparison metrics to plain dictionary."""
        data = asdict(self)
        data["control_delta_k"] = self.control_delta_k
        data["heated_delta_k"] = self.heated_delta_k
        data["warming_delta_k"] = self.warming_delta_k
        return data


def compare_campaigns(
    baseline_records: list[AnnualRecord],
    candidate_records: list[AnnualRecord],
    *,
    start_year: int = 91,
    end_year: int = 100,
) -> list[CampaignComparison]:
    """Compare matched ``(surface, variant)`` pairs across two campaigns over a year window."""
    base_pairs = {
        (p.surface, p.variant): p
        for p in compute_paired_warming(
            summarize_window(baseline_records, start_year=start_year, end_year=end_year)
        )
    }
    cand_pairs = {
        (p.surface, p.variant): p
        for p in compute_paired_warming(
            summarize_window(candidate_records, start_year=start_year, end_year=end_year)
        )
    }
    shared = sorted(set(base_pairs) & set(cand_pairs))
    if not shared:
        raise ValueError("No matching (surface, variant) pairs found between the two campaigns")
    return [
        CampaignComparison(
            surface=surface,
            variant=variant,
            window_start_year=start_year,
            window_end_year=end_year,
            baseline_control_temp_k=base_pairs[(surface, variant)].control_temp_k,
            candidate_control_temp_k=cand_pairs[(surface, variant)].control_temp_k,
            baseline_heated_temp_k=base_pairs[(surface, variant)].heated_temp_k,
            candidate_heated_temp_k=cand_pairs[(surface, variant)].heated_temp_k,
            baseline_warming_k=base_pairs[(surface, variant)].warming_k,
            candidate_warming_k=cand_pairs[(surface, variant)].warming_k,
        )
        for surface, variant in shared
    ]


def scenario_trajectory(records: list[AnnualRecord], label: str) -> list[AnnualRecord]:
    """Extract a year-sorted trajectory for a specific scenario *label*."""
    traj = sorted((r for r in records if r.label == label), key=lambda r: r.model_year)
    if not traj:
        raise KeyError(f"Scenario label not found: {label!r}")
    return traj


def checkpoint_residuals(
    arrays: Mapping[str, FloatArray],
    seconds: float,
    config: Mapping[str, Any],
) -> dict[str, FloatArray]:
    """Compute cumulative energy and total-water residuals for a saved checkpoint."""
    inv = inventories(arrays["state"])
    energy = (inv["energy"] - arrays["baseline_energy"]) - (
        inv["external"] - arrays["baseline_external"]
    )
    water = inv["water"] - arrays["baseline_water"]
    return {
        "energy_residual_j_m2": energy,
        "energy_residual_w_m2": energy / seconds if seconds else np.full_like(energy, np.nan),
        "energy_gate_fraction": np.abs(energy) / (1.0 + config["energy_tolerance_w_m2"] * seconds),
        "water_error_kg_m2": water,
        "water_gate_fraction": np.abs(water)
        / (config["water_tolerance"] * np.maximum(arrays["baseline_water"], 1.0)),
    }


def verify_report_manifest(result_dir: Path | str) -> dict[str, Any]:
    """Verify every SHA-256 entry in ``report_manifest.json`` inside *result_dir*."""
    root = Path(result_dir)
    manifest_path = root / "report_manifest.json"
    manifest: dict[str, Any] = read_json(manifest_path)
    files: dict[str, str] = manifest["files"]
    mismatches: list[str] = []
    for name, expected_hash in files.items():
        target = safe_child(root, name)
        if not target.is_file() or sha256_file(target) != expected_hash:
            mismatches.append(name)
    if mismatches:
        raise OSError(f"Report manifest checksum verification failed for: {', '.join(mismatches)}")
    return {
        "result_dir": str(root),
        "signature": manifest["signature"],
        "verified_files": len(files),
        "passed": True,
    }


def plot_bifurcation_trajectories(
    records: list[AnnualRecord],
    output_path: Path | str,
    *,
    dpi: int = 160,
) -> Path:
    """Plot the ``water_low`` vs ``central`` bifurcation & spontaneous deglaciation trajectories."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    series_spec = [
        ("commercial__water_low__heated", "Commercial (60 W/m², water_low)", "#009e73", "-", 2.2),
        (
            "high_density_residential__water_low__heated",
            "High-density (40 W/m², water_low)",
            "#d55e00",
            "-",
            2.2,
        ),
        (
            "low_density_residential__water_low__heated",
            "Low-density (20 W/m², water_low)",
            "#2364aa",
            "-",
            1.8,
        ),
        (
            "commercial__central__heated",
            "Commercial (60 W/m², central 500 kg/m²)",
            "#009e73",
            "--",
            1.5,
        ),
        (
            "high_density_residential__central__heated",
            "High-density (40 W/m², central 500 kg/m²)",
            "#d55e00",
            "--",
            1.5,
        ),
        (
            "high_density_residential__water_low__control",
            "High-density control (0 W/m², water_low)",
            "#555555",
            ":",
            1.6,
        ),
    ]

    has_albedo = False
    for label, legend, color, ls, lw in series_spec:
        traj = scenario_trajectory(records, label)
        years = [r.model_year for r in traj]
        axes[0].plot(
            years, [r.surface_temperature_c for r in traj], label=legend, color=color, ls=ls, lw=lw
        )
        if traj[0].surface_albedo is not None:
            has_albedo = True
            axes[1].plot(
                years,
                [r.surface_albedo for r in traj],
                label=legend,
                color=color,
                ls=ls,
                lw=lw,
            )
        else:
            axes[1].plot(
                years,
                [r.surface_ice_kg_m2 for r in traj],
                label=legend,
                color=color,
                ls=ls,
                lw=lw,
            )
        axes[2].plot(
            years, [r.column_vapor_kg_m2 for r in traj], label=legend, color=color, ls=ls, lw=lw
        )

    axes[0].axhline(0.0, color="gray", ls="-.", lw=0.9, alpha=0.7)
    axes[0].set(
        title="Surface temperature (delayed deglaciation)",
        xlabel="Model year",
        ylabel="Temperature (°C)",
    )
    if has_albedo:
        axes[1].set(title="Planetary surface albedo", xlabel="Model year", ylabel="Albedo (1)")
    else:
        axes[1].set(title="Surface ice mass", xlabel="Model year", ylabel="Surface ice (kg/m²)")
    axes[2].set(title="Column water vapor", xlabel="Model year", ylabel="Vapor (kg/m²)")
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="best")
    fig.suptitle(
        "Ecumenopolis hydrological bifurcation: drier planet escapes Snowball",
        fontsize=12,
    )
    fig.savefig(target, dpi=dpi)
    plt.close(fig)
    return target
