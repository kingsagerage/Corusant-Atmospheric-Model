"""Typed 3D ClimaAtmos UrbanPlanet configuration, validation, fingerprinting, and resource estimates."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, TypedDict, cast

from coruscant_atmos.constants import DAY_SECONDS

MODEL_COMMIT: str = "352fe9846d309c55ff3183f2fab76a3df2a8c62c"
JULIA_VERSION: str = "1.11.8"
LINUX_JULIA_SHA256: str = "26ad9031b0c9857cde8c89aced86990d1842a551940bfb275e8372108e57cc50"


class PlanetConfig(TypedDict):
    """Planetary geometry, orbit, and initial atmosphere parameters."""

    radius_m: float
    gravity_m_s2: float
    rotation_seconds: float
    year_days: float
    obliquity_degrees: float
    eccentricity: float
    solar_constant_w_m2: float
    pressure_pa: float
    co2_ppm: float
    initial_air_temperature_k: float
    initial_upper_temperature_k: float
    initial_specific_humidity: float


class UrbanConfig(TypedDict):
    """Urban canopy thermal, radiative, and hydrological parameters."""

    name: str
    material_albedo: float
    roof_fraction: float
    building_height_m: float
    canyon_width_m: float
    capacity_skin: float
    capacity_middle: float
    capacity_deep: float
    conductance_skin: float
    conductance_deep: float
    waste_heat: float
    evaporation_efficiency: float
    initial_temperature: float
    initial_water_kg_m2: float
    water_scale_kg_m2: float
    roughness_height_fraction: float
    roughness_scalar_m: float
    ice_albedo: float
    ice_cover_scale_kg_m2: float
    longwave_emissivity: float


class NumericsConfig(TypedDict):
    """3D spectral-element grid and timestepping settings."""

    h_elem: int
    levels: int
    dt_seconds: int
    radiation_seconds: int
    top_m: float
    bottom_layer_m: float
    precision: str


class RunConfig(TypedDict, total=False):
    """Execution cadence, session budget, and optional resume state."""

    years: float
    segment_seconds: int
    session_hours: float
    require_gpu: bool
    start_seconds: int
    wait_for_archive: bool
    restart_file: str
    baseline: dict[str, Any]


class OutputConfig(TypedDict):
    """Remapped diagnostic grid and volume snapshot interval."""

    nlon: int
    nlat: int
    volume_snapshot_days: int


class ChecksConfig(TypedDict):
    """Conservation tolerances enforced on every 3D segment."""

    water_relative_tolerance: float
    dry_air_relative_tolerance: float
    dry_water_absolute_tolerance_kg_m2: float
    energy_tolerance_w_m2: float


class Clima3DConfig(TypedDict):
    """Top-level configuration schema for 3D ClimaAtmos UrbanPlanet runs."""

    schema: str
    model_commit: str
    member: int
    planet: PlanetConfig
    urban: UrbanConfig
    numerics: NumericsConfig
    run: RunConfig
    output: OutputConfig
    checks: ChecksConfig


SURFACES: dict[str, dict[str, float]] = {
    "low_density_residential": {
        "material_albedo": 0.20,
        "roof_fraction": 0.35,
        "building_height_m": 12.0,
        "canyon_width_m": 24.0,
        "capacity_skin": 600_000.0,
        "capacity_middle": 2_000_000.0,
        "capacity_deep": 6_000_000.0,
        "conductance_skin": 4.0,
        "conductance_deep": 0.5,
        "waste_heat": 20.0,
        "evaporation_efficiency": 0.30,
    },
    "high_density_residential": {
        "material_albedo": 0.18,
        "roof_fraction": 0.50,
        "building_height_m": 30.0,
        "canyon_width_m": 20.0,
        "capacity_skin": 900_000.0,
        "capacity_middle": 3_000_000.0,
        "capacity_deep": 9_000_000.0,
        "conductance_skin": 5.0,
        "conductance_deep": 0.5,
        "waste_heat": 40.0,
        "evaporation_efficiency": 0.20,
    },
    "commercial": {
        "material_albedo": 0.22,
        "roof_fraction": 0.65,
        "building_height_m": 50.0,
        "canyon_width_m": 25.0,
        "capacity_skin": 1_200_000.0,
        "capacity_middle": 4_000_000.0,
        "capacity_deep": 12_000_000.0,
        "conductance_skin": 6.0,
        "conductance_deep": 0.5,
        "waste_heat": 60.0,
        "evaporation_efficiency": 0.10,
    },
}

PROFILES: dict[str, dict[str, Any]] = {
    "smoke": {
        "h_elem": 1,
        "levels": 12,
        "dt_seconds": 20,
        "radiation_seconds": 60,
        "top_m": 40_000.0,
        "bottom_layer_m": 200.0,
    },
    "pilot": {
        "h_elem": 6,
        "levels": 31,
        "dt_seconds": 120,
        "radiation_seconds": 600,
        "top_m": 50_000.0,
        "bottom_layer_m": 150.0,
    },
    "climate": {
        "h_elem": 30,
        "levels": 63,
        "dt_seconds": 60,
        "radiation_seconds": 600,
        "top_m": 55_000.0,
        "bottom_layer_m": 100.0,
    },
    "fine": {
        "h_elem": 60,
        "levels": 80,
        "dt_seconds": 30,
        "radiation_seconds": 300,
        "top_m": 55_000.0,
        "bottom_layer_m": 75.0,
    },
}


def default_config(
    surface: str = "high_density_residential",
    profile: str = "climate",
    member: int = 0,
) -> Clima3DConfig:
    """Create a validated default 3D ClimaAtmos UrbanPlanet configuration."""
    urban_raw: dict[str, Any] = deepcopy(SURFACES[surface])
    urban_raw.update(
        name=surface,
        initial_temperature=295.0,
        initial_water_kg_m2=500.0,
        water_scale_kg_m2=150.0,
        roughness_height_fraction=0.05,
        roughness_scalar_m=0.02,
        ice_albedo=0.55,
        ice_cover_scale_kg_m2=10.0,
        longwave_emissivity=0.95,
    )
    numerics_raw: dict[str, Any] = {**deepcopy(PROFILES[profile]), "precision": "float64"}
    return {
        "schema": "coruscant-clima-v2",
        "model_commit": MODEL_COMMIT,
        "member": member,
        "planet": {
            "radius_m": 6_371_000.0,
            "gravity_m_s2": 9.81,
            "rotation_seconds": 86_164.0,
            "year_days": 360.0,
            "obliquity_degrees": 23.44,
            "eccentricity": 0.0,
            "solar_constant_w_m2": 1361.0,
            "pressure_pa": 100_000.0,
            "co2_ppm": 400.0,
            "initial_air_temperature_k": 280.0,
            "initial_upper_temperature_k": 210.0,
            "initial_specific_humidity": 2e-6,
        },
        "urban": cast(UrbanConfig, urban_raw),
        "numerics": cast(NumericsConfig, numerics_raw),
        "run": {
            "years": 100,
            "segment_seconds": DAY_SECONDS,
            "session_hours": 3.0,
            "require_gpu": True,
            "start_seconds": 0,
            "wait_for_archive": True,
        },
        "output": {"nlon": 144, "nlat": 72, "volume_snapshot_days": 30},
        "checks": {
            "water_relative_tolerance": 1e-7,
            "dry_air_relative_tolerance": 1e-7,
            "dry_water_absolute_tolerance_kg_m2": 1e-12,
            "energy_tolerance_w_m2": 0.1,
        },
    }


def notebook_config(
    surface: str = "high_density_residential",
    profile: str = "colab",
    member: int = 0,
) -> Clima3DConfig:
    """Create a 3D notebook configuration, supporting the 63-layer ~256 km ``colab`` profile."""
    cfg = default_config(
        surface=surface,
        profile="climate" if profile == "colab" else profile,
        member=member,
    )
    if profile == "colab":
        cfg["numerics"]["h_elem"] = 12
    return validate_config(cfg)


def validate_config(config: Mapping[str, Any]) -> Clima3DConfig:
    """Validate physical, numerical, calendar, and boundary-layer bounds for 3D ClimaAtmos."""

    def _positive(val: Any, label: str) -> None:
        if not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"{label} must be finite and positive")

    p, n, u, r = config["planet"], config["numerics"], config["urban"], config["run"]
    if config["model_commit"] != MODEL_COMMIT:
        raise ValueError("Unsupported model source revision")
    for k in (
        "radius_m",
        "gravity_m_s2",
        "rotation_seconds",
        "year_days",
        "solar_constant_w_m2",
        "pressure_pa",
        "co2_ppm",
    ):
        _positive(p[k], k)
    if not 0 <= p["eccentricity"] < 0.5:
        raise ValueError("Eccentricity outside reviewed range [0, 0.5)")
    if not 0 <= p["obliquity_degrees"] <= 90:
        raise ValueError("Obliquity outside [0, 90]")
    for k in ("initial_air_temperature_k", "initial_upper_temperature_k"):
        if not 150 <= p[k] <= 330:
            raise ValueError(f"{k} outside reviewed range [150, 330]")
    if not 0 <= p["initial_specific_humidity"] <= 0.01:
        raise ValueError("Invalid initial humidity")

    for k in ("h_elem", "levels", "dt_seconds", "radiation_seconds"):
        if type(n[k]) is not int or n[k] < 1:
            raise ValueError(f"{k} must be a positive integer")
    if n["levels"] < 10 or n["h_elem"] > 240:
        raise ValueError("Grid outside configured review limits")
    _positive(n["top_m"], "top_m")
    _positive(n["bottom_layer_m"], "bottom_layer_m")
    if n["top_m"] <= n["levels"] * n["bottom_layer_m"]:
        raise ValueError("Model top must exceed levels * bottom-layer thickness")
    if n["precision"] != "float64":
        raise ValueError("This century workflow requires float64")
    if n["radiation_seconds"] % n["dt_seconds"]:
        raise ValueError("Radiation cadence must be divisible by dt")

    for k in (
        "capacity_skin",
        "capacity_middle",
        "capacity_deep",
        "conductance_skin",
        "conductance_deep",
        "water_scale_kg_m2",
        "building_height_m",
        "canyon_width_m",
        "roughness_scalar_m",
        "ice_cover_scale_kg_m2",
    ):
        _positive(u[k], k)
    for k in ("material_albedo", "roof_fraction", "evaporation_efficiency", "ice_albedo"):
        if not 0 <= u[k] < 1:
            raise ValueError(f"{k} must be in [0, 1)")
    if not 0 < u["longwave_emissivity"] <= 1:
        raise ValueError("Emissivity must be in (0, 1]")
    for k in ("waste_heat", "initial_water_kg_m2"):
        if not math.isfinite(u[k]) or u[k] < 0:
            raise ValueError(f"{k} must be finite and nonnegative")
    if not 150 <= u["initial_temperature"] <= 350:
        raise ValueError("Initial surface temperature outside range [150, 350]")
    _positive(u["roughness_height_fraction"], "roughness_height_fraction")
    if n["bottom_layer_m"] / 2.0 <= 10.0 * u["building_height_m"] * u["roughness_height_fraction"]:
        raise ValueError("Lowest air level too close to roughness length")

    for k in ("years", "session_hours"):
        _positive(r[k], k)
    if type(r["segment_seconds"]) is not int or r["segment_seconds"] <= 0:
        raise ValueError("Invalid segment length")
    if r["segment_seconds"] % n["radiation_seconds"]:
        raise ValueError("Segment and radiation boundaries must align")
    duration = r["years"] * p["year_days"] * DAY_SECONDS
    if not math.isclose(duration, round(duration), rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("Duration must be whole seconds")
    if round(duration) < r["segment_seconds"]:
        raise ValueError("Duration must contain at least one segment")
    if round(duration) % r["segment_seconds"]:
        raise ValueError("Total duration must be divisible by segment length")

    for k in ("nlon", "nlat", "volume_snapshot_days"):
        if type(config["output"][k]) is not int or config["output"][k] < 1:
            raise ValueError(f"Invalid output {k}")
    if config["output"]["volume_snapshot_days"] * DAY_SECONDS % r["segment_seconds"]:
        raise ValueError("Snapshot cadence must align with segment boundaries")
    for k, v in config["checks"].items():
        _positive(v, k)
    return cast(Clima3DConfig, dict(config))


def scientific_payload(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return only the scientific parameters that govern run identity."""
    keys = ("schema", "model_commit", "member", "planet", "urban", "numerics", "output", "checks")
    payload = {k: deepcopy(config[k]) for k in keys}
    payload["years"] = config["run"]["years"]
    payload["segment_seconds"] = config["run"]["segment_seconds"]
    return payload


def fingerprint(config: Mapping[str, Any]) -> str:
    """Compute the SHA-256 scientific fingerprint of a validated 3D configuration."""
    validate_config(config)
    encoded = json.dumps(scientific_payload(config), sort_keys=True, allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def resource_estimate(config: Mapping[str, Any]) -> dict[str, Any]:
    """Estimate horizontal spacing, node counts, output volume, and planetary waste power."""
    validate_config(config)
    p, n, r = config["planet"], config["numerics"], config["run"]
    unique_columns = 6 * (3 * n["h_elem"]) ** 2 + 2
    stored_columns = 6 * n["h_elem"] ** 2 * 16
    cells = stored_columns * n["levels"]
    area = 4.0 * math.pi * p["radius_m"] ** 2
    years = r["years"]
    days = years * p["year_days"]
    seconds = round(days * DAY_SECONDS)
    period = config["output"]["volume_snapshot_days"] * DAY_SECONDS
    snapshots = (
        seconds // period
        + int(r["segment_seconds"] % period != 0)
        + int(seconds % period != 0 and seconds != r["segment_seconds"])
    )
    return {
        "approx_horizontal_spacing_km": math.sqrt(area / unique_columns) / 1000.0,
        "stored_3d_nodes": cells,
        "one_float64_3d_field_gb": cells * 8 / 1e9,
        "memory_illustration_200_fields_gb": cells * 8 * 200 / 1e9,
        "memory_is_a_measurement": False,
        "model_days": days,
        "time_steps": round(days * DAY_SECONDS / n["dt_seconds"]),
        "two_dimensional_output_gb": (
            days
            * DAY_SECONDS
            / r["segment_seconds"]
            * 13
            * config["output"]["nlon"]
            * config["output"]["nlat"]
            * 8
            / 1e9
        ),
        "volume_snapshot_output_gb": (
            snapshots
            * 5
            * config["output"]["nlon"]
            * config["output"]["nlat"]
            * n["levels"]
            * 8
            / 1e9
        ),
        "globally_deposited_power_w": area * config["urban"]["waste_heat"],
    }


def planning_estimate(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return resource estimates excluding the non-calibrated 200-field memory illustration."""
    return {
        k: v
        for k, v in resource_estimate(config).items()
        if k not in ("memory_illustration_200_fields_gb", "memory_is_a_measurement")
    }


def grid_options() -> list[dict[str, Any]]:
    """Summarize all standard 3D grid resolution profiles."""
    rows: list[dict[str, Any]] = []
    for name in ("pilot", "colab", "climate", "fine"):
        cfg = notebook_config(profile=name)
        est = resource_estimate(cfg)
        rows.append(
            {
                "profile": name,
                "node_spacing_km": round(est["approx_horizontal_spacing_km"]),
                "layers": cfg["numerics"]["levels"],
                "dt_seconds": cfg["numerics"]["dt_seconds"],
                "stored_3d_nodes": est["stored_3d_nodes"],
                "gpu_fit": "Unverified; benchmark required",
            }
        )
    return rows
