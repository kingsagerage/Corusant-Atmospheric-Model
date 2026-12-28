"""Explicit assumptions, surface archetypes, sensitivity variants, and validation for Physics V2."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, TypedDict, cast

from coruscant_atmos.constants import DAY_SECONDS, SPECIFIC_HEAT_DRY_AIR, YEAR_DAYS

MODEL_ID: str = "coruscant-rrtmg-condensate-snow-v2"
PINNED_JAX_VERSION: str = "0.8.0"

_DISALLOWED_V1_GREY_KEYS: tuple[str, ...] = (
    "dry_optical_depth",
    "vapor_opacity",
    "cloud_optical_depth",
    "clear_sw_reflection",
    "cloud_sw_reflection",
    "atmospheric_sw_absorption",
    "ice_albedo",
    "precipitation_hours",
    "precipitation_rh",
    "vapor_column_fraction",
)


@dataclass(frozen=True, slots=True)
class UrbanSurface:
    """Physical and thermal parameters of an idealized urban surface archetype."""

    name: str
    albedo: float
    roof: float
    height: float
    width: float
    cs: float  # Surface layer heat capacity (J m^-2 K^-1)
    cm: float  # Middle layer heat capacity (J m^-2 K^-1)
    cd: float  # Deep layer heat capacity (J m^-2 K^-1)
    gsm: float  # Surface-to-middle thermal conductance (W m^-2 K^-1)
    gmd: float  # Middle-to-deep thermal conductance (W m^-2 K^-1)
    waste: float  # Anthropogenic waste heat flux when heated (W m^-2)
    beta: float  # Evaporation efficiency factor (dimensionless)

    @property
    def aspect_ratio(self) -> float:
        """Building height to canyon width ratio (H/W)."""
        return self.height / self.width

    @property
    def sky_view_factor(self) -> float:
        """Street canyon sky-view factor ``1 / (sqrt(1 + (H/W)^2) + H/W)``."""
        hw = self.aspect_ratio
        return 1.0 / (math.sqrt(1.0 + hw * hw) + hw)

    @property
    def effective_canyon_albedo(self) -> float:
        """Effective shortwave albedo accounting for roof fraction and canyon trapping."""
        return effective_canyon_albedo(
            material_albedo=self.albedo,
            roof_fraction=self.roof,
            height_m=self.height,
            width_m=self.width,
        )


def effective_canyon_albedo(
    *,
    material_albedo: float,
    roof_fraction: float,
    height_m: float,
    width_m: float,
) -> float:
    """Compute effective bare urban albedo with canyon multiple-reflection trapping."""
    hw = height_m / width_m
    sky = 1.0 / (math.sqrt(1.0 + hw * hw) + hw)
    return roof_fraction * material_albedo + (1.0 - roof_fraction) * material_albedo * sky / (
        1.0 - material_albedo * (1.0 - sky)
    )


SURFACES: dict[str, UrbanSurface] = {
    "low_density_residential": UrbanSurface(
        name="low_density_residential",
        albedo=0.20,
        roof=0.35,
        height=12.0,
        width=24.0,
        cs=600_000.0,
        cm=2_000_000.0,
        cd=6_000_000.0,
        gsm=4.0,
        gmd=0.5,
        waste=20.0,
        beta=0.30,
    ),
    "high_density_residential": UrbanSurface(
        name="high_density_residential",
        albedo=0.18,
        roof=0.50,
        height=30.0,
        width=20.0,
        cs=900_000.0,
        cm=3_000_000.0,
        cd=9_000_000.0,
        gsm=5.0,
        gmd=0.5,
        waste=40.0,
        beta=0.20,
    ),
    "commercial": UrbanSurface(
        name="commercial",
        albedo=0.22,
        roof=0.65,
        height=50.0,
        width=25.0,
        cs=1_200_000.0,
        cm=4_000_000.0,
        cd=12_000_000.0,
        gsm=6.0,
        gmd=0.5,
        waste=60.0,
        beta=0.10,
    ),
}

# One-at-a-time assumption sensitivity brackets (NOT statistical confidence intervals).
VARIANTS: dict[str, dict[str, float]] = {
    "central": {},
    "transport_low": {"transport_scale": 0.5},
    "transport_high": {"transport_scale": 1.5},
    "co2_low": {"co2_scale": 0.5},
    "co2_high": {"co2_scale": 2.0},
    "droplet_small": {"droplet_scale": 0.75},
    "droplet_large": {"droplet_scale": 1.5},
    "water_low": {"initial_water": 100.0},
    "water_high": {"initial_water": 1000.0},
    "storage_low": {"storage_scale": 0.5},
    "storage_high": {"storage_scale": 2.0},
    "reservoir_exposure_low": {"exposure_scale": 0.5},
    "reservoir_exposure_high": {"exposure_scale": 2.0},
}


@dataclass(frozen=True, slots=True)
class ScenarioMember:
    """Resolved parameter set for a single (surface, variant, heated) scenario."""

    label: str
    surface: str
    variant: str
    heated: bool
    albedo: float
    roof: float
    height: float
    width: float
    cs: float
    cm: float
    cd: float
    gsm: float
    gmd: float
    waste: float
    beta: float
    transport_scale: float = 1.0
    opacity_scale: float = 1.0
    cloud_scale: float = 1.0
    co2_scale: float = 1.0
    droplet_scale: float = 1.0
    exposure_scale: float = 1.0
    storage_scale: float = 1.0
    initial_water: float = 500.0

    def to_dict(self) -> dict[str, Any]:
        """Convert to a plain dictionary matching archive metadata conventions."""
        return asdict(self)


class PhysicsV2Config(TypedDict):
    """Typed schema for the Physics V2 RRTMG configuration dictionary."""

    model: str
    years: int
    nlat: int
    dt: int
    year_days: int
    solar_constant: float
    obliquity: float
    pressure: float
    gravity: float
    co2_ppm: float
    initial_surface_temperature: float
    initial_lower_temperature: float
    initial_upper_temperature: float
    initial_vapor: float
    radiation_seconds: int
    radiation_levels: int
    condensation_seconds: float
    cloud_rain_seconds: float
    cloud_cover_water: float
    cloud_droplet_radius_um: float
    cloud_ice_radius_um: float
    reservoir_exposed_fraction: float
    bare_ice_albedo: float
    snow_albedo_cold: float
    snow_albedo_melting: float
    snow_cover_mass: float
    methane_ppm: float
    nitrous_oxide_ppm: float
    oxygen_mole_fraction: float
    surface_emissivity: float
    ice_cover_mass: float
    water_availability_mass: float
    heat_diffusivity: float
    upper_transport_fraction: float
    moisture_transport_fraction: float
    sensible_exchange: float
    convection_exchange: float
    convection_temperature_gap: float
    lower_air_mass_fraction: float
    evaporation_days: float
    surfaces: list[str]
    variants: list[str]
    temperature_min: float
    temperature_max: float
    maximum_vapor_mass_fraction: float
    water_tolerance: float
    energy_tolerance_w_m2: float


def default_config(
    *,
    years: int = 100,
    nlat: int = 72,
    dt: int = 900,
    radiation_levels: int = 24,
    surfaces: Sequence[str] | None = None,
    variants: Sequence[str] | None = None,
) -> PhysicsV2Config:
    """Build the default Physics V2 configuration dictionary."""
    return {
        "model": MODEL_ID,
        "years": years,
        "nlat": nlat,
        "dt": dt,
        "year_days": YEAR_DAYS,
        "solar_constant": 1361.0,
        "obliquity": 23.44,
        "pressure": 100_000.0,
        "gravity": 9.81,
        "co2_ppm": 400.0,
        "initial_surface_temperature": 295.0,
        "initial_lower_temperature": 280.0,
        "initial_upper_temperature": 235.0,
        "initial_vapor": 10.0,
        "radiation_seconds": 10_800,
        "radiation_levels": radiation_levels,
        "condensation_seconds": 7200.0,
        "cloud_rain_seconds": 14_400.0,
        "cloud_cover_water": 0.1,
        "cloud_droplet_radius_um": 10.0,
        "cloud_ice_radius_um": 30.0,
        "reservoir_exposed_fraction": 0.15,
        "bare_ice_albedo": 0.35,
        "snow_albedo_cold": 0.80,
        "snow_albedo_melting": 0.55,
        "snow_cover_mass": 10.0,
        "methane_ppm": 1.8,
        "nitrous_oxide_ppm": 0.33,
        "oxygen_mole_fraction": 0.2095,
        "surface_emissivity": 0.95,
        "ice_cover_mass": 10.0,
        "water_availability_mass": 150.0,
        "heat_diffusivity": 0.6,
        "upper_transport_fraction": 0.2,
        "moisture_transport_fraction": 0.5,
        "sensible_exchange": 10.0,
        "convection_exchange": 20.0,
        "convection_temperature_gap": 40.0,
        "lower_air_mass_fraction": 0.75,
        "evaporation_days": 5.0,
        "surfaces": list(SURFACES) if surfaces is None else list(surfaces),
        "variants": list(VARIANTS) if variants is None else list(variants),
        "temperature_min": 140.0,
        "temperature_max": 400.0,
        "maximum_vapor_mass_fraction": 0.10,
        "water_tolerance": 1e-8,
        "energy_tolerance_w_m2": 1e-5,
    }


def production_config() -> PhysicsV2Config:
    """Return the auto-refined production configuration used for the completed V2 century."""
    return default_config(years=100, nlat=144, dt=450, radiation_levels=48)


def expand_members(config: Mapping[str, Any]) -> list[ScenarioMember]:
    """Expand a Physics V2 configuration into ordered (surface, variant, control/heated) members."""
    rows: list[ScenarioMember] = []
    for surface_name in config["surfaces"]:
        surf = SURFACES[surface_name]
        for variant_name in config["variants"]:
            overrides = VARIANTS[variant_name]
            for heated in (False, True):
                suffix = "heated" if heated else "control"
                rows.append(
                    ScenarioMember(
                        label=f"{surface_name}__{variant_name}__{suffix}",
                        surface=surface_name,
                        variant=variant_name,
                        heated=heated,
                        albedo=surf.albedo,
                        roof=surf.roof,
                        height=surf.height,
                        width=surf.width,
                        cs=surf.cs,
                        cm=surf.cm,
                        cd=surf.cd,
                        gsm=surf.gsm,
                        gmd=surf.gmd,
                        waste=surf.waste if heated else 0.0,
                        beta=surf.beta,
                        transport_scale=overrides.get("transport_scale", 1.0),
                        opacity_scale=overrides.get("opacity_scale", 1.0),
                        cloud_scale=overrides.get("cloud_scale", 1.0),
                        co2_scale=overrides.get("co2_scale", 1.0),
                        droplet_scale=overrides.get("droplet_scale", 1.0),
                        exposure_scale=overrides.get("exposure_scale", 1.0),
                        storage_scale=overrides.get("storage_scale", 1.0),
                        initial_water=overrides.get("initial_water", 500.0),
                    )
                )
    return rows


def validate_config(config: Mapping[str, Any]) -> PhysicsV2Config:
    """Validate all physical, numerical, and CFL stability bounds for Physics V2."""
    if any(k in config for k in _DISALLOWED_V1_GREY_KEYS):
        raise ValueError("V1 grey-radiation options are not valid for Physics V2 RRTMG")
    if config["model"] != MODEL_ID:
        raise ValueError(f"Unknown reduced model: {config['model']!r}")
    if config["year_days"] != YEAR_DAYS:
        raise ValueError("This release uses a 360-day circular orbit")

    for key in ("years", "nlat", "dt"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not 12 <= config["nlat"] <= 288 or config["nlat"] % 2:
        raise ValueError("Use an even number of latitude bands between 12 and 288")
    if DAY_SECONDS % config["dt"] or config["dt"] > 900:
        raise ValueError("dt must divide a day and be at most 900 seconds")
    if config["radiation_seconds"] % config["dt"] or DAY_SECONDS % config["radiation_seconds"]:
        raise ValueError("Radiation interval must divide a day and contain whole timesteps")
    if config["radiation_levels"] not in (24, 48, 96, 192):
        raise ValueError("Use 24, 48, 96, or 192 radiation levels")

    for key, value in config.items():
        if isinstance(value, (int, float)) and not math.isfinite(value):
            raise ValueError(f"Nonfinite parameter: {key}")

    positive_keys = (
        "condensation_seconds",
        "cloud_rain_seconds",
        "cloud_cover_water",
        "snow_cover_mass",
        "solar_constant",
        "gravity",
        "ice_cover_mass",
        "water_availability_mass",
        "heat_diffusivity",
        "sensible_exchange",
        "convection_exchange",
        "convection_temperature_gap",
        "evaporation_days",
        "water_tolerance",
        "energy_tolerance_w_m2",
    )
    for key in positive_keys:
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive")

    if not 0 < config["reservoir_exposed_fraction"] <= 0.5:
        raise ValueError("reservoir_exposed_fraction must be in (0, 0.5]")
    if not (
        0.0
        <= config["bare_ice_albedo"]
        <= config["snow_albedo_melting"]
        <= config["snow_albedo_cold"]
        < 1.0
    ):
        raise ValueError("Invalid bare ice / snow albedo ordering")
    if not 0 <= config["obliquity"] <= 45:
        raise ValueError("Obliquity outside reviewed range [0, 45]")
    if not 100 <= config["co2_ppm"] <= 2000:
        raise ValueError("CO2 outside reviewed range [100, 2000] ppm")
    if not 50_000 <= config["pressure"] <= 200_000:
        raise ValueError("Pressure outside reviewed range [50, 200] kPa")

    for key in ("surface_emissivity", "lower_air_mass_fraction", "maximum_vapor_mass_fraction"):
        if not 0 < config[key] < 1:
            raise ValueError(f"{key} must be in (0, 1)")
    if config["initial_vapor"] < 0:
        raise ValueError("Negative initial atmospheric water vapor")
    if config["upper_transport_fraction"] < 0 or config["moisture_transport_fraction"] < 0:
        raise ValueError("Transport fractions must be nonnegative")

    for name, options in (("surfaces", SURFACES), ("variants", VARIANTS)):
        values = config[name]
        if not values or len(set(values)) != len(values) or any(v not in options for v in values):
            raise ValueError(f"Unknown, empty, or duplicated {name}")
    if "central" not in config["variants"]:
        raise ValueError("Keep the 'central' variant for paired diagnostics")

    # Explicit finite-volume diffusive transport CFL stability gate
    ca = SPECIFIC_HEAT_DRY_AIR * config["pressure"] / config["gravity"]
    dx = 2.0 / config["nlat"]
    largest_diff = (
        max(m.transport_scale for m in expand_members(config)) * config["heat_diffusivity"]
    )
    lower_cfl = (
        2.0 * config["dt"] * largest_diff / (ca * config["lower_air_mass_fraction"] * dx * dx)
    )
    upper_cfl = (
        2.0
        * config["dt"]
        * largest_diff
        * config["upper_transport_fraction"]
        / (ca * (1.0 - config["lower_air_mass_fraction"]) * dx * dx)
    )
    moisture_cfl = (
        2.0 * config["dt"] * largest_diff * config["moisture_transport_fraction"] / (ca * dx * dx)
    )
    if max(lower_cfl, upper_cfl) > 0.8 or moisture_cfl > 0.4:
        raise ValueError("Transport CFL bound exceeded: reduce dt for this grid/transport")

    if not 100 <= config["temperature_min"] < config["temperature_max"] <= 450:
        raise ValueError("Invalid temperature review bounds")
    for key in (
        "initial_surface_temperature",
        "initial_lower_temperature",
        "initial_upper_temperature",
    ):
        if not config["temperature_min"] < config[key] < config["temperature_max"]:
            raise ValueError(f"Initial temperature {key} outside review bounds")

    return cast(PhysicsV2Config, dict(config))


def refinement_configs(config: Mapping[str, Any]) -> list[tuple[str, PhysicsV2Config]]:
    """Generate the five 2-year numerical refinement experiments for qualification."""
    base: dict[str, Any] = deepcopy(dict(config))
    base.update(years=2, variants=["central"])
    half_dt = deepcopy(base)
    half_dt["dt"] //= 2
    double_lat = deepcopy(half_dt)
    double_lat["nlat"] *= 2
    half_rad = deepcopy(base)
    half_rad["radiation_seconds"] //= 2
    double_levels = deepcopy(base)
    double_levels["radiation_levels"] *= 2
    pairs = [
        ("reference", base),
        ("double_radiation_levels", double_levels),
        ("half_dt", half_dt),
        ("double_latitude", double_lat),
        ("half_radiation_interval", half_rad),
    ]
    return [(name, validate_config(cfg)) for name, cfg in pairs]
