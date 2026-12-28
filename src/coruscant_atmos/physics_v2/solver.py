"""Two-layer, zonally averaged energy/water climate solver (NumPy and JAX compatible).

Preserves exact energy and total-water conservation across surface enthalpy, urban
thermal storage, two bulk atmospheric layers, prognostic cloud condensate, and an
optical snow subset of surface ice.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coruscant_atmos.constants import (
    DAY_SECONDS,
    DIAGNOSTIC_NAMES,
    ENERGY_STATE_INDICES,
    FREEZING_TEMP_K,
    GAS_CONSTANT_VAPOR,
    LATENT_HEAT_FUSION,
    LATENT_HEAT_VAPORIZATION,
    N_FLUX,
    N_STATE,
    SPECIFIC_HEAT_DRY_AIR,
    SPECIFIC_HEAT_ICE,
    SPECIFIC_HEAT_LIQUID,
    SPECIFIC_HEAT_VAPOR,
    TRIPLE_POINT_VAPOR_PRESSURE_PA,
    StateIndex,
)
from coruscant_atmos.physics_v2.config import (
    effective_canyon_albedo,
    expand_members,
    validate_config,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ModelParameters:
    """Vectorized array parameters for all scenarios and equal-area latitude bands."""

    cs: Any
    cm: Any
    cd: Any
    gsm: Any
    gmd: Any
    waste: Any
    beta: Any
    initial_water: Any
    transport_scale: Any
    opacity_scale: Any
    cloud_scale: Any
    storage_scale: Any
    co2_scale: Any
    droplet_scale: Any
    exposure_scale: Any
    albedo: Any
    x: Any  # Cell-center sin(latitude), shape (nlat,)
    edge_factor: Any  # (1 - x_edge^2) / dx^2 for spherical diffusion, shape (nlat-1,)
    dry_mass: float  # Dry column air mass (kg m^-2)
    clower: float  # Lower atmosphere dry heat capacity (J m^-2 K^-1)
    cupper: float  # Upper atmosphere dry heat capacity (J m^-2 K^-1)


@dataclass(frozen=True, slots=True)
class ChunkAudit:
    """Conservation metrics returned after verifying a completed integration chunk."""

    max_water_error_kg_m2: float
    max_interval_energy_residual_w_m2: float
    max_cumulative_energy_residual_w_m2: float

    def to_dict(self) -> dict[str, float]:
        """Serialize to the archive record dictionary schema."""
        return {
            "max_water_error_kg_m2": self.max_water_error_kg_m2,
            "max_interval_energy_residual_w_m2": self.max_interval_energy_residual_w_m2,
            "max_cumulative_energy_residual_w_m2": self.max_cumulative_energy_residual_w_m2,
        }


def build_parameters(config: Mapping[str, Any], xp: Any = np) -> ModelParameters:
    """Construct vectorized scenario and grid parameters for NumPy or JAX."""
    validate_config(config)
    rows = expand_members(config)

    def _col(attr: str) -> Any:
        return xp.asarray([getattr(r, attr) for r in rows], dtype=xp.float64)[:, None]

    storage_scale = _col("storage_scale")
    effective = [
        effective_canyon_albedo(
            material_albedo=r.albedo,
            roof_fraction=r.roof,
            height_m=r.height,
            width_m=r.width,
        )
        for r in rows
    ]
    nlat: int = config["nlat"]
    edges = xp.linspace(-1.0, 1.0, nlat + 1, dtype=xp.float64)
    x = 0.5 * (edges[:-1] + edges[1:])
    edge_factor = (1.0 - edges[1:-1] ** 2) / (2.0 / nlat) ** 2
    dry_mass = float(config["pressure"]) / float(config["gravity"])
    clower = SPECIFIC_HEAT_DRY_AIR * dry_mass * float(config["lower_air_mass_fraction"])
    cupper = SPECIFIC_HEAT_DRY_AIR * dry_mass * (1.0 - float(config["lower_air_mass_fraction"]))

    return ModelParameters(
        cs=_col("cs") * storage_scale,
        cm=_col("cm") * storage_scale,
        cd=_col("cd") * storage_scale,
        gsm=_col("gsm"),
        gmd=_col("gmd"),
        waste=_col("waste"),
        beta=_col("beta"),
        initial_water=_col("initial_water"),
        transport_scale=_col("transport_scale"),
        opacity_scale=_col("opacity_scale"),
        cloud_scale=_col("cloud_scale"),
        storage_scale=storage_scale,
        co2_scale=_col("co2_scale"),
        droplet_scale=_col("droplet_scale"),
        exposure_scale=_col("exposure_scale"),
        albedo=xp.asarray(effective, dtype=xp.float64)[:, None],
        x=x,
        edge_factor=edge_factor,
        dry_mass=dry_mass,
        clower=clower,
        cupper=cupper,
    )


def surface_enthalpy(temp: Any, water: Any, cs: Any, xp: Any = np) -> Any:
    """Compute surface enthalpy referenced to solid ice at ``FREEZING_TEMP_K``."""
    delta = temp - FREEZING_TEMP_K
    return cs * delta + water * xp.where(
        temp >= FREEZING_TEMP_K,
        LATENT_HEAT_FUSION + SPECIFIC_HEAT_LIQUID * delta,
        SPECIFIC_HEAT_ICE * delta,
    )


def thermal_state(heat: Any, water: Any, cs: Any, xp: Any = np) -> tuple[Any, Any, Any]:
    """Invert enthalpy and water mass to ``(temperature_K, liquid_mass, ice_mass)``."""
    w = xp.maximum(water, 0.0)
    liquid = xp.clip(heat / LATENT_HEAT_FUSION, 0.0, w)
    temperature = xp.where(
        heat < 0.0,
        FREEZING_TEMP_K + heat / (cs + w * SPECIFIC_HEAT_ICE),
        xp.where(
            heat > w * LATENT_HEAT_FUSION,
            FREEZING_TEMP_K + (heat - w * LATENT_HEAT_FUSION) / (cs + w * SPECIFIC_HEAT_LIQUID),
            FREEZING_TEMP_K,
        ),
    )
    return temperature, liquid, w - liquid


def vapor_enthalpy(temperature: Any) -> Any:
    """Specific enthalpy of water vapor referenced to ice at ``FREEZING_TEMP_K``."""
    return (
        LATENT_HEAT_FUSION
        + LATENT_HEAT_VAPORIZATION
        + SPECIFIC_HEAT_VAPOR * (temperature - FREEZING_TEMP_K)
    )


def initial_state(config: Mapping[str, Any], xp: Any = np) -> Any:
    """Initialize the ``(N_STATE, n_members, nlat)`` prognostic state tensor."""
    p = build_parameters(config, xp)
    shape = (len(expand_members(config)), config["nlat"])
    ones = xp.ones(shape, dtype=xp.float64)
    w = ones * p.initial_water
    v = ones * float(config["initial_vapor"])
    ts = float(config["initial_surface_temperature"])
    tl = float(config["initial_lower_temperature"])
    tu = float(config["initial_upper_temperature"])
    zeros = xp.zeros(shape, dtype=xp.float64)
    return xp.stack(
        (
            surface_enthalpy(ts, w, p.cs, xp),
            ones * p.cm * (ts - FREEZING_TEMP_K),
            ones * p.cd * (ts - FREEZING_TEMP_K),
            ones * p.clower * (tl - FREEZING_TEMP_K) + v * vapor_enthalpy(tl),
            ones * p.cupper * (tu - FREEZING_TEMP_K),
            w,
            v,
            zeros,
            zeros,
            zeros,
        )
    )


def _lower_air_thermal_state(state: Any, p: ModelParameters, xp: Any = np) -> tuple[Any, Any, Any]:
    """Invert lower-atmosphere enthalpy to ``(tl, cloud_liquid, cloud_ice)``."""
    vapor = state[StateIndex.COLUMN_VAPOR]
    return thermal_state(
        state[StateIndex.LOWER_AIR_ENERGY]
        - vapor * (LATENT_HEAT_FUSION + LATENT_HEAT_VAPORIZATION),
        state[StateIndex.CLOUD_CONDENSATE],
        p.clower + vapor * SPECIFIC_HEAT_VAPOR,
        xp,
    )


def temperatures(
    state: Any, p: ModelParameters, xp: Any = np
) -> tuple[tuple[Any, Any, Any, Any, Any], Any, Any]:
    """Invert prognostic state into ``((ts, tm, td, tl, tu), surface_liquid, surface_ice)``."""
    ts, liquid, ice = thermal_state(
        state[StateIndex.SURFACE_ENTHALPY], state[StateIndex.SURFACE_WATER], p.cs, xp
    )
    tl, _, _ = _lower_air_thermal_state(state, p, xp)
    tm = FREEZING_TEMP_K + state[StateIndex.MIDDLE_ENTHALPY] / p.cm
    td = FREEZING_TEMP_K + state[StateIndex.DEEP_ENTHALPY] / p.cd
    tu = FREEZING_TEMP_K + state[StateIndex.UPPER_AIR_ENERGY] / p.cupper
    return (ts, tm, td, tl, tu), liquid, ice


def saturation_specific_humidity(temp: Any, pressure: float, xp: Any = np) -> Any:
    """Clausius-Clapeyron saturation specific humidity (over ice below freezing)."""
    safe = xp.clip(temp, 100.0, 450.0)
    latent = xp.where(
        safe < FREEZING_TEMP_K,
        LATENT_HEAT_VAPORIZATION + LATENT_HEAT_FUSION,
        LATENT_HEAT_VAPORIZATION,
    )
    es = TRIPLE_POINT_VAPOR_PRESSURE_PA * xp.exp(
        latent / GAS_CONSTANT_VAPOR * (1.0 / FREEZING_TEMP_K - 1.0 / safe)
    )
    es = xp.minimum(es, 0.8 * pressure)
    return 0.622 * es / (pressure - 0.378 * es)


def daily_insolation(x: Any, seconds: float, config: Mapping[str, Any], xp: Any = np) -> Any:
    """Daily-mean seasonal insolation on equal-area ``x = sin(lat)`` normalized to ``S0/4``."""
    year_len = config["year_days"] * DAY_SECONDS
    phase = 2.0 * xp.pi * (seconds % year_len) / year_len
    decl = xp.arcsin(xp.sin(config["obliquity"] * xp.pi / 180.0) * xp.sin(phase))
    coslat = xp.sqrt(1.0 - x * x)
    hour_angle = xp.arccos(xp.clip(-x / coslat * xp.tan(decl), -1.0, 1.0))
    shape = (hour_angle * xp.sin(decl) * x + coslat * xp.cos(decl) * xp.sin(hour_angle)) / xp.pi
    return shape * (config["solar_constant"] / 4.0) / xp.mean(shape)


def _flux_divergence(edge_flux: Any, xp: Any = np) -> Any:
    """Conservative finite-volume divergence across equal-area latitude cell edges."""
    zeros = xp.zeros_like(edge_flux[..., :1])
    return xp.concatenate((edge_flux, zeros), axis=-1) - xp.concatenate((zeros, edge_flux), axis=-1)


def transport_fluxes(
    tl: Any, tu: Any, vapor: Any, p: ModelParameters, config: Mapping[str, Any], xp: Any = np
) -> tuple[Any, Any, Any]:
    """Conservative diffusive meridional transport for lower/upper energy and column vapor."""
    d = config["heat_diffusivity"] * p.transport_scale * p.edge_factor
    fv = (
        d
        * config["moisture_transport_fraction"]
        / (SPECIFIC_HEAT_DRY_AIR * p.dry_mass)
        * (vapor[:, 1:] - vapor[:, :-1])
    )
    donor_temp = xp.where(fv >= 0.0, tl[:, 1:], tl[:, :-1])
    lower = d * (tl[:, 1:] - tl[:, :-1]) + fv * vapor_enthalpy(donor_temp)
    upper = d * config["upper_transport_fraction"] * (tu[:, 1:] - tu[:, :-1])
    return _flux_divergence(lower, xp), _flux_divergence(upper, xp), _flux_divergence(fv, xp)


def surface_albedo(state: Any, p: ModelParameters, config: Mapping[str, Any], xp: Any = np) -> Any:
    """Compute effective surface albedo from urban canyons, exposed reservoir ice, and snow."""
    temps, _, ice = temperatures(state, p, xp)
    exposed = xp.clip(config["reservoir_exposed_fraction"] * p.exposure_scale, 0.0, 1.0)
    ice_cover = -xp.expm1(-ice / xp.maximum(exposed * config["ice_cover_mass"], 1e-12))
    base = p.albedo * (1.0 - exposed * ice_cover) + config["bare_ice_albedo"] * exposed * ice_cover
    snow_cover = -xp.expm1(
        -xp.minimum(state[StateIndex.SNOW_WATER], ice) / config["snow_cover_mass"]
    )
    snow_albedo = config["snow_albedo_melting"] + (
        config["snow_albedo_cold"] - config["snow_albedo_melting"]
    ) * xp.clip((FREEZING_TEMP_K - temps[0]) / 10.0, 0.0, 1.0)
    return base * (1.0 - snow_cover) + snow_albedo * snow_cover


def snow_partition(state: Any, p: ModelParameters, xp: Any = np) -> Any:
    """Ensure optical snow mass never exceeds physical surface ice mass."""
    _, _, ice = thermal_state(
        state[StateIndex.SURFACE_ENTHALPY], state[StateIndex.SURFACE_WATER], p.cs, xp
    )
    clamped = xp.minimum(state[StateIndex.SNOW_WATER], ice)
    if hasattr(state, "at"):
        return state.at[StateIndex.SNOW_WATER].set(clamped)
    updated = np.array(state, copy=True)
    updated[StateIndex.SNOW_WATER] = clamped
    return updated


def tendency(
    state: Any,
    seconds: float,
    p: ModelParameters,
    config: Mapping[str, Any],
    xp: Any,
    rad: Any,
) -> tuple[Any, Any]:
    """Evaluate right-hand-side tendencies ``(N_STATE, M, L)`` and diagnostics ``(17, M, L)``."""
    del seconds  # insolation enters via `rad`; kept in signature for parity with notebooks
    ts, _, ice = thermal_state(
        state[StateIndex.SURFACE_ENTHALPY], state[StateIndex.SURFACE_WATER], p.cs, xp
    )
    tl, cliquid, _ = _lower_air_thermal_state(state, p, xp)
    tm = FREEZING_TEMP_K + state[StateIndex.MIDDLE_ENTHALPY] / p.cm
    td = FREEZING_TEMP_K + state[StateIndex.DEEP_ENTHALPY] / p.cd
    tu = FREEZING_TEMP_K + state[StateIndex.UPPER_AIR_ENERGY] / p.cupper
    temps = (ts, tm, td, tl, tu)

    sat_air = (
        config["lower_air_mass_fraction"]
        * p.dry_mass
        * saturation_specific_humidity(tl, 0.85 * config["pressure"], xp)
    )
    sat_surface = (
        config["lower_air_mass_fraction"]
        * p.dry_mass
        * saturation_specific_humidity(ts, config["pressure"], xp)
    )
    cloud_mass = state[StateIndex.CLOUD_CONDENSATE]
    vapor = state[StateIndex.COLUMN_VAPOR]
    water = state[StateIndex.SURFACE_WATER]
    snow = state[StateIndex.SNOW_WATER]
    dt = config["dt"]

    cloud_frac = -xp.expm1(-xp.maximum(cloud_mass, 0.0) / config["cloud_cover_water"])
    cond = xp.clip(
        (vapor - sat_air) / config["condensation_seconds"],
        -0.25 * xp.maximum(cloud_mass, 0.0) / dt,
        0.25 * xp.maximum(vapor, 0.0) / dt,
    )
    beta = p.beta * xp.clip(water / config["water_availability_mass"], 0.0, 1.0)
    evap_diff = sat_surface - vapor
    evaporation = (
        xp.where(evap_diff > 0.0, beta, 1.0)
        * evap_diff
        / (config["evaporation_days"] * DAY_SECONDS)
    )
    evaporation = xp.clip(
        evaporation,
        -0.25 * xp.maximum(vapor, 0.0) / dt,
        0.5 * xp.maximum(water, 0.0) / dt,
    )
    precipitation = xp.minimum(
        xp.maximum(cloud_mass, 0.0) / config["cloud_rain_seconds"],
        0.25 * xp.maximum(cloud_mass, 0.0) / dt,
    )

    liquid_fraction = cliquid / xp.maximum(cloud_mass, 1e-30)
    precip_enthalpy = liquid_fraction * (
        LATENT_HEAT_FUSION + SPECIFIC_HEAT_LIQUID * (tl - FREEZING_TEMP_K)
    ) + (1.0 - liquid_fraction) * SPECIFIC_HEAT_ICE * (tl - FREEZING_TEMP_K)

    water_energy = evaporation * vapor_enthalpy(ts) - precipitation * precip_enthalpy
    sensible = config["sensible_exchange"] * (ts - tl)
    convection = config["convection_exchange"] * xp.maximum(
        tl - tu - config["convection_temperature_gap"], 0.0
    )
    sm = p.gsm * (ts - tm)
    md = p.gmd * (tm - td)

    rs, rl, ru, olr, asr = rad
    trl, tru, trv = transport_fluxes(tl, tu, vapor, p, config, xp)
    external = asr - olr + p.waste

    rhs = xp.stack(
        (
            rs + p.waste - sensible - sm - water_energy,
            sm - md,
            md,
            rl + sensible - convection + water_energy + trl,
            ru + convection + tru,
            precipitation - evaporation,
            evaporation - cond + trv,
            external,
            cond - precipitation,
            precipitation * (1.0 - liquid_fraction)
            - xp.maximum(evaporation, 0.0) * snow / xp.maximum(water, 1e-30),
        )
    )
    diag = xp.stack(
        (
            *temps,
            water,
            ice,
            vapor,
            evaporation,
            precipitation,
            cloud_frac,
            asr,
            olr,
            external,
            cloud_mass,
            snow,
            surface_albedo(state, p, config, xp),
        )
    )
    return rhs, diag


def audit_values(
    state: Any, p: ModelParameters, config: Mapping[str, Any], xp: Any = np
) -> tuple[Any, Any, Any, Any]:
    """Check finite values, temperature bounds, non-negative water, and vapor mass fraction."""
    temps, _, _ = temperatures(state, p, xp)
    t_stack = xp.stack(temps)
    finite = xp.all(xp.isfinite(state), axis=(0, 2)) & xp.all(xp.isfinite(t_stack), axis=(0, 2))
    low = xp.min(t_stack, axis=(0, 2))
    high = xp.max(t_stack, axis=(0, 2))
    water_indices = xp.asarray(
        [
            StateIndex.SURFACE_WATER,
            StateIndex.COLUMN_VAPOR,
            StateIndex.CLOUD_CONDENSATE,
            StateIndex.SNOW_WATER,
        ]
    )
    min_water = xp.min(state[water_indices], axis=(0, 2))
    vapor_fraction = xp.max(
        state[StateIndex.COLUMN_VAPOR] / (p.dry_mass + state[StateIndex.COLUMN_VAPOR]), axis=1
    )
    ok = (
        finite
        & (low >= config["temperature_min"])
        & (high <= config["temperature_max"])
        & (min_water >= -1e-10)
        & (vapor_fraction <= config["maximum_vapor_mass_fraction"])
    )
    return ok, low, high, min_water


def inventories(state: FloatArray) -> dict[str, FloatArray]:
    """Compute equal-area global inventories of energy, total water, and external heating."""
    energy_fields = state[list(ENERGY_STATE_INDICES)]
    return {
        "energy": np.mean(np.sum(energy_fields, axis=0), axis=-1),
        "water": np.mean(
            state[StateIndex.SURFACE_WATER]
            + state[StateIndex.COLUMN_VAPOR]
            + state[StateIndex.CLOUD_CONDENSATE],
            axis=-1,
        ),
        "external": np.mean(state[StateIndex.EXTERNAL_ENERGY], axis=-1),
    }


def verify_chunk(
    before: FloatArray,
    after: FloatArray,
    bad_stage_count: NDArray[np.int64],
    config: Mapping[str, Any],
    baseline: Mapping[str, FloatArray],
    end_seconds: float,
    duration: float,
) -> ChunkAudit:
    """Verify domain validity and global energy/water conservation over an accepted chunk."""
    if not np.all(np.isfinite(after)) or np.any(np.asarray(bad_stage_count) > 0):
        raise RuntimeError(
            "A stage left the reviewed temperature/water domain; see rejected-state evidence"
        )
    inv_before = inventories(before)
    inv_after = inventories(after)
    water_error = np.abs(inv_after["water"] - baseline["water"])
    if np.any(water_error > config["water_tolerance"] * np.maximum(baseline["water"], 1.0)):
        raise RuntimeError("Global total-water conservation gate failed")

    interval = np.abs(
        (inv_after["energy"] - inv_before["energy"])
        - (inv_after["external"] - inv_before["external"])
    )
    cumulative = np.abs(
        (inv_after["energy"] - baseline["energy"]) - (inv_after["external"] - baseline["external"])
    )
    tol = float(config["energy_tolerance_w_m2"])
    if np.any(interval > 1.0 + tol * duration) or np.any(cumulative > 1.0 + tol * end_seconds):
        raise RuntimeError("Global energy conservation gate failed")

    return ChunkAudit(
        max_water_error_kg_m2=float(np.max(water_error)),
        max_interval_energy_residual_w_m2=float(np.max(interval / duration)),
        max_cumulative_energy_residual_w_m2=float(np.max(cumulative / max(end_seconds, 1.0))),
    )


def step_ssprk2(
    state: Any,
    seconds: Any,
    p: ModelParameters,
    config: Mapping[str, Any],
    rad: Any,
    xp: Any = np,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Advance one conservative SSPRK2 (Heun) timestep in NumPy or JAX."""
    dt = float(config["dt"])
    k1, d1 = tendency(state, seconds, p, config, xp, rad)
    trial = snow_partition(state + dt * k1, p, xp)
    k2, d2 = tendency(trial, seconds + dt, p, config, xp, rad)
    nxt = snow_partition(0.5 * state + 0.5 * (trial + dt * k2), p, xp)
    a_ok, a_low, a_high, a_w = audit_values(trial, p, config, xp)
    b_ok, b_low, b_high, b_w = audit_values(nxt, p, config, xp)
    return (
        nxt,
        0.5 * (d1 + d2) * dt,
        a_ok & b_ok,
        xp.minimum(a_low, b_low),
        xp.maximum(a_high, b_high),
        xp.minimum(a_w, b_w),
    )


def integrate_days(
    state: FloatArray,
    start_step: int,
    config: Mapping[str, Any],
    radiation: Callable[[FloatArray, float], FloatArray],
    *,
    days: int = 1,
) -> tuple[FloatArray, FloatArray, NDArray[np.int64], FloatArray, FloatArray, FloatArray]:
    """Integrate *days* whole model days in pure NumPy using the supplied radiation callable."""
    p = build_parameters(config, np)
    n_members = state.shape[1]
    nlat = int(config["nlat"])
    dt = int(config["dt"])
    substeps_per_rad = int(config["radiation_seconds"]) // dt
    total_steps = days * DAY_SECONDS // dt

    diag_integral = np.zeros((len(DIAGNOSTIC_NAMES), n_members, nlat), dtype=np.float64)
    bad = np.zeros(n_members, dtype=np.int64)
    low = np.full(n_members, np.inf, dtype=np.float64)
    high = np.full(n_members, -np.inf, dtype=np.float64)
    min_water = np.full(n_members, np.inf, dtype=np.float64)

    current = np.array(state, dtype=np.float64, copy=True)
    for offset in range(0, total_steps, substeps_per_rad):
        at = start_step + offset
        flux = radiation(current, at * dt + 0.5 * config["radiation_seconds"])
        for inner in range(substeps_per_rad):
            step_seconds = (at + inner) * dt
            current, d_int, ok, s_low, s_high, s_w = step_ssprk2(
                current, step_seconds, p, config, flux, xp=np
            )
            diag_integral += d_int
            bad += (~ok).astype(np.int64)
            low = np.minimum(low, s_low)
            high = np.maximum(high, s_high)
            min_water = np.minimum(min_water, s_w)
        if np.any(bad > 0):
            break
    return current, diag_integral, bad, low, high, min_water


def compile_jax_chunk(
    config: Mapping[str, Any],
    *,
    days: int = 1,
    radiation: Callable[[FloatArray, float], FloatArray] | None = None,
) -> Callable[[Any, int], tuple[Any, ...]]:
    """Compile a JAX GPU/CPU SSPRK2 integration block coupled to spectral radiation."""
    import jax
    import jax.numpy as jnp

    from coruscant_atmos.physics_v2.radiation import SpectralRadiation

    p = build_parameters(config, jnp)
    count = len(expand_members(config))
    n_substeps = int(config["radiation_seconds"]) // int(config["dt"])
    diag_shape = (len(DIAGNOSTIC_NAMES), count, int(config["nlat"]))

    def segment(state: Any, start_step: Any, rad: Any) -> tuple[Any, ...]:
        def step(carry: tuple[Any, ...], index: Any) -> tuple[tuple[Any, ...], None]:
            s, sums, bad, minimum, maximum, min_water = carry
            time_s = (start_step + index) * config["dt"]
            nxt, d_int, ok, s_low, s_high, s_w = step_ssprk2(s, time_s, p, config, rad, xp=jnp)
            next_carry = (
                nxt,
                sums + d_int,
                bad + (~ok).astype(jnp.int64),
                jnp.minimum(minimum, s_low),
                jnp.maximum(maximum, s_high),
                jnp.minimum(min_water, s_w),
            )
            return next_carry, None

        init_carry = (
            state,
            jnp.zeros(diag_shape, dtype=jnp.float64),
            jnp.zeros(count, dtype=jnp.int64),
            jnp.full(count, jnp.inf, dtype=jnp.float64),
            jnp.full(count, -jnp.inf, dtype=jnp.float64),
            jnp.full(count, jnp.inf, dtype=jnp.float64),
        )
        final_carry, _ = jax.lax.scan(step, init_carry, jnp.arange(n_substeps, dtype=jnp.int64))
        return tuple(final_carry)

    compiled = (
        jax.jit(segment)
        .lower(
            jax.ShapeDtypeStruct((N_STATE, count, int(config["nlat"])), jnp.float64),
            jax.ShapeDtypeStruct((), jnp.int64),
            jax.ShapeDtypeStruct((N_FLUX, count, int(config["nlat"])), jnp.float64),
        )
        .compile()
    )
    rad_backend = SpectralRadiation(config) if radiation is None else radiation

    def block(state: Any, start_step: int) -> tuple[Any, ...]:
        totals: list[Any] | None = None
        for offset in range(0, days * DAY_SECONDS // int(config["dt"]), n_substeps):
            at = int(start_step) + offset
            flux = rad_backend(
                np.asarray(state, dtype=np.float64),
                at * config["dt"] + 0.5 * config["radiation_seconds"],
            )
            result = compiled(state, np.asarray(at, dtype=np.int64), jax.device_put(flux))
            result = jax.tree.map(lambda arr: arr.block_until_ready(), result)
            state = result[0]
            if totals is None:
                totals = list(result)
            else:
                totals = [
                    state,
                    totals[1] + result[1],
                    totals[2] + result[2],
                    jnp.minimum(totals[3], result[3]),
                    jnp.maximum(totals[4], result[4]),
                    jnp.minimum(totals[5], result[5]),
                ]
            if np.any(np.asarray(result[2]) > 0):
                break
        assert totals is not None
        return tuple(totals)

    return block
