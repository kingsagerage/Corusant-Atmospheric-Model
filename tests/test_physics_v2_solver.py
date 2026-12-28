"""Physics and exact numerical conservation tests for the Physics V2 solver."""

from __future__ import annotations

import numpy as np
import pytest

from coruscant_atmos.constants import DAY_SECONDS, FREEZING_TEMP_K, LATENT_HEAT_FUSION, StateIndex
from coruscant_atmos.physics_v2.config import PhysicsV2Config
from coruscant_atmos.physics_v2.radiation import GreyRadiation
from coruscant_atmos.physics_v2.solver import (
    build_parameters,
    daily_insolation,
    initial_state,
    integrate_days,
    inventories,
    saturation_specific_humidity,
    snow_partition,
    surface_albedo,
    surface_enthalpy,
    temperatures,
    thermal_state,
    verify_chunk,
)


def test_enthalpy_inversion_roundtrips_liquid_ice_and_melting_plateau() -> None:
    cs = np.array([900_000.0])
    w = np.array([500.0])

    # Liquid regime
    h_warm = surface_enthalpy(np.array([295.0]), w, cs)
    t_warm, liq, ice = thermal_state(h_warm, w, cs)
    assert t_warm[0] == pytest.approx(295.0, abs=1e-12)
    assert liq[0] == pytest.approx(500.0)
    assert ice[0] == pytest.approx(0.0)

    # Solid ice regime
    h_cold = surface_enthalpy(np.array([230.0]), w, cs)
    t_cold, liq_c, ice_c = thermal_state(h_cold, w, cs)
    assert t_cold[0] == pytest.approx(230.0, abs=1e-12)
    assert liq_c[0] == pytest.approx(0.0)
    assert ice_c[0] == pytest.approx(500.0)

    # Half-melted phase plateau pinned at 273.15 K
    t_mix, liq_m, ice_m = thermal_state(np.array([250.0 * LATENT_HEAT_FUSION]), w, cs)
    assert t_mix[0] == pytest.approx(FREEZING_TEMP_K)
    assert liq_m[0] == pytest.approx(250.0)
    assert ice_m[0] == pytest.approx(250.0)


def test_clausius_clapeyron_is_strictly_increasing_with_temperature() -> None:
    temps = np.array([180.0, 220.0, 260.0, 273.15, 290.0, 310.0])
    qsat = saturation_specific_humidity(temps, 100_000.0)
    assert np.all(np.diff(qsat) > 0.0)
    assert np.all(qsat > 0.0)


def test_daily_insolation_normalizes_to_s0_over_4(fast_v2_config: PhysicsV2Config) -> None:
    params = build_parameters(fast_v2_config)
    for day in (0, 45, 90, 180, 270):
        sun = daily_insolation(params.x, day * DAY_SECONDS, fast_v2_config)
        assert float(np.mean(sun)) == pytest.approx(
            fast_v2_config["solar_constant"] / 4.0, rel=1e-12
        )
        assert np.all(sun >= 0.0)


def test_surface_albedo_separates_reservoir_ice_from_snow_cover(
    fast_v2_config: PhysicsV2Config,
) -> None:
    params = build_parameters(fast_v2_config)
    state = initial_state(fast_v2_config)
    # Warm bare city: albedo equals canyon albedo
    alb_warm = surface_albedo(state, params, fast_v2_config)
    assert np.allclose(alb_warm, params.albedo, atol=1e-12)

    # Freeze reservoir with zero snow: albedo shifts modestly (15% exposed reservoir at 0.35)
    frozen = state.copy()
    frozen[StateIndex.SURFACE_ENTHALPY] = surface_enthalpy(
        np.full_like(state[StateIndex.SURFACE_WATER], 240.0),
        state[StateIndex.SURFACE_WATER],
        params.cs,
    )
    alb_bare_ice = surface_albedo(frozen, params, fast_v2_config)
    assert np.all(alb_bare_ice > alb_warm)
    assert np.all(alb_bare_ice < 0.25)

    # Add thick snow blanket: albedo approaches snow_albedo_cold (0.80)
    snowy = frozen.copy()
    snowy[StateIndex.SNOW_WATER] = 100.0
    alb_snow = surface_albedo(snowy, params, fast_v2_config)
    assert np.all(alb_snow > 0.79)


def test_snow_partition_clamps_optical_snow_to_physical_ice(
    fast_v2_config: PhysicsV2Config,
) -> None:
    params = build_parameters(fast_v2_config)
    state = initial_state(fast_v2_config)
    state[StateIndex.SNOW_WATER] = 50.0  # warm surface has zero ice
    clamped = snow_partition(state, params)
    assert np.all(clamped[StateIndex.SNOW_WATER] == 0.0)


def test_grey_radiation_satisfies_exact_toa_surface_flux_closure(
    fast_v2_config: PhysicsV2Config,
) -> None:
    state = initial_state(fast_v2_config)
    rad = GreyRadiation(fast_v2_config)
    flux = rad(state, 90.0 * DAY_SECONDS)
    assert flux.shape == (5, state.shape[1], state.shape[2])
    assert np.allclose(flux[:3].sum(axis=0), flux[4] - flux[3], atol=1e-11, rtol=0.0)


def test_multiday_ssprk2_integration_conserves_energy_and_water_to_machine_precision(
    fast_v2_config: PhysicsV2Config,
) -> None:
    state = initial_state(fast_v2_config)
    baseline = inventories(state)
    rad = GreyRadiation(fast_v2_config)

    after, diag_int, bad, low, high, min_water = integrate_days(
        state, 0, fast_v2_config, rad, days=5
    )
    assert np.all(bad == 0)
    assert np.all(min_water >= 0.0)
    assert np.all(low >= fast_v2_config["temperature_min"])
    assert np.all(high <= fast_v2_config["temperature_max"])

    duration = 5 * DAY_SECONDS
    audit = verify_chunk(state, after, bad, fast_v2_config, baseline, duration, duration)
    assert audit.max_water_error_kg_m2 < 1e-12
    assert audit.max_interval_energy_residual_w_m2 < 1e-11
    assert audit.max_cumulative_energy_residual_w_m2 < 1e-11

    # Heated members must end warmer than their matched unheated controls
    params = build_parameters(fast_v2_config)
    (ts, _, _, _, _), _, _ = temperatures(after, params)
    assert float(ts[1].mean()) > float(ts[0].mean())
    assert float(ts[3].mean()) > float(ts[2].mean())
    assert diag_int.shape[0] == 17
