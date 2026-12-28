"""Unit tests for SpectralRadiation and qualify_physics using a deterministic mock CliMT backend."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from numpy.typing import NDArray

from coruscant_atmos.constants import DAY_SECONDS, STEFAN_BOLTZMANN, FluxIndex
from coruscant_atmos.physics_v2.checks import qualify_physics
from coruscant_atmos.physics_v2.config import PhysicsV2Config
from coruscant_atmos.physics_v2.radiation import SpectralRadiation
from coruscant_atmos.physics_v2.solver import initial_state

FloatArray = NDArray[np.float64]


def _build_fake_climt(*, break_closure: bool = False, emit_nan: bool = False) -> types.ModuleType:
    """Create a lightweight, physically consistent mock ``climt`` module for unit testing."""
    mod = types.ModuleType("climt")

    class _FakeRRTMGLongwave:
        input_properties: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
            "air_pressure_on_interface_levels": {"dims": ("interface_levels", "*")},
            "air_pressure": {"dims": ("mid_levels", "*")},
            "air_temperature": {"dims": ("mid_levels", "*")},
            "air_temperature_on_interface_levels": {"dims": ("interface_levels", "*")},
            "surface_temperature": {"dims": ("*",)},
            "specific_humidity": {"dims": ("mid_levels", "*")},
            "mole_fraction_of_carbon_dioxide_in_air": {"dims": ("mid_levels", "*")},
            "mole_fraction_of_methane_in_air": {"dims": ("mid_levels", "*")},
            "mole_fraction_of_nitrous_oxide_in_air": {"dims": ("mid_levels", "*")},
            "mole_fraction_of_oxygen_in_air": {"dims": ("mid_levels", "*")},
            "surface_longwave_emissivity": {"dims": ("*",)},
            "cloud_area_fraction_in_atmosphere_layer": {"dims": ("mid_levels", "*")},
            "mass_content_of_cloud_liquid_water_in_atmosphere_layer": {"dims": ("mid_levels", "*")},
            "mass_content_of_cloud_ice_in_atmosphere_layer": {"dims": ("mid_levels", "*")},
            "cloud_water_droplet_radius": {"dims": ("mid_levels", "*")},
            "cloud_ice_particle_size": {"dims": ("mid_levels", "*")},
        }

        def __init__(self, **_kwargs: Any) -> None:
            pass

        def array_call(self, state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, FloatArray]]:
            p_int = state["air_pressure_on_interface_levels"]
            n_int, n_col = p_int.shape
            n_mid = n_int - 1
            t_mid = state["air_temperature"]
            ts = state["surface_temperature"]
            eps = state["surface_longwave_emissivity"]
            q = state["specific_humidity"]
            co2 = state["mole_fraction_of_carbon_dioxide_in_air"]
            cloud_l = state["mass_content_of_cloud_liquid_water_in_atmosphere_layer"]
            cloud_i = state["mass_content_of_cloud_ice_in_atmosphere_layer"]

            # Pressure-weighted optical depth per layer (grid-resolution invariant)
            dp_frac = np.abs(np.diff(p_int, axis=0)) / np.maximum(p_int[0:1, :], 1e-6)
            tau_layer = dp_frac * (0.25 + 60.0 * q + 500.0 * co2) + 0.002 * (cloud_l + cloud_i)
            trans = np.exp(-tau_layer)
            planck = STEFAN_BOLTZMANN * t_mid**4

            # Downwelling from TOA (top index = n_mid) down to surface (index = 0)
            ldn = np.zeros((n_int, n_col), dtype=np.float64)
            for k in range(n_mid - 1, -1, -1):
                ldn[k] = ldn[k + 1] * trans[k] + (1.0 - trans[k]) * planck[k]

            # Upwelling from surface (including reflected LW) up to TOA
            lup = np.zeros((n_int, n_col), dtype=np.float64)
            lup[0] = eps * STEFAN_BOLTZMANN * ts**4 + (1.0 - eps) * ldn[0]
            for k in range(n_mid):
                lup[k + 1] = lup[k] * trans[k] + (1.0 - trans[k]) * planck[k]

            if emit_nan:
                lup[-1, 0] = np.nan
            return {}, {
                "downwelling_longwave_flux_in_air": ldn,
                "upwelling_longwave_flux_in_air": lup,
            }

    class _FakeRRTMGShortwave:
        input_properties: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
            "surface_albedo_for_direct_shortwave": {"dims": ("*",)},
            "surface_albedo_for_diffuse_shortwave": {"dims": ("*",)},
            "zenith_angle": {"dims": ("*",)},
            "flux_adjustment_for_earth_sun_distance": {"dims": ("*",)},
        }

        def __init__(self, **_kwargs: Any) -> None:
            pass

        def array_call(self, state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, FloatArray]]:
            p_int = state["air_pressure_on_interface_levels"]
            n_int, n_col = p_int.shape
            albedo = state["surface_albedo_for_direct_shortwave"]
            cloud_total = (
                state["mass_content_of_cloud_liquid_water_in_atmosphere_layer"]
                + state["mass_content_of_cloud_ice_in_atmosphere_layer"]
            ).sum(axis=0)
            cloud_refl = np.clip(0.35 * (1.0 - np.exp(-cloud_total / 50.0)), 0.0, 0.7)

            sdn = np.full((n_int, n_col), 680.0, dtype=np.float64)
            # Attenuate slightly toward surface
            p_norm = p_int / np.maximum(p_int[0:1, :], 1e-6)
            sdn = 680.0 * (1.0 - 0.08 * p_norm) * (1.0 - cloud_refl[None, :])
            sdn[-1, :] = 680.0

            sup_surf = albedo * sdn[0]
            sup = sup_surf[None, :] * (1.0 - 0.05 * (1.0 - p_norm)) + 680.0 * cloud_refl[None, :]
            sup[0, :] = sup_surf
            if break_closure:
                sup[-1, :] += 50.0
            return {}, {
                "downwelling_shortwave_flux_in_air": sdn,
                "upwelling_shortwave_flux_in_air": sup,
            }

    mod.RRTMGLongwave = _FakeRRTMGLongwave  # type: ignore[attr-defined]
    mod.RRTMGShortwave = _FakeRRTMGShortwave  # type: ignore[attr-defined]
    return mod


def test_spectral_radiation_inputs_solve_and_call_closure(
    monkeypatch: pytest.MonkeyPatch, fast_v2_config: PhysicsV2Config
) -> None:
    monkeypatch.setitem(sys.modules, "climt", _build_fake_climt())
    rad = SpectralRadiation(fast_v2_config)
    state = initial_state(fast_v2_config)
    flux = rad(state, 90.0 * DAY_SECONDS)

    assert flux.shape == (5, state.shape[1], state.shape[2])
    assert np.all(np.isfinite(flux))
    assert np.allclose(
        flux[FluxIndex.SURFACE_NET : FluxIndex.OUTGOING_LONGWAVE].sum(axis=0),
        flux[FluxIndex.ABSORBED_SOLAR] - flux[FluxIndex.OUTGOING_LONGWAVE],
        atol=1e-8,
    )


def test_spectral_radiation_rejects_nonfinite_and_invalid_solar(
    monkeypatch: pytest.MonkeyPatch, fast_v2_config: PhysicsV2Config
) -> None:
    monkeypatch.setitem(sys.modules, "climt", _build_fake_climt(emit_nan=True))
    rad_nan = SpectralRadiation(fast_v2_config)
    state = initial_state(fast_v2_config)
    with pytest.raises(RuntimeError, match="Nonfinite spectral radiation"):
        rad_nan(state, 0.0)

    monkeypatch.setitem(sys.modules, "climt", _build_fake_climt())
    rad = SpectralRadiation(fast_v2_config)
    col = rad.inputs(
        np.array([288.0]),
        np.array([275.0]),
        np.array([225.0]),
        np.array([10.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.15]),
        np.array([400.0]),
        np.array([10.0]),
    )
    # Force invalid zero incoming solar at TOA
    orig_array_call = rad.sw.array_call

    def _zero_toa(s: dict[str, Any]) -> tuple[dict[str, Any], dict[str, FloatArray]]:
        diag, out = orig_array_call(s)
        out["downwelling_shortwave_flux_in_air"][-1, :] = 0.0
        return diag, out

    rad.sw.array_call = _zero_toa
    with pytest.raises(RuntimeError, match="invalid incoming solar flux"):
        rad.solve(col, np.array([340.25]))


def test_qualify_physics_passes_caches_and_blocks_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fast_v2_config: PhysicsV2Config
) -> None:
    monkeypatch.setitem(sys.modules, "climt", _build_fake_climt())
    report = qualify_physics(tmp_path, fast_v2_config)
    assert report["passed"] is True
    assert all(report["checks"].values())

    # Second call hits sealed cache cleanly
    cached = qualify_physics(tmp_path, fast_v2_config)
    assert cached["key"] == report["key"]
    assert cached["passed"] is True

    # Failure case: break blackbody check by forcing high surface emissivity mismatch
    bad_climt = _build_fake_climt()
    orig_lw = bad_climt.RRTMGLongwave.array_call

    def _broken_lw(
        self: Any, state: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, FloatArray]]:
        diag, out = orig_lw(self, state)
        out["upwelling_longwave_flux_in_air"][0, :] *= 0.5
        return diag, out

    bad_climt.RRTMGLongwave.array_call = _broken_lw
    monkeypatch.setitem(sys.modules, "climt", bad_climt)
    with pytest.raises(RuntimeError, match="Spectral reference checks failed"):
        qualify_physics(tmp_path / "fail_root", fast_v2_config)
