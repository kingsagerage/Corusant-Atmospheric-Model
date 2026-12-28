"""Analytical limit and directional spectral reference checks for RRTMG."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coruscant_atmos.constants import STEFAN_BOLTZMANN, FluxIndex
from coruscant_atmos.io_utils import json_digest, sealed_read, sealed_save
from coruscant_atmos.physics_v2.archive import physics_source_digest
from coruscant_atmos.physics_v2.radiation import SpectralRadiation

FloatArray = NDArray[np.float64]


def qualify_physics(root: Path | str, config: Mapping[str, Any]) -> dict[str, Any]:
    """Run analytical blackbody, isothermal, reflection, and directional RRTMG checks."""
    key = json_digest(
        {
            "source": physics_source_digest(),
            "config": dict(config),
            "protocol": "rrtmg_explicit_interfaces_v4",
        }
    )
    path = Path(root) / "physical_checks" / f"{key}.json"
    try:
        old = sealed_read(path)
        if old.get("passed") and old.get("key") == key:
            print("SKIP spectral reference checks: matching verified results saved.", flush=True)
            return old
    except (OSError, ValueError):
        pass

    rad = SpectralRadiation(config)

    def _one(val: float) -> FloatArray:
        return np.array([val], dtype=np.float64)

    def _column(
        vapor: float = 15.0,
        cloud: float = 0.0,
        co2: float = 400.0,
        albedo: float = 0.15,
    ) -> dict[str, Any]:
        return rad.inputs(
            _one(288.0),
            _one(275.0),
            _one(225.0),
            _one(vapor),
            _one(cloud),
            _one(cloud),
            _one(albedo),
            _one(co2),
            _one(10.0),
        )

    s = _column(vapor=0.0, co2=0.0)
    s["surface_longwave_emissivity"][:] = 1.0
    for k in s:
        if k.startswith("mole_fraction_"):
            s[k][:] = 0.0

    dry = rad.solve(s, _one(340.25))[:, 0]
    _, boundary = rad.lw.array_call(s)
    blackbody = float(boundary["upwelling_longwave_flux_in_air"][0, 0])
    expected_blackbody = STEFAN_BOLTZMANN * 288.0**4

    s["air_temperature"][:] = 288.0
    s["air_temperature_on_interface_levels"][:] = 288.0
    _, isothermal = rad.lw.array_call(s)
    isothermal_up = isothermal["upwelling_longwave_flux_in_air"][:, 0].copy()
    isothermal_error = float(np.max(np.abs(isothermal_up - expected_blackbody)))

    s["surface_longwave_emissivity"][:] = 0.6
    _, reflecting = rad.lw.array_call(s)
    reflected_expected = 0.6 * blackbody + 0.4 * float(
        reflecting["downwelling_longwave_flux_in_air"][0, 0]
    )
    reflection_error = abs(
        float(reflecting["upwelling_longwave_flux_in_air"][0, 0]) - reflected_expected
    )

    clear = rad.solve(_column(), _one(340.25))[:, 0]
    wet = rad.solve(_column(vapor=30.0), _one(340.25))[:, 0]
    co2_hi = rad.solve(_column(co2=800.0), _one(340.25))[:, 0]
    cloudy = rad.solve(_column(cloud=0.1), _one(340.25))[:, 0]
    bright = rad.solve(_column(albedo=0.8), _one(340.25))[:, 0]
    night = rad.solve(_column(), _one(0.0))[:, 0]

    def _grid_columns(solver: SpectralRadiation) -> dict[str, Any]:
        def _arr(vals: list[float]) -> FloatArray:
            return np.asarray(vals, dtype=np.float64)

        return solver.inputs(
            _arr([288.0, 295.0, 320.0]),
            _arr([275.0, 280.0, 290.0]),
            _arr([225.0, 235.0, 240.0]),
            _arr([15.0, 10.0, 30.0]),
            _arr([0.0, 0.1, 0.1]),
            _arr([0.0, 0.1, 0.1]),
            _arr([0.15, 0.2, 0.2]),
            _arr([400.0, 400.0, 800.0]),
            _arr([10.0, 10.0, 10.0]),
        )

    solar = np.full(3, 340.25, dtype=np.float64)
    coarse = rad.solve(_grid_columns(rad), solar)
    finer = SpectralRadiation({**config, "radiation_levels": 2 * int(config["radiation_levels"])})
    fine = finer.solve(_grid_columns(finer), solar)
    thin = SpectralRadiation(config)
    thin.interface_cap_pa = rad.interface_cap_pa / 2.0
    thin_flux = thin.solve(_grid_columns(thin), solar)

    grid_error = float(np.max(np.abs(coarse - fine)))
    cap_error = float(np.max(np.abs(coarse - thin_flux)))

    olr_idx = FluxIndex.OUTGOING_LONGWAVE
    asr_idx = FluxIndex.ABSORBED_SOLAR
    checks: dict[str, bool] = {
        "surface_blackbody": abs(blackbody - expected_blackbody) < 0.1,
        "isothermal_blackbody": isothermal_error < 0.1,
        "surface_emission_and_reflection": reflection_error < 1e-5,
        "fixed_column_vertical_refinement": grid_error < 2.0,
        "interface_cap_refinement": cap_error < 0.01,
        "water_vapor_reduces_clear_sky_olr": bool(wet[olr_idx] < clear[olr_idx]),
        "co2_reduces_clear_sky_olr": bool(co2_hi[olr_idx] < clear[olr_idx]),
        "condensate_reflects_sunlight": bool(cloudy[asr_idx] < clear[asr_idx]),
        "brighter_surface_reduces_absorption": bool(bright[asr_idx] < clear[asr_idx]),
        "no_solar_energy_at_night": bool(abs(night[asr_idx]) < 1e-10),
        "clear_column_broad_sanity_range": bool(
            100.0 < clear[olr_idx] < 400.0 and 100.0 < clear[asr_idx] < 340.25
        ),
    }

    report: dict[str, Any] = {
        "key": key,
        "passed": all(checks.values()),
        "checks": checks,
        "boundary_metrics": {
            "expected_blackbody_w_m2": expected_blackbody,
            "surface_upwelling_w_m2": blackbody,
            "isothermal_max_error_w_m2": isothermal_error,
            "surface_reflection_error_w_m2": reflection_error,
            "fixed_column_grid_max_flux_difference_w_m2": grid_error,
            "interface_cap_max_flux_difference_w_m2": cap_error,
        },
        "reference_fluxes": {
            name: arr.tolist()
            for name, arr in {
                "dry_background": dry,
                "clear": clear,
                "wet": wet,
                "doubled_co2": co2_hi,
                "cloudy": cloudy,
                "bright": bright,
                "night": night,
            }.items()
        },
        "scope": (
            "Analytical limit and directional spectral response checks, "
            "NOT observational validation of the two-layer planet."
        ),
    }
    sealed_save(path, report)
    if not report["passed"]:
        failed = ", ".join(k for k, v in checks.items() if not v)
        raise RuntimeError(
            f"Spectral reference checks failed ({failed}); production blocked. See {path}"
        )
    print("Spectral reference checks passed; numerical refinements still required.", flush=True)
    return report
