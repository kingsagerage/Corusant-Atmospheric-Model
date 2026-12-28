"""Radiative transfer backends: CliMT RRTMG spectral radiation and explicit grey closure.

``SpectralRadiation`` wraps CliMT 0.31.0 RRTMG (deterministic clear/overcast subcolumns,
no stochastic McICA, no silent grey fallback). ``GreyRadiation`` is an explicit,
separate two-layer grey-atmosphere backend intended solely for fast local unit tests,
CI conservation checks, and educational comparisons when CliMT/Fortran is unavailable.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from coruscant_atmos.constants import (
    LATENT_HEAT_FUSION,
    LATENT_HEAT_VAPORIZATION,
    SPECIFIC_HEAT_VAPOR,
    STEFAN_BOLTZMANN,
    FluxIndex,
    StateIndex,
)
from coruscant_atmos.physics_v2.solver import (
    build_parameters,
    daily_insolation,
    surface_albedo,
    temperatures,
    thermal_state,
)

FloatArray = NDArray[np.float64]


class RadiationBackend(Protocol):
    """Protocol implemented by radiative transfer solvers returning ``(5, M, L)`` fluxes."""

    def __call__(self, state: FloatArray, seconds: float) -> FloatArray:
        """Return ``(rs, rl, ru, olr, asr)`` in W m^-2 with exact ``rs + rl + ru == asr - olr``."""
        ...


class SpectralRadiation:
    """CliMT 0.31.0 RRTMG spectral radiation with deterministic clear/overcast subcolumns."""

    interface_cap_pa: float = 0.01

    def __init__(self, config: Mapping[str, Any]) -> None:
        import climt

        self.config = dict(config)
        self.p = build_parameters(config)
        self.lw = climt.RRTMGLongwave(
            mcica=False,
            cloud_overlap_method="maximum",
            cloud_optical_properties="liquid_and_ice_clouds",
            calculate_interface_temperature=False,
        )
        self.sw = climt.RRTMGShortwave(
            mcica=False,
            cloud_overlap_method="maximum",
            ignore_day_of_year=True,
            cloud_optical_properties="liquid_and_ice_clouds",
        )
        self.nz: int = int(config["radiation_levels"])
        self.split: int = 3 * self.nz // 4

    def inputs(
        self,
        ts: FloatArray,
        tl: FloatArray,
        tu: FloatArray,
        vapor: FloatArray,
        condensate: FloatArray,
        cloud_liquid: FloatArray,
        albedo: FloatArray,
        co2: FloatArray,
        droplet: FloatArray,
    ) -> dict[str, Any]:
        """Construct the explicit-interface CliMT RRTMG state dictionary."""
        c = self.config
        n = ts.size
        k = self.split
        sizes = {
            "mid_levels": self.nz,
            "interface_levels": self.nz + 1,
            "*": n,
            "num_longwave_bands": 16,
            "num_shortwave_bands": 14,
            "num_ecmwf_aerosols": 6,
        }
        props = {**self.lw.input_properties, **self.sw.input_properties}
        state_dict: dict[str, Any] = {
            key: np.zeros(tuple(sizes[d] for d in prop["dims"]), dtype=np.float64)
            for key, prop in props.items()
        }
        state_dict["time"] = datetime(2000, 1, 1)
        boundary = c["pressure"] * (1.0 - c["lower_air_mass_fraction"])
        cap = self.interface_cap_pa
        edge = np.r_[
            np.linspace(c["pressure"], boundary + cap, k),
            boundary,
            boundary - cap,
            np.geomspace(boundary - cap, 10.0, self.nz - k)[1:],
        ]
        state_dict["air_pressure_on_interface_levels"][:] = edge[:, None] / 100.0
        state_dict["air_pressure"][:] = (0.5 * (edge[:-1] + edge[1:]))[:, None] / 100.0
        state_dict["air_temperature"][:k] = tl
        state_dict["air_temperature"][k:] = tu
        state_dict["air_temperature_on_interface_levels"][:k] = tl
        state_dict["air_temperature_on_interface_levels"][k] = 0.5 * (tl + tu)
        state_dict["air_temperature_on_interface_levels"][k + 1 :] = tu
        state_dict["surface_temperature"][:] = ts
        lower_mass = (c["pressure"] - boundary) / c["gravity"]
        state_dict["specific_humidity"][:k] = vapor / (lower_mass + vapor)

        for name, val in (
            ("carbon_dioxide", co2 * 1e-6),
            ("methane", c["methane_ppm"] * 1e-6),
            ("nitrous_oxide", c["nitrous_oxide_ppm"] * 1e-6),
            ("oxygen", c["oxygen_mole_fraction"]),
        ):
            state_dict[f"mole_fraction_of_{name}_in_air"][:] = val

        state_dict["surface_longwave_emissivity"][:] = c["surface_emissivity"]
        for name in state_dict:
            if name.startswith("surface_albedo_for_"):
                state_dict[name][:] = albedo
        state_dict["zenith_angle"][:] = np.pi / 3.0
        state_dict["flux_adjustment_for_earth_sun_distance"][...] = 1.0
        state_dict["cloud_water_droplet_radius"][:] = droplet
        state_dict["cloud_ice_particle_size"][:] = c["cloud_ice_radius_um"]

        layer = int(np.argmin(np.abs(0.5 * (edge[:-1] + edge[1:]) - 0.7 * c["pressure"])))
        cloudy = condensate > 0.0
        state_dict["cloud_area_fraction_in_atmosphere_layer"][layer] = cloudy.astype(float)
        state_dict["mass_content_of_cloud_liquid_water_in_atmosphere_layer"][layer] = (
            1000.0 * cloud_liquid
        )
        state_dict["mass_content_of_cloud_ice_in_atmosphere_layer"][layer] = 1000.0 * (
            condensate - cloud_liquid
        )
        return state_dict

    def solve(self, state_dict: dict[str, Any], sun: FloatArray) -> FloatArray:
        """Execute RRTMG LW/SW and return ``(rs, rl, ru, olr, asr)`` with strict closure check."""
        _, lw = self.lw.array_call(state_dict)
        _, sw = self.sw.array_call(state_dict)
        ldn = lw["downwelling_longwave_flux_in_air"]
        lup = lw["upwelling_longwave_flux_in_air"]
        sdn = sw["downwelling_shortwave_flux_in_air"]
        sup = sw["upwelling_shortwave_flux_in_air"]
        if np.any(sdn[-1] <= 0.0):
            raise RuntimeError("RRTMG returned invalid incoming solar flux")
        scale = sun / sdn[-1]
        short = (sdn - sup) * scale[None, :]
        longwave = ldn - lup
        net = short + longwave
        k = self.split
        result: FloatArray = np.stack(
            [net[0], net[k] - net[0], net[-1] - net[k], lup[-1] - ldn[-1], short[-1]]
        )
        if not np.isfinite(result).all():
            raise RuntimeError("Nonfinite spectral radiation; no grey fallback allowed")
        if not np.allclose(
            result[FluxIndex.SURFACE_NET : FluxIndex.OUTGOING_LONGWAVE].sum(axis=0),
            result[FluxIndex.ABSORBED_SOLAR] - result[FluxIndex.OUTGOING_LONGWAVE],
            atol=1e-8,
            rtol=0.0,
        ):
            raise RuntimeError("Spectral atmosphere/surface/TOA flux divergence mismatch")
        return result

    def __call__(self, state: FloatArray, seconds: float) -> FloatArray:
        """Evaluate deterministic clear/overcast area-weighted RRTMG fluxes."""
        c = self.config
        p = self.p
        (ts, _, _, tl, tu), _, _ = temperatures(state, p)
        _, liq, _ = thermal_state(
            state[StateIndex.LOWER_AIR_ENERGY]
            - state[StateIndex.COLUMN_VAPOR] * (LATENT_HEAT_FUSION + LATENT_HEAT_VAPORIZATION),
            state[StateIndex.CLOUD_CONDENSATE],
            p.clower + state[StateIndex.COLUMN_VAPOR] * SPECIFIC_HEAT_VAPOR,
        )
        frac = -np.expm1(
            -np.maximum(state[StateIndex.CLOUD_CONDENSATE], 0.0) / c["cloud_cover_water"]
        )
        denom = np.maximum(frac, 1e-12)
        shape = ts.shape
        n = ts.size

        def _twice(arr: Any) -> FloatArray:
            return np.tile(np.broadcast_to(arr, shape).reshape(-1), 2)

        condensate = np.r_[np.zeros(n), (state[StateIndex.CLOUD_CONDENSATE] / denom).reshape(-1)]
        liquid = np.r_[np.zeros(n), (liq / denom).reshape(-1)]
        state_dict = self.inputs(
            _twice(ts),
            _twice(tl),
            _twice(tu),
            _twice(state[StateIndex.COLUMN_VAPOR]),
            condensate,
            liquid,
            _twice(surface_albedo(state, p, c)),
            _twice(c["co2_ppm"] * p.co2_scale),
            _twice(c["cloud_droplet_radius_um"] * p.droplet_scale),
        )
        sun = _twice(daily_insolation(p.x, seconds, c))
        flux = self.solve(state_dict, sun)
        f = frac.reshape(-1)
        blended: FloatArray = (flux[:, :n] * (1.0 - f) + flux[:, n:] * f).reshape((5, *shape))
        return blended


class GreyRadiation:
    """Explicit two-layer grey-radiation closure for fast local testing & education.

    This is NEVER invoked as an automatic fallback for ``SpectralRadiation``.
    It preserves exact ``rs + rl + ru == asr - olr`` flux closure.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        dry_optical_depth: float = 0.85,
        vapor_opacity: float = 0.025,
        cloud_optical_depth: float = 0.50,
        clear_sw_reflection: float = 0.12,
        cloud_sw_reflection: float = 0.35,
        atmospheric_sw_absorption: float = 0.08,
    ) -> None:
        self.config = dict(config)
        self.p = build_parameters(config)
        self.dry_optical_depth = dry_optical_depth
        self.vapor_opacity = vapor_opacity
        self.cloud_optical_depth = cloud_optical_depth
        self.clear_sw_reflection = clear_sw_reflection
        self.cloud_sw_reflection = cloud_sw_reflection
        self.atmospheric_sw_absorption = atmospheric_sw_absorption

    def __call__(self, state: FloatArray, seconds: float) -> FloatArray:
        """Evaluate closed-form two-layer grey LW/SW fluxes."""
        c = self.config
        p = self.p
        (ts, _, _, tl, tu), _, _ = temperatures(state, p)
        sun = daily_insolation(p.x, seconds, c)[None, :]
        albedo = surface_albedo(state, p, c)
        cloud_frac = -np.expm1(
            -np.maximum(state[StateIndex.CLOUD_CONDENSATE], 0.0) / c["cloud_cover_water"]
        )

        # Shortwave
        atm_reflect = np.clip(
            self.clear_sw_reflection + self.cloud_sw_reflection * cloud_frac, 0.0, 0.95
        )
        entered = sun * (1.0 - atm_reflect)
        sw_atm = entered * self.atmospheric_sw_absorption
        sw_lower = 0.7 * sw_atm
        sw_upper = 0.3 * sw_atm
        sw_surf = (entered - sw_atm) * (1.0 - albedo)
        asr = sw_surf + sw_lower + sw_upper

        # Longwave (two grey layers + reflecting surface)
        co2_eff = c["co2_ppm"] * p.co2_scale
        dry = self.dry_optical_depth * (1.0 + 0.15 * np.log(co2_eff / 400.0))
        wet = self.vapor_opacity * np.maximum(state[StateIndex.COLUMN_VAPOR], 0.0)
        cld = self.cloud_optical_depth * cloud_frac
        tau_lower = 0.75 * dry + 0.85 * wet + 0.80 * cld
        tau_upper = 0.25 * dry + 0.15 * wet + 0.20 * cld
        el = -np.expm1(-tau_lower)
        eu = -np.expm1(-tau_upper)
        es = float(c["surface_emissivity"])

        bl = STEFAN_BOLTZMANN * tl**4
        bu = STEFAN_BOLTZMANN * tu**4
        dl = el * bl + (1.0 - el) * eu * bu
        us = es * STEFAN_BOLTZMANN * ts**4 + (1.0 - es) * dl
        ul_up = (1.0 - el) * us + el * bl
        olr = (1.0 - eu) * ul_up + eu * bu

        lw_surf = dl - us
        lw_lower = us + eu * bu - dl - ul_up
        lw_upper = ul_up - olr - eu * bu

        rs = sw_surf + lw_surf
        rl = sw_lower + lw_lower
        ru = sw_upper + lw_upper
        result: FloatArray = np.stack([rs, rl, ru, olr, asr])
        return result
