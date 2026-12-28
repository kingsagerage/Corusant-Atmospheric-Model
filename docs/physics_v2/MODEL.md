# Coruscant Physics V2 — Physical Model Formulation

Physics V2 is an idealized, strictly conserving zonal climate–hydrology model designed to test the radiative, thermal, and water-cycle behavior of a globally urbanized planet (ecumenopolis) without oceans.

## 1. Radiative Transfer (CliMT RRTMG)

- **Spectral solver:** `CliMT 0.31.0` wraps RRTMG spectral shortwave (14 bands) and longwave (16 bands) radiative transfer, called every 3 model hours (`10,800 s`).
- **Two-layer quadrature discretization:** 48 pressure levels (refined from 24 during qualification) discretize two prognostic isothermal bulk atmospheric layers (`75%` lower-layer mass, `25%` upper-layer mass). These are **radiation quadrature levels**, not 48 independently evolving dynamical layers.
- **Explicit interface-cap boundary:** Air interface temperatures are supplied explicitly with the lower-air temperature (not surface skin temperature) as the bottom atmospheric boundary. A fixed `0.01 Pa` cap on each side of the bulk-layer pressure split resolves the temperature discontinuity cleanly without artificial grid-dependent thermal ramps.
- **Deterministic clear/overcast weighting:** Clear-sky and overcast subcolumns are evaluated deterministically (no stochastic McICA sampling) and area-weighted by cloud fraction. Surface, lower-air, and upper-air radiative heating rates are computed strictly as divergences of the same interface fluxes used for TOA ASR and OLR (`rs + rl + ru == asr - olr`).
- **Insolation & trace gases:** Daily-mean seasonal insolation is normalized to `S0 / 4` (`1361 / 4 W/m²`), with RRTMG SW evaluated at a representative `60°` zenith angle and scaled linearly. Prescribed trace gases are `400 ppm CO₂` (sensitivity `200`/`800 ppm`), `1.8 ppm CH₄`, `0.33 ppm N₂O`, and `20.95% O₂`. Ozone and aerosols are omitted rather than borrowed from Earth climatologies.

## 2. Prognostic Cloud Condensate & Phase Enthalpy

- **Prognostic cloud reservoir:** Cloud condensate is integrated explicitly as part of total planetary water (`surface_water + column_vapor + cloud_condensate`).
- **Condensation and precipitation:** Condensation/evaporation relaxes lower-layer vapor toward Clausius–Clapeyron saturation over a `2-hour` (`7200 s`) timescale inside the lower-layer enthalpy reservoir, conserving total sensible + latent energy. Precipitation removes condensate on a `4-hour` (`14,400 s`) timescale and transfers identical mass and phase enthalpy to the surface.
- **Cloud area & microphysics:** Cloud area fraction follows `1 - exp(-condensate / 0.1 kg m⁻²)` with in-cloud water path equal to grid-mean condensate divided by cloud area. Effective droplet radius is `10 μm` (sensitivity `7.5`/`15 μm`) for liquid and `30 μm` for ice. Phase partition is inverted directly from enthalpy (supercooled liquid is omitted).

## 3. Urban Surface, Reservoirs, and Snow Optics

- **Three-layer urban thermal storage:** Surface, middle, and deep urban thermal stores evolve via conductive coupling (`gsm`, `gmd`), absorbing anthropogenic waste heat (`20`, `40`, or `60 W/m²` in heated runs; `0 W/m²` in matched controls).
- **Canyon shortwave trapping:** Bare urban albedo incorporates street-canyon multiple reflections via the sky-view factor `v = 1 / (sqrt(1 + (H/W)²) + H/W)`, darkening bare canyons to `0.157` (low-density residential), `0.121` (high-density residential), and `0.165` (commercial).
- **Separated reservoir ice vs. deposited snow:** Accessible surface water (initial `500 kg/m²`, sensitivity `100`/`1000 kg/m²`, plus `10 kg/m²` initial vapor) occupies an explicitly assumed `15%` exposed area (sensitivity `7.5%`/`30%`) with bare-ice albedo `0.35`. Frozen reservoir water cannot whiten the full urban canyon on its own.
- **Optical snowfall blanket:** Frozen precipitation builds a snow optical subset (`SNOW <= physical ice`) that can cover the full city: `snow_cover = 1 - exp(-snow / 10 kg m⁻²)`, with snow albedo transitioning linearly from `0.55` at melting (`273.15 K`) to `0.80` at `<= 263.15 K`. Melting removes snow coverage via surface enthalpy inversion, and sublimation removes snow proportionally.

## 4. Meridional Transport & Numerics

- Finite-volume spherical diffusion transports lower-layer enthalpy (including donor-cell vapor enthalpy advection), upper-layer enthalpy, and column vapor across equal-area latitude cell edges with strict global conservation.
- Time integration uses conservative two-stage SSPRK2 (Heun) in Float64, enforcing domain checks (temperature in `[140, 400] K`, non-negative water species, vapor mass fraction `<= 0.10`) at every stage.

## 5. Interpretation & Scientific Caveats

- This is an idealized zonally averaged two-layer climate–water model, **not** a 3D GCM or observational validation of a real or fictional planet.
- There is no longitude, diurnal cycle, Hadley/Walker dynamics, synoptic storms, ozone, aerosols, snow insulation, soot darkening, urban snow clearing, or active hydrological engineering/aqueduct return flow.
- Sensitivity variants bracket explicit structural assumptions; they are **not** statistical confidence intervals.
