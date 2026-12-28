# Coruscant Physics V2 (RRTMG) — Overview

Physics V2 is the Phase 3 climate modeling campaign of the Coruscant Atmospheric Model study: a **78-scenario, 100-year (36,000-day)** coupled energy–water–radiation experiment using **CliMT 0.31.0 RRTMG** spectral shortwave/longwave radiative transfer, prognostic cloud condensate, and separated urban-reservoir ice vs. deposited snowfall optics.

No temperature target, fitted warming offset, or relaxation toward Earth climatology is used.

## Production Configuration

After failing the initial 24-level and 72-band two-year numerical refinement gates, production was automatically promoted (without loosening acceptance thresholds) to:

- **Horizontal grid:** 144 equal-area latitude bands (`x = sin(lat)`)
- **Vertical radiation quadrature:** 48 pressure levels discretizing two prognostic isothermal atmospheric layers (`75%` lower, `25%` upper)
- **Timestep & radiation cadence:** `dt = 450 s` (SSPRK2 / Heun), RRTMG evaluated every `10,800 s` (3 model hours)
- **Orbit & insolation:** Circular 360-day year, `23.44°` obliquity, `1361 W/m²` solar constant
- **Ensemble size:** 3 urban archetypes × 13 assumption variants × 2 forcing states (`control` / `heated`) = **78 simultaneous scenarios**

## Package & CLI Entrypoints

The reusable Python implementation lives under [`src/coruscant_atmos/physics_v2/`](../../src/coruscant_atmos/physics_v2/):

- `config.py` — `PhysicsV2Config`, `UrbanSurface`, `ScenarioMember`, CFL & parameter validation
- `solver.py` — NumPy/JAX SSPRK2 solver, enthalpy/phase inversion, conservation audits
- `radiation.py` — `SpectralRadiation` (CliMT RRTMG) and explicit `GreyRadiation` test backend
- `checks.py` — Analytical blackbody, isothermal, reflection, and directional spectral checks
- `archive.py` — Atomic, SHA-256-checksummed, self-recovering checkpoint and monthly archive
- `runner.py` — `ComputeBudget`, two-year numerical refinement qualification, and resumable local runner
- `diagnostics.py` — CSV loaders, bifurcation detection, V1-vs-V2 campaign comparison, manifest checks, and plotting

The original Colab execution and diagnostic notebooks are preserved under [`notebooks/`](../../notebooks/):
- [`notebooks/02_Coruscant_PHYSICS_V2_RRTMG.ipynb`](../../notebooks/02_Coruscant_PHYSICS_V2_RRTMG.ipynb)
- [`notebooks/03_Coruscant_PHYSICS_V2_Diagnostics.ipynb`](../../notebooks/03_Coruscant_PHYSICS_V2_Diagnostics.ipynb)

## Related Documentation

- [MODEL.md](MODEL.md) — Physical closures, radiative interface discretization, hydrology, and caveats
- [TESTING.md](TESTING.md) — Spectral reference checks, two-year refinement gates, conservation tolerances, and test coverage

## Primary References

- CliMT RRTMG interface and cloud optics: <https://climt.readthedocs.io/en/latest/rrtmg_clouds.html>
- Pinned distribution: <https://pypi.org/project/climt/0.31.0/>
- RRTMG continuum source: <https://github.com/CliMT/climt/blob/v0.31.0/climt/_lib/rrtmg_lw/rrtmg_lw_taumol.f90>
- RRTMG upstream repositories: <https://github.com/AER-RC/RRTMG_LW> and <https://github.com/AER-RC/RRTMG_SW>
- CLM5 Technical Note (motivating separate snow vs. bare-ice surface optics): <https://www.cesm.ucar.edu/models/cesm2/land/CLM50_Tech_Note.pdf>
