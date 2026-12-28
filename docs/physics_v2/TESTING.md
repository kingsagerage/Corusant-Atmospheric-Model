# Coruscant Physics V2 — Verification, Qualification & Testing

Every Physics V2 campaign passes three distinct layers of verification: analytical/directional spectral reference checks, two-year numerical refinement gates, and per-chunk global conservation audits.

## 1. Spectral Reference Checks (`qualify_physics`)

Before any time integration begins, [`coruscant_atmos.physics_v2.checks.qualify_physics`](../../src/coruscant_atmos/physics_v2/checks.py) verifies fixed-column RRTMG behavior and writes a SHA-256-sealed report:

1. **Surface blackbody emission:** Emissivity-1.0 surface upwelling matches `sigma * T^4` within `0.1 W/m²` (accounting for RRTMG finite spectral coverage and Planck quadrature; dry-air/nitrogen continuum remains present in RRTMG).
2. **Isothermal blackbody column:** Isothermal atmosphere upwelling matches `sigma * T^4` within `0.1 W/m²`.
3. **Surface LW emission & reflection:** Emissivity-0.6 surface matches `0.6 * B + 0.4 * L_down` within `1e-5 W/m²`.
4. **Fixed-column vertical refinement:** Doubling radiation quadrature levels changes fluxes by `< 2.0 W/m²`.
5. **Interface-cap refinement:** Halving the `0.01 Pa` layer-split cap changes fluxes by `< 0.01 W/m²`.
6. **Directional radiative responses:** Increasing water vapor or CO₂ reduces clear-sky OLR; adding cloud condensate or brightening the surface reduces ASR; zero insolation yields `|ASR| < 1e-10 W/m²`.
7. **Exact flux divergence closure:** Every `SpectralRadiation.solve` call asserts `|rs + rl + ru - (asr - olr)| <= 1e-8 W/m²` with no silent grey fallback.

These checks verify radiative bookkeeping and directional physics; they are **not** observational validation of a planetary climate.

## 2. Two-Year Numerical Refinement Gates (`qualify_numerics`)

[`coruscant_atmos.physics_v2.runner.qualify_numerics`](../../src/coruscant_atmos/physics_v2/runner.py) runs five 2-year central-variant experiments (`reference`, `double_radiation_levels`, `half_dt`, `double_latitude`, `half_radiation_interval`) and checks final-year monthly diagnostics against strict acceptance thresholds:

| Metric | Acceptance Threshold |
|---|---:|
| Max monthly global surface temperature difference | `<= 0.5 K` |
| Zonal surface temperature RMS difference | `<= 1.0 K` |
| Mean surface water difference | `<= 5.0 kg/m²` |
| Max monthly global ASR difference | `<= 2.0 W/m²` |
| Max monthly global OLR difference | `<= 2.0 W/m²` |
| Max monthly global cloud condensate difference | `<= 0.05 kg/m²` |

In the production Colab campaign, initial 24-level / 72-band runs failed refinement gates and automatically promoted production to **48 radiation levels**, **144 latitude bands**, and **`dt = 450 s`** without loosening any threshold.

## 3. Conservation & Checkpoint Integrity Gates

Every accepted 1-day (or 5-day) integration chunk is verified by `verify_chunk()` before atomic commit:

- **Total water conservation:** `|W - W_0| <= 1e-8 * max(W_0, 1.0 kg/m²)`
- **Energy conservation:** `|(E - E_0) - (EXT - EXT_0)| <= 1.0 J/m² + 1e-5 W/m² * elapsed_seconds`
- **Achieved century bounds (78 scenarios × 100 years, see [`results/physics_v2_rrtmg/provenance.json`](../../results/physics_v2_rrtmg/provenance.json)):**
  - Max cumulative energy residual gate fraction: `2.65 × 10⁻⁷` (`< 2.7 × 10⁻¹² W/m²`)
  - Max water inventory gate fraction: `2.37 × 10⁻⁴` (`< 1.4 × 10⁻⁹ kg/m²`)
- **Archive integrity:** Every commit, checkpoint `.npz`, and monthly mean `.npz` is atomically written (`fsync` + `os.replace`) and SHA-256 verified. Damaged tail commits trigger automatic recovery to the newest valid checkpoint with a persisted `recovery_report.json`.

## 4. Automated Local Test Suite (`pytest`)

Run the full local unit, conservation, archive-recovery, mock-RRTMG, diagnostics, and CLI test suite with:

```bash
pip install -e ".[dev]"
pytest --cov=coruscant_atmos --cov-report=term-missing
ruff check src tests scripts
ruff format --check src tests scripts
mypy src tests scripts
coruscant verify-results
```
