# Coruscant Atmospheric Model — Climate Physics of an Ecumenopolis

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Typing: mypy strict](https://img.shields.io/badge/typing-mypy%20strict-2A6DB2)](pyproject.toml)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)](pyproject.toml)
[![Tests: pytest](https://img.shields.io/badge/tests-75%20passed%20%7C%2095%25%20cov-2EA043)](tests/)
[![CI](https://github.com/kingsagerage/Corusant-Atmospheric-Model/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

What actually happens to the climate of an Earth-sized **ecumenopolis**—a planet-wide city like Star Wars' Coruscant, covered edge-to-edge in buildings, roofs, and street canyons, with **no open oceans**, finite urban water reservoirs, and **500×–1,500× modern humanity's anthropogenic waste heat**?

This repository provides both:
1. A **strictly typed, modular, test-verified Python package and CLI** ([`src/coruscant_atmos/`](src/coruscant_atmos/), `coruscant` CLI, standalone wrappers in [`scripts/`](scripts/), and 75 `pytest` tests at 95% coverage) for simulating, verifying, comparing, and plotting ecumenopolis climates.
2. The complete **experimentation notebooks, Julia 3D prototype, verification evidence, and 100-year simulation datasets** from a three-phase climate modeling study culminating in **Physics V2**: a **78-scenario, 100-year (36,000-day)** coupled energy–water–radiation campaign using real spectral radiative transfer (**RRTMG** via `CliMT 0.31.0`), prognostic cloud condensate, and separated urban-reservoir ice vs. snowfall optics.

> **Headline Finding:** Contrary to the popular sci-fi assumption that a planet-wide city pumping out 20–60 W/m² of waste heat would bake into a runaway urban heat island, **76 of 78 RRTMG century scenarios collapse into a frozen, hyper-arid Snowball Ecumenopolis (−41 °C to −79 °C)**—*except* when the planet has **less** water. Reducing the planetary water inventory from 500 kg/m² to **100 kg/m²** allows polar cold traps to starve the sunlit tropics of bright snow, triggering a **+70 K to +75 K climate bifurcation** that flips a high-density or commercial ecumenopolis into a **temperate, habitable +8.7 °C to +13.3 °C world**.

**Contents:** [Quickstart & CLI](#python-package-cli--testing) · [Key Scientific Findings](#key--surprising-findings-about-ecumenopolises) · [Modeling Phases](#evolution-of-the-three-modeling-phases) · [Parameters](#urban-surface--experimental-parameters-physics-v2) · [Caveats](#important-scientific-caveats--model-limitations) · [Repository Structure](#repository-structure) · [Experimentation Notebooks](#experimentation-notebooks-colab-phase)

---

## Python Package, CLI & Testing

All reusable simulation physics, validation, atomic SHA-256 checkpoint archiving, diagnostics, campaign comparison, plotting, and 3D ClimaAtmos workflow tools live in the strictly typed package [`src/coruscant_atmos/`](src/coruscant_atmos/) (PEP 561 `py.typed`), while [`notebooks/`](notebooks/) is preserved intact as the interactive experimentation and Colab execution phase.

### Installation

```bash
# Core package + matplotlib + pytest + pytest-cov + ruff + mypy
pip install -e ".[dev]"

# Optional: full RRTMG spectral radiation + JAX GPU backend (Linux/Colab)
pip install -e ".[rrtmg,analysis]"
```

### CLI Commands (`coruscant`)

Installing the package exposes the `coruscant` CLI (also runnable via `python -m coruscant_atmos` or the standalone wrappers in [`scripts/`](scripts/) even before editable installation):

```bash
# Check installed version and available subcommands
coruscant --version

# Summarize saved 100-year Physics V2 results and flag climate bifurcations
coruscant summarize --only-central-and-outliers

# Compare Phase 2 (V1 Grey) vs. Phase 3 (V2 RRTMG) century responses
coruscant compare --only-central-and-outliers

# Inspect the year-by-year delayed spontaneous deglaciation trajectory
coruscant trajectory high_density_residential__water_low__heated --every 5

# Regenerate the water_low vs. central bifurcation figure
coruscant plot --output results/physics_v2_rrtmg/water_low_bifurcation.png

# Verify SHA-256 report manifests & conservation provenance across results/
coruscant verify-results

# Validate Physics V2 or 3D ClimaAtmos configs & print canyon albedos / grid estimates
coruscant validate-config --model physics-v2
coruscant validate-config --model clima-3d --profile colab

# Run a fast, conservation-verified local NumPy simulation (energy residual < 1e-11 W/m²)
coruscant simulate --surface high_density_residential --variants central water_low --days 5

# Or run with resumable, SHA-256-verified daily checkpoints on disk
coruscant simulate --surface commercial --variants central --days 5 --archive-dir ./local_runs
```

### Running Tests, Formatting, Linting & Strict Type Checks

```bash
pytest --cov=coruscant_atmos --cov-report=term-missing   # 75 tests, ~95% coverage
ruff check src tests scripts                             # Lint & import hygiene
ruff format --check src tests scripts                    # Consistent formatting
mypy src tests scripts                                   # Strict static type checking
```

---

## Key & Surprising Findings About Ecumenopolises

### 1. The "Snowball Ecumenopolis" Paradox: Massive Waste Heat Still Freezes Solid
In pop culture, a city-planet is assumed to overheat from its own power grid. In this model, we test global anthropogenic waste heat of **20, 40, and 60 W/m²**—corresponding to **10,200 TW to 30,600 TW** across an Earth-sized planet, or roughly **500× to 1,500×** Earth's current global-mean human waste heat (~0.04 W/m²).

Yet under central assumptions (500 kg/m² initial accessible surface water, 10 kg/m² initial vapor, 400 ppm CO₂, 1361 W/m² solar constant, 23.44° obliquity), **every central scenario—even at 60 W/m²—collapses into a global deep freeze within 3–5 model years**:

| Urban Archetype | Waste Heat | Bare Canyon Albedo | V2 Control (Yr 91–100) | V2 Heated (Yr 91–100) | Waste-Heat ΔT | Heated Albedo | Heated Vapor | Heated ASR / OLR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Low-density residential** | 20 W/m² | 0.157 | 195.3 K (−77.8 °C) | **208.1 K (−65.1 °C)** | +12.7 K | 0.799 | 0.030 kg/m² | 78.5 / 98.5 W/m² |
| **High-density residential** | 40 W/m² | 0.121 | 197.4 K (−75.8 °C) | **220.4 K (−52.8 °C)** | +23.0 K | 0.800 | 0.132 kg/m² | 82.4 / 122.4 W/m² |
| **Commercial** | 60 W/m² | 0.165 | 200.8 K (−72.3 °C) | **231.9 K (−41.3 °C)** | +31.0 K | 0.800 | 0.448 kg/m² | 87.9 / 147.9 W/m² |

**Why does a heated city-planet freeze?**
- **No ocean thermal/moisture buffer:** Without deep global oceans to store heat and sustain evaporation, the atmosphere cools rapidly over winter/high latitudes and deposits its moisture onto the urban surface as **snow**.
- **Runaway snow-albedo lock:** Even a thin snow blanket (`snow_cover = 1 − exp(−S / 10 kg m⁻²)`) drives global surface albedo from dark urban canyons (`0.12–0.17`) all the way up to **`0.800`** (cold snow). Absorbed solar radiation collapses from ~260 W/m² down to **78–88 W/m²**.
- **Water-vapor greenhouse collapse:** As temperatures plunge, Clausius–Clapeyron desiccates the atmosphere (`0.005–0.45 kg/m²` column vapor vs. ~25 kg/m² on Earth), clouds nearly vanish (`<0.8%` cloud fraction), and global precipitation drops below **0.005 mm/day**—drier than the interior of Antarctica. Even 60 W/m² of planetary waste heat cannot overcome losing ~175 W/m² of absorbed sunlight.

![Physics V2 Climate Overview](results/physics_v2_rrtmg/climate_overview.png)

---

### 2. The "Drier City = Habitable, Wetter City = Frozen" Bifurcation (`water_low`)
Across **13 assumption sensitivity brackets** (halving/doubling CO₂ from 200 to 800 ppm, scaling meridional transport by 0.5×–1.5×, urban heat capacity by 0.5×–2×, cloud droplet radius by 0.75×–1.5×, and reservoir exposure by 0.5×–2×), the waste-heat warming response is remarkably flat—**varying by less than 1.5 K across almost every parameter**.

**Only one parameter breaks the Snowball state: lowering the planet's total water inventory (`water_low`, 100 kg/m² initial surface water + 10 kg/m² vapor instead of 500 + 10 kg/m²).**

| Urban Archetype (`water_low`) | Waste Heat | V2 Control (Yr 91–100) | V2 Heated (Yr 91–100) | Waste-Heat ΔT | Heated Albedo | Heated Vapor | Heated Ice / Snow | Heated ASR / OLR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Low-density residential** | 20 W/m² | 200.7 K (−72.5 °C) | 210.5 K (−62.7 °C) | +9.8 K | 0.786 | 0.042 kg/m² | 110.0 / 44.1 kg/m² | 82.9 / 102.9 W/m² |
| **High-density residential** | 40 W/m² | 211.6 K (−61.6 °C) | **281.9 K (+8.7 °C)** | **+70.3 K** | **0.241** | **8.640 kg/m²** | 93.7 / 63.4 kg/m² | **265.7 / 305.7 W/m²** |
| **Commercial** | 60 W/m² | 211.5 K (−61.7 °C) | **286.5 K (+13.3 °C)** | **+75.0 K** | **0.248** | **9.345 kg/m²** | 81.4 / 34.1 kg/m² | **262.6 / 322.6 W/m²** |

![Physics V2 Paired Waste-Heat Response and Assumption Sensitivity](results/physics_v2_rrtmg/paired_response.png)

**Why does *less* water make an ecumenopolis habitable?**
This mirrors exoplanet **"land-planet" / Dune-world cold-trapping physics**:
1. On a finite-water planet with no ocean return flow, the frigid poles act as a **planetary cold trap**.
2. When total planetary water is scarce (**110 kg/m²**), poleward moisture transport locks **81–94 kg/m²** of ice and snow at high latitudes, **starving the sunlit tropics and mid-latitudes of enough water to maintain a reflective snow blanket**.
3. With dark urban canyons (`effective albedo 0.12–0.17`) exposed across the sunlit latitudes, global albedo stays near **0.24–0.25**, absorbed sunlight remains high (**263–266 W/m²**), and 40–60 W/m² of waste heat sustains an **Earth-like +8.7 °C to +13.3 °C temperate urban climate** with polar ice caps and dry, warm equatorial cities.
4. When water is more abundant (**500** or **1,000 kg/m²**), there is enough moisture to keep replenishing snowfall across low and mid-latitudes before the polar traps drain them—locking global albedo at **0.800**.
5. Notice the **threshold behavior**: even under `water_low`, **20 W/m²** (`low_density_residential`) is insufficient to escape the snowball (**210.5 K**), whereas **40 W/m²** and **60 W/m²** cross the tipping point and jump **+55 to +62 K** warmer than their wetter `central` counterparts.

---

### 3. Delayed Spontaneous Deglaciation: Freeze First, Thaw 30 Years Later
Perhaps the most striking dynamical trajectory in the dataset is **`high_density_residential__water_low__heated`** (40 W/m² waste heat, 100 kg/m² initial surface water). It does **not** stay warm from Year 1—instead, it **freezes solid first, then spontaneously deglaciates decades later**:

| Model Year | Surface Temp | Global Albedo | Surface Ice | Snow Cover Mass | Column Vapor | ASR | OLR | Net Heating | Regime |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 263.6 K (−9.5 °C) | 0.495 | 73.5 kg/m² | 24.1 kg/m² | 17.08 kg/m² | 172.1 W/m² | 240.3 W/m² | −28.19 W/m² | Rapid initial freeze |
| 3 | **243.3 K (−29.9 °C)** | **0.659** | **108.6 kg/m²** | 46.7 kg/m² | 1.35 kg/m² | 137.7 W/m² | 179.3 W/m² | −1.67 W/m² | Deep near-snowball minimum |
| 10 | 250.5 K (−22.7 °C) | 0.577 | 107.6 kg/m² | 60.0 kg/m² | 2.15 kg/m² | 162.3 W/m² | 201.3 W/m² | +0.99 W/m² | Tropical sublimation → polar snowpack |
| 20 | 262.0 K (−11.1 °C) | 0.465 | 103.6 kg/m² | 68.3 kg/m² | 4.13 kg/m² | 198.6 W/m² | 238.1 W/m² | +0.57 W/m² | Dark low-latitude canyons re-emerging |
| 30 | 271.0 K (−2.2 °C) | 0.375 | 102.5 kg/m² | 79.1 kg/m² | 5.93 kg/m² | 229.0 W/m² | 267.8 W/m² | **+1.22 W/m²** | Approaching melt tipping point |
| 35 | **277.9 K (+4.7 °C)** | **0.307** | 88.4 kg/m² | 51.4 kg/m² | **10.47 kg/m²** | 250.6 W/m² | 290.1 W/m² | +0.44 W/m² | **Runaway ice-albedo deglaciation** |
| 50 | 280.9 K (+7.7 °C) | 0.260 | 90.0 kg/m² | 49.6 kg/m² | 9.34 kg/m² | 261.6 W/m² | 301.6 W/m² | +0.04 W/m² | Stabilizing warm state |
| 100 | **282.0 K (+8.8 °C)** | **0.240** | 93.7 kg/m² | 64.2 kg/m² | 8.58 kg/m² | 265.9 W/m² | 305.9 W/m² | +0.00 W/m² | Temperate urban equilibrium |

![Ecumenopolis Hydrological Bifurcation and Delayed Deglaciation](results/physics_v2_rrtmg/water_low_bifurcation.png)

Notice also that the **unheated** `water_low` controls (`high_density_residential` and `commercial`) are *still slowly warming at Year 100* (`+0.055 W/m²` net heating, creeping from `206.6 K` at Year 20 to `212.0 K` at Year 100 as tropical snow slowly sublimates poleward)—a vivid demonstration that **even a full century of integration does not guarantee climate equilibrium** on a finite-water planet.

---

### 4. Waste Heat Can *Increase* Snow Accumulation in Wet Snowball States
Counterintuitively, adding 60 W/m² of waste heat to the wet `central` commercial city produces **5.3× more snow mass** than the unheated control:
- `commercial__central__control` (200.8 K): **34.8 kg/m²** snow, albedo **0.768**, vapor **0.011 kg/m²**
- `commercial__central__heated` (231.9 K): **183.7 kg/m²** snow, albedo **0.800**, vapor **0.448 kg/m²**

At 201 K, the atmosphere is so frigid that sublimation nearly halts after Year 1. Adding 60 W/m² warms the frozen city to 232 K—still 41 °C below freezing, but warm enough to boost column vapor **40×**, carving a deep equatorial desiccation trough in the surface ice reservoir (down to **~258 kg/m²** near 5°N) and redepositing that moisture across the globe as bright snow (piling up to **~625 kg/m²** near 67° latitude).

![Physics V2 Atmospheric Layers and Water Distribution](results/physics_v2_rrtmg/atmosphere_water.png)

![Physics V2 Latitude-Time History](results/physics_v2_rrtmg/latitude_history.png)

---

### 5. Real Spectral Radiation (RRTMG) Made the Central Snowball *Colder*—Yet *Unlocked* the Habitable State
Upgrading from **Phase 2 (V1 Grey Radiation + Diagnostic RH Clouds)** to **Phase 3 (V2 RRTMG Spectral Radiation + Prognostic Condensate + Separate Reservoir/Snow Optics)** produced two opposite surprises (inspect directly with `coruscant compare --only-central-and-outliers`):
1. **Central snowballs got 11–19 K colder in V2** (e.g., commercial heated fell from **243.0 K** in V1 to **231.9 K** in V2; controls fell from **~214–216 K** to **195–201 K**). V1's diagnostic RH cloud closure kept ~76–78% cloud fraction even in a bone-dry snowball, whereas V2's prognostic cloud condensate collapsed to `<0.8%` cloud cover while cold snow pushed surface albedo to `0.800` (vs. V1's `0.55` ice cap).
2. **Yet V2 unlocked the habitable `water_low` bifurcation that V1 completely missed.** In V1, *all 66* scenarios—including `water_low`—stayed frozen (`234.5 K` high density, `243.1 K` commercial) because V1 allowed frozen reservoir water to whiten the entire urban surface directly and kept artificial ~77% cloud reflection. Separating the 15%-area urban water reservoirs (bare ice albedo `0.35`) from deposited snowfall (`0.55–0.80`) revealed the moisture-starvation escape mechanism.

---

### 6. Urban Canyon Trapping & Why Waste Heat Dwarfs CO₂ in the Snowball Regime
- **Street canyons are darker than you think:** Multiple reflections inside deep street canyons (`sky-view factor v = 1 / (√(1+(H/W)²) + H/W)`) drop bare urban albedo well below roof material values—down to **0.121** for `high_density_residential` (`H/W = 1.5`, nearly as dark as open ocean!) and **0.165** for `commercial` (`H/W = 2.0`).
- **Waste heat dominates CO₂ inside the snowball:** Quadrupling CO₂ from **200 ppm** (`co2_low`) to **800 ppm** (`co2_high`) in the central V2 heated scenarios warms the planet by only **+1.23 K to +1.46 K** (water-vapor feedback is frozen out and snow albedo is saturated at `0.800`). By contrast, 60 W/m² of waste heat adds **+31.0 K** in the frozen regime and **+75.0 K** when it triggers the `water_low` deglaciation.

---

## Evolution of the Three Modeling Phases

This project progressed through three distinct, strictly conserved model generations:

| Phase | Model & Resolution | Radiation & Clouds | Scope & Integration | Outcome |
|---|---|---|---|---|
| **Phase 1: 3D GPU GCM** ([`01_Coruscant_GPU_Planet.ipynb`](notebooks/01_Coruscant_GPU_Planet.ipynb)) | Julia `ClimaAtmos` + custom 3-layer [`UrbanPlanet.jl`](julia/UrbanPlanet.jl); 3D spherical spectral-element grid (~256 km `colab` profile, 63 vertical levels) | Full 3D RRTMGP + 3D dynamics & microphysics | Verified 1-day CPU pipeline (`10⁻⁶ W/m²` energy closure) & 1-day Colab benchmark ([`results/clima_atmos_3d_uniform_high_density/`](results/clima_atmos_3d_uniform_high_density/)) | Passed native/restart checks, but full 100-year 3D GCM century runs exceeded Colab GPU memory/wall-time feasibility ([`evidence/user_reported_gpu_oom.json`](evidence/user_reported_gpu_oom.json)). |
| **Phase 2: Month Budget V1** ([`docs/month_budget_v1/`](docs/month_budget_v1/)) | JAX Float64 idealized zonal 2-layer atmosphere + 3-layer urban storage; **72 equal-area latitude bands**, `dt = 900 s` | Hand-set grey optical depths + diagnostic RH clouds; frozen water whitens city toward albedo 0.55 | **66 scenarios × 100 years** (36,000 days, 1,200 monthly means), verified 2-yr grid/dt refinement gates | All 66/66 scenarios froze (`208–247 K`); proved 100-yr exact energy/water closure was fast on Colab but exposed grey-radiation & diagnostic-cloud limitations. |
| **Phase 3: Physics V2 RRTMG** ([`02_Coruscant_PHYSICS_V2_RRTMG.ipynb`](notebooks/02_Coruscant_PHYSICS_V2_RRTMG.ipynb), [`03_Coruscant_PHYSICS_V2_Diagnostics.ipynb`](notebooks/03_Coruscant_PHYSICS_V2_Diagnostics.ipynb)) | JAX Float64 zonal 2-layer atmosphere + 3-layer urban storage; auto-refined from 72 → **144 equal-area latitude bands** (`dt = 450 s`) and 24 → **48 radiation levels** | **CliMT 0.31.0 RRTMG** spectral LW/SW (every 3 hr) + **prognostic cloud condensate** + separate **15% urban reservoir ice vs. snow cover** | **78 scenarios × 100 years** (36,000 days, 1,200 monthly means), passing 5 two-year numerical & spectral refinement gates | 76/78 scenarios froze (`194–233 K`); **2 `water_low` heated scenarios bifurcated to habitable +8.7 °C and +13.3 °C**! |

### Numerical Conservation & Verification (Physics V2)
Every Physics V2 campaign passes fixed-column spectral sanity checks (blackbody emission, isothermal column, LW reflection, flux closure, CO₂/vapor/cloud/albedo/night directional responses) and five 2-year numerical refinement gates (`double_radiation_levels`, `half_dt`, `double_latitude`, `half_radiation_interval`). Failed 24-level and 72-band checks automatically promoted production to **48 radiation levels** and **144 latitude bands** (`dt = 450 s`) without loosening any acceptance threshold.

Across all 78 scenarios and 100 simulated years:
- **Max cumulative energy residual:** `< 2.7 × 10⁻¹² W/m²` (fraction `2.65 × 10⁻⁷` of acceptance gate)
- **Max total water inventory error (surface liquid/ice + vapor + cloud condensate):** `< 1.4 × 10⁻⁹ kg/m²` (fraction `2.37 × 10⁻⁴` of acceptance gate)

![Physics V2 Budget Closure and Adjustment](results/physics_v2_rrtmg/budget_closure.png)

---

## Urban Surface & Experimental Parameters (Physics V2)

All simulations use a circular 360-day orbit, 23.44° obliquity, 1361 W/m² solar irradiance, 100 kPa dry-air mass (`75%` lower layer / `25%` upper layer), surface emissivity `0.95`, and baseline trace gases (`400 ppm CO₂`, `1.8 ppm CH₄`, `0.33 ppm N₂O`, `20.95% O₂`; no prescribed ozone or aerosols). Initial temperatures are `295 K` (surface/middle/deep urban stores), `280 K` (lower air), and `235 K` (upper air), with `500 kg/m²` initial surface water and `10 kg/m²` initial vapor.

| Parameter | Low-Density Residential | High-Density Residential | Commercial |
|---|---:|---:|---:|
| Material albedo | 0.20 | 0.18 | 0.22 |
| Roof fraction | 0.35 | 0.50 | 0.65 |
| Canyon height / width (m) | 12 / 24 (`H/W = 0.5`) | 30 / 20 (`H/W = 1.5`) | 50 / 25 (`H/W = 2.0`) |
| Effective bare canyon albedo | 0.157 | 0.121 | 0.165 |
| Surface / Middle / Deep heat capacity (MJ m⁻² K⁻¹) | 0.6 / 2.0 / 6.0 | 0.9 / 3.0 / 9.0 | 1.2 / 4.0 / 12.0 |
| Surface–middle / middle–deep conductance (W m⁻² K⁻¹) | 4.0 / 0.5 | 5.0 / 0.5 | 6.0 / 0.5 |
| Anthropogenic waste heat (heated / control, W m⁻²) | 20 / 0 | 40 / 0 | 60 / 0 |
| Evaporation efficiency (`β`) | 0.30 | 0.20 | 0.10 |

**13 Assumption Variants** (each run as a matched `heated` + `control` pair across all 3 surfaces = **78 scenarios**):
`central`, `transport_low` (`0.5×`), `transport_high` (`1.5×`), `co2_low` (`200 ppm`), `co2_high` (`800 ppm`), `droplet_small` (`7.5 μm`), `droplet_large` (`15 μm`), `water_low` (`100 kg/m²`), `water_high` (`1000 kg/m²`), `storage_low` (`0.5×`), `storage_high` (`2×`), `reservoir_exposure_low` (`7.5%`), `reservoir_exposure_high` (`30%`).

---

## Important Scientific Caveats & Model Limitations

As documented in [`docs/physics_v2/MODEL.md`](docs/physics_v2/MODEL.md) and Notebook 03, numerical conservation verifies bookkeeping of the equations—**not** that this reduced model predicts a real or fictional planet's exact climate:
- **Idealized 1D/2-layer geometry:** Physics V2 resolves 144 equal-area latitude bands with two bulk isothermal atmospheric layers (discretized onto 48 RRTMG quadrature levels) and diffusive meridional heat/moisture transport. There is no longitude, diurnal cycle, synoptic weather, atmospheric circulation/Hadley cells, or resolved 3D storms.
- **No active urban snow removal or hydrological engineering:** Deposited frozen precipitation retains optical snow cover until it melts or sublimates; there is no artificial snow clearing, urban soot darkening of snow, subsurface sewer/aqueduct return flow, or active planetary climate-control infrastructure (which a Type-I/II civilization like Coruscant might plausibly build—and which these results suggest it would *urgently need* unless it keeps its surface water tightly constrained!).
- **No oceans, ozone, aerosols, or carbon cycle:** Ozone and aerosols are omitted rather than guessed from Earth climatologies, CO₂ is prescribed rather than interactive, and urban heat capacity is finite with no deep geothermal/oceanic heat bath.
- **Sensitivity brackets ≠ probability intervals:** The 13 variants bracket structural assumptions, not statistical confidence intervals.

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml                   # GitHub Actions CI (ruff, format, mypy, pytest, manifest check)
├── pyproject.toml                             # PEP 621 package metadata, extras, CLI entrypoint, pytest/ruff/mypy
├── README.md                                  # Quickstart, scientific summary, CLI & repo guide
├── LICENSE-ClimaAtmos.txt                     # ClimaAtmos upstream license
├── src/
│   └── coruscant_atmos/                       # Strictly typed modular Python package (PEP 561 py.typed)
│       ├── constants.py                       # Physical constants, StateIndex, FluxIndex & DiagnosticIndex enums
│       ├── io_utils.py                        # Shared atomic I/O, SHA-256, canonical/sealed JSON, path guards
│       ├── cli.py                             # Unified `coruscant` CLI (summarize, compare, trajectory, plot, validate-config, verify-results, simulate)
│       ├── physics_v2/                        # Modular zonal two-layer RRTMG / grey climate model
│       │   ├── config.py                      # PhysicsV2Config TypedDict, UrbanSurface, ScenarioMember, CFL & bounds validation
│       │   ├── solver.py                      # Shared NumPy/JAX SSPRK2 solver, enthalpy/phase inversion, conservation audits
│       │   ├── radiation.py                   # SpectralRadiation (CliMT RRTMG) & explicit GreyRadiation backend
│       │   ├── checks.py                      # Analytical blackbody, isothermal, reflection & directional RRTMG checks
│       │   ├── archive.py                     # Checksummed, self-recovering atomic checkpoint & monthly archive
│       │   ├── runner.py                      # ComputeBudget, numerical refinement comparison metrics, resumable runner
│       │   └── diagnostics.py                 # CSV loaders, bifurcation detector, V1-vs-V2 comparison, manifest checks & plotting
│       └── clima_3d/                          # Modular 3D ClimaAtmos orchestration & verification tools
│           ├── config.py                      # Clima3DConfig TypedDicts, 3D profiles, fingerprinting, resource estimates
│           ├── archive.py                     # 3D segment archive, GPU telemetry/preflight guards, log excerpting
│           └── analysis.py                    # Verified 3D record readers, century progress, duration-weighted annual means
├── scripts/                                   # Standalone runnable CLI wrappers (summarize, compare, plot, local sim, verify)
├── tests/                                     # Pytest suite (75 tests covering physics, mock RRTMG, archive, 3D & CLI)
├── julia/                                     # Phase 1 Julia 3D ClimaAtmos solver (UrbanPlanet.jl, Project/Manifest.toml)
├── notebooks/                                 # Preserved experimentation & Colab execution notebooks (+ notebooks/README.md)
│   ├── 01_Coruscant_GPU_Planet.ipynb          # Phase 1: 3D GPU ClimaAtmos UrbanPlanet runner
│   ├── 02_Coruscant_PHYSICS_V2_RRTMG.ipynb    # Phase 3: 100-yr RRTMG + JAX campaign runner (with saved outputs)
│   └── 03_Coruscant_PHYSICS_V2_Diagnostics.ipynb  # Read-only Physics V2 diagnostic plots & audit notebook
├── results/
│   ├── physics_v2_rrtmg/                      # Main 100-yr RRTMG results: 7 PNGs, CSV tables, provenance & SHA-256 manifest
│   ├── month_budget_v1_grey/                  # Baseline 100-yr Grey-radiation V1 results: 4 PNGs, CSV tables, provenance
│   └── clima_atmos_3d_uniform_high_density/   # 3D ClimaAtmos 1-day benchmark plots (ts, pr, clt, citywater, cityice, zonal, budgets)
├── docs/                                      # Deduplicated MODEL.md, README.md, TESTING.md across all 3 phases
└── evidence/                                  # Phase 1 local CPU verification logs, restart tests & GPU OOM report
```

> **Note on large binary archives:** Multi-gigabyte raw checkpoint bundles (`.zip`/`.hdf5`) and the 1.75 GB `monthly_climate.nc` NetCDF archive remain archived in Google Drive; all summary CSVs (`annual_global.csv`, `heated_minus_control.csv`, `checkpoint_budgets.csv`, `saved_interval_audits.csv`), provenance manifests, plots, package code, tests, and executed notebooks are included directly in this repository.

---

## Experimentation Notebooks (Colab Phase)

The original Jupyter notebooks remain intact under [`notebooks/`](notebooks/) (see [`notebooks/README.md`](notebooks/README.md)) as the interactive experimentation record:
1. **Inspect diagnostics directly:** Open [`notebooks/03_Coruscant_PHYSICS_V2_Diagnostics.ipynb`](notebooks/03_Coruscant_PHYSICS_V2_Diagnostics.ipynb) or run `coruscant summarize` / `coruscant compare` / `coruscant trajectory`.
2. **Re-run Physics V2 in Google Colab:** Open [`notebooks/02_Coruscant_PHYSICS_V2_RRTMG.ipynb`](notebooks/02_Coruscant_PHYSICS_V2_RRTMG.ipynb) in Colab (GPU runtime recommended for JAX; RRTMG executes across available CPU cores with checksummed Drive checkpoints).
3. **Explore the 3D ClimaAtmos prototype:** See [`notebooks/01_Coruscant_GPU_Planet.ipynb`](notebooks/01_Coruscant_GPU_Planet.ipynb), [`julia/UrbanPlanet.jl`](julia/UrbanPlanet.jl), and [`docs/clima_atmos_3d/MODEL.md`](docs/clima_atmos_3d/MODEL.md).

<details>
<summary><strong>3D ClimaAtmos Prototype Preview (1-Day Uniform High-Density Benchmark)</strong></summary>

![3D ClimaAtmos Surface Temperature Map](results/clima_atmos_3d_uniform_high_density/ts.png)

</details>
