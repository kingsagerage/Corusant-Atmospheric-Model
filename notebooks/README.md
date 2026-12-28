# Experimentation Notebooks

These Jupyter notebooks are preserved as the **interactive experimentation and Google Colab execution record** for the Coruscant Atmospheric Model study. All reusable scientific logic, validation, checkpointing, diagnostics, and plotting have been refactored into the installable, strictly typed Python package [`src/coruscant_atmos/`](../src/coruscant_atmos/) with `pytest` coverage and the `coruscant` CLI.

| Notebook | Modeling Phase | Role | Corresponding Package Modules |
|---|---|---|---|
| [`01_Coruscant_GPU_Planet.ipynb`](01_Coruscant_GPU_Planet.ipynb) | Phase 1 (3D GPU GCM) | Self-contained Colab runner for the 3D Julia `ClimaAtmos` + `UrbanPlanet.jl` prototype | [`coruscant_atmos.clima_3d`](../src/coruscant_atmos/clima_3d/) + [`julia/`](../julia/) |
| [`02_Coruscant_PHYSICS_V2_RRTMG.ipynb`](02_Coruscant_PHYSICS_V2_RRTMG.ipynb) | Phase 3 (100-yr RRTMG) | Self-contained Colab GPU/CPU runner for the 78-scenario, 100-year RRTMG campaign (with saved outputs & overview figures) | [`coruscant_atmos.physics_v2`](../src/coruscant_atmos/physics_v2/) (`config`, `solver`, `radiation`, `checks`, `archive`, `runner`) |
| [`03_Coruscant_PHYSICS_V2_Diagnostics.ipynb`](03_Coruscant_PHYSICS_V2_Diagnostics.ipynb) | Phase 3 (Diagnostics) | Read-only CPU notebook verifying budget closure and generating century diagnostic bundles | [`coruscant_atmos.physics_v2.diagnostics`](../src/coruscant_atmos/physics_v2/diagnostics.py) & [`coruscant_atmos.cli`](../src/coruscant_atmos/cli.py) |

## Local Usage Without Colab

To inspect results, compare Phase 2 (V1 Grey) vs. Phase 3 (V2 RRTMG), regenerate bifurcation plots, verify SHA-256 report manifests, or run short conservation-verified local simulations without opening Colab, install the package and use the CLI (or run the standalone scripts in [`scripts/`](../scripts/)):

```bash
pip install -e ".[dev]"
coruscant summarize --only-central-and-outliers
coruscant compare --only-central-and-outliers
coruscant trajectory high_density_residential__water_low__heated --every 5
coruscant verify-results
coruscant simulate --days 5
```
