# Coruscant physical revision V2

This is a new experiment, not a continuation of the old grey-radiation run.
No temperature target, fitted warming offset, or relaxation toward Earth is used.

## Radiation
CliMT 0.31.0 wraps RRTMG spectral shortwave/longwave radiation. The production
solver calls it every 3 hours of model time, using 24 pressure levels to discretize
the two prognostic, isothermal atmospheric layers. These are radiation quadrature
levels, NOT 24 independently evolving weather layers. Water vapor resides in the
lower layer. Clear and overcast fluxes are area weighted deterministically, without
random cloud sampling. All atmospheric heating is the divergence of the same
interface fluxes used for surface and top-of-atmosphere energy budgets.
Daily-mean solar input is calculated seasonally and normalized to S0/4. RRTMG SW
uses a representative 60-degree solar zenith and is scaled linearly to this input.
This angular approximation and two-layer vertical structure remain limitations.
Air interface temperatures are supplied explicitly: the lower air temperature,
not the surface skin temperature, is the bottom atmospheric boundary. A fixed
0.01 Pa cap on each side of the exact bulk-layer pressure split resolves its
temperature discontinuity. This avoids thick, grid-dependent artificial thermal
ramps in the RRTMG Planck-source calculation. Caps are part of the existing air
column, not additional mass. The column tests also check cap-width sensitivity.
Gas abundances: CO2 400 ppm, methane 1.8 ppm, N2O 0.33 ppm, oxygen 0.2095.
Ozone and aerosols are absent assumptions, not guessed Earth climatologies.
The opacity variants are replaced by 200/800 ppm CO2 experiments.

## Cloud water and phase energy
Cloud condensate is a new prognostic reservoir, included in total-water inventory.
Condensation/evaporation relaxes toward saturation over two hours and changes
phase inside the lower-layer enthalpy reservoir, conserving latent and sensible energy.
Precipitation removes condensate over four hours and deposits identical mass and
phase enthalpy at the surface. No direct RH-to-reflectivity rule remains.
Cloud area = 1-exp(-condensate/0.1 kg m^-2); in-cloud water path is grid-mean
condensate divided by this fraction. It is a closure, not resolved cloud dynamics.
Liquid effective radius is 10 microns (sensitivity 7.5/15); ice size is 30 microns.
RRTMG computes spectral optical properties from water paths and particle size.
Initial vapor is 10 kg m^-2, initial cloud water zero, initial accessible surface
water 500 kg m^-2. These are finite scenario inventories, not imposed humidity.
Cloud liquid/ice partition comes from enthalpy; supercooled liquid is omitted.

## Surface ice and snow
Accessible surface water is a distributed reservoir with an explicitly assumed
15% exposed area (sensitivity 7.5%/30%). Frozen reservoir water cannot whiten the
entire city. Exposed bare ice albedo is 0.35. Deposited frozen precipitation forms
a snow optical subset of existing surface water, which CAN cover the urban surface.
Snow cover = 1-exp(-snow water/10 kg m^-2). Snow albedo varies from 0.80 cold to
0.55 at melting. Melt removes snow coverage as dictated by surface enthalpy;
snow sublimation removes its proportional optical inventory. Deposited frozen water
retains snow coverage until melt or sublimation; no artificial burial/clearing is imposed.
There is no explicit snow insulation, snowgrain/soot evolution, sewer routing, or
street/roof geometry. Area, timescales and reflectivities remain scenario assumptions.

## Checks, caching and restarts
Colab first checks black-surface emission, isothermal-column emission, surface LW
reflection, energy-flux closure,
and directional responses to CO2, vapor, cloud condensate, surface brightness and night.
Fixed-column radiation-grid and interface-cap refinements are checked before
the time integrations. The vertical refinement actually doubles the selected level
count, including when the base setting is already 48 levels.
These are physical sanity checks, not observational validation. Five two-year
experiments then test timestep, latitude resolution, radiation interval and vertical
radiation quadrature. Failed gates block the century; do not loosen thresholds to pass.
Every accepted model day is checkpointed locally. Existing incremental, checksummed
Drive storage publishes after the next checkpoint when 120 wall seconds have passed,
and after experiments/normal exit. A cutoff can lose the unfinished day plus the
unsynced tail. Rerun all restores verified saves and skips completed work.
All cloud/snow state, partial-month accumulators and initial inventories are saved.
The new Drive root is Coruscant_Physics_v2; no V1 checkpoint is imported.

## Interpretation and compute
This remains an idealized latitude-band model with two bulk air layers and diffusive
transport, not a validated GCM or a prediction of a fictional planet's actual climate.
RRTMG fixes the hand-set radiation treatment; it does not remove all model uncertainty.
Cold outcomes remain allowed. Realism is not established by a warmer answer.
RRTMG runs on CPU; JAX advances the coupled energy/water steps on GPU. An A100
cannot accelerate the Fortran radiation calls. Completion within 30 compute days
is NOT guaranteed. The measured budget gate and resumable archives are retained.
Zero listed trace gases do not remove RRTMG's dry-air/nitrogen continuum. The
blackbody check applies at an emissivity-one surface and in an isothermal column,
not at the top of a non-isothermal nitrogen atmosphere. Its tolerance is 0.1 W/m2
for finite spectral coverage and Planck quadrature; reflected LW is checked separately.
See the pinned [RRTMG continuum source](https://github.com/CliMT/climt/blob/v0.31.0/climt/_lib/rrtmg_lw/rrtmg_lw_taumol.f90).
No physical integration or RRTMG execution was performed locally for this revision.

## Sources
- CliMT RRTMG interface and cloud optics: https://climt.readthedocs.io/en/latest/rrtmg_clouds.html
- Pinned distribution: https://pypi.org/project/climt/0.31.0/
- RRTMG original implementation: https://github.com/AER-RC/RRTMG_LW and https://github.com/AER-RC/RRTMG_SW
- CLM documentation motivating separate snow/ice coverage (not implemented CLM): https://www.cesm.ucar.edu/models/cesm2/land/CLM50_Tech_Note.pdf
