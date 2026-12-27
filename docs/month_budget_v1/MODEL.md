# Explicit reduced-model assumptions

This notebook answers an idealized climate question about a globally urban
Earth-sized planet. It is a separate approximation, not an optimized equivalent
of the 3-D ClimaAtmos experiment and not a claim to simulate every detail.
All numerical coefficients below are declared assumptions, not a calibration
to observations or to the failed 3-D simulation.

## State, grid and calendar

The horizontal coordinate is x = sin(latitude), with 72 equal-area finite-volume
bands. There is no longitude dependence. Each band has surface, middle and deep
urban heat stores; lower and upper atmospheric energy; accessible surface water;
atmospheric water vapor; and an external-energy integral. The upper atmosphere
is dry. Its temperature is a bulk radiating temperature, not a resolved sounding.
Dry column mass is fixed at pressure/gravity. The two layers hold 75% and 25% of
that mass, with dry heat capacity 1004 J kg-1 K-1. No momentum or pressure dynamics
are solved. Planetary radius cancels from the area-normalized model because
transport is prescribed directly in W m-2 K-1.

The circular orbit has 360 days, 23.44-degree obliquity and 1361 W m-2 stellar
irradiance. Daily-mean solar geometry includes seasons, polar day and polar night.
There is no diurnal cycle. Discrete latitude quadrature is normalized to the
known global mean S0/4 each time; this fixes forcing quadrature, not prognostic
energy. Rotation does not generate winds in this reduced model.

Every timestep through all 100 years is integrated. There is no acceleration of
the calendar, equilibrium extrapolation or prescribed annual repetition of state.

## Urban surface

Material parameters retain the earlier scenario values:

| Parameter | Low density | High density | Commercial |
|---|---:|---:|---:|
| Material albedo | .20 | .18 | .22 |
| Roof fraction | .35 | .50 | .65 |
| Height / canyon width (m) | 12 / 24 | 30 / 20 | 50 / 25 |
| Surface capacity (J m-2 K-1) | 600000 | 900000 | 1200000 |
| Middle capacity | 2000000 | 3000000 | 4000000 |
| Deep capacity | 6000000 | 9000000 | 12000000 |
| Surface-middle conductance (W m-2 K-1) | 4 | 5 | 6 |
| Middle-deep conductance | .5 | .5 | .5 |
| Waste heat (W m-2) | 20 | 40 | 60 |
| Evaporation efficiency | .30 | .20 | .10 |

The canyon sky-view approximation is v=1/(sqrt(1+(height/width)^2)+height/width).
Effective shortwave albedo is roof*a + (1-roof)*a*v/(1-a*(1-v)). Surface ice blends
this toward .55 using 1-exp(-ice_mass/10). Surface longwave emissivity is .95.
These are effective surfaces, without resolved buildings, indoor temperatures,
street shading, solar-panel deployment or a human energy system.

The surface water reservoir starts at 500 kg m-2; middle and deep stores have
finite thermal capacities and no imposed fixed-temperature sink. All structural
stores start at 295 K. Lower and upper atmosphere start at 280 and 235 K.
Initial vapor is .02 kg m-2, so initial total water is 500.02 kg m-2 centrally.

Surface enthalpy uses ice at freezing as reference: ice energy ci*(T-Tf), liquid
energy Lf+cl*(T-Tf). Tf=273.15 K, Lf=334000 J/kg, ci=2100 and cl=4180 J/kg/K.
Below/above the phase interval all water is ice/liquid; within it T=Tf while
phase mass changes. Vapor enthalpy is Lf+Lv+cv*(T-Tf), with Lv=2500000 J/kg and
cv=1850 J/kg/K. The atmospheric inversion includes vapor's enthalpy and heat
capacity. Latent heats are constant reference values; temperature-dependent
differences arise from the stated heat capacities. No ocean, groundwater, snow
stratigraphy, lateral surface drainage, water import or escape is present.

## Atmosphere and radiation closures

Each atmospheric layer is a grey absorber/emitter. Let Bl=sigma*Tl^4 and
Bu=sigma*Tu^4. The upper downward flux is eu*Bu. Surface downward flux is
Dl=el*Bl+(1-el)*eu*Bu. Surface upward flux includes reflected infrared:
Us=es*sigma*Ts^4+(1-es)*Dl. Above the lower layer, Ul=(1-el)*Us+el*Bl, and
OLR=(1-eu)*Ul+eu*Bu. Surface/lower/upper radiative heating sum exactly to
absorbed sunlight minus outgoing longwave radiation, up to floating-point error.

Absorptivities are 1-exp(-tau). Optical-depth assumptions are:

    dry = .85 * opacity_scale * (1 + .15*log(CO2/400))
    wet = .025 * opacity_scale * column_vapor
    cloud = .5 * cloud_fraction
    tau_lower = .75*dry + .85*wet + .8*cloud
    tau_upper = .25*dry + .15*wet + .2*cloud

CO2 is prescribed at 400 ppm. These grey coefficients and their CO2 dependence
are not spectroscopic RRTMGP, a calibrated CO2 forcing law or a validated
runaway-greenhouse calculation. No interactive chemistry or aerosols are included.

Cloud fraction is clip((column_RH-.55)/.40,0,.95), a diagnostic closure with no
prognostic condensate. Atmospheric shortwave reflection is .12+.35*cloud_scale*f.
Eight percent of the remaining incident sunlight is absorbed by air (70% lower,
30% upper); the rest reaches the surface. Surface-reflected sunlight escapes.
This explicitly neglects repeated shortwave scattering between surface/clouds.
Cloud parameters and water opacity are highly uncertain for an all-urban planet.

Surface sensible exchange is 10*(Ts-Tl) W/m2. Convective upward heat exchange is
20*max(Tl-Tu-40 K,0) W/m2. Both are applied with opposite signs to coupled stores.
This replaces resolved convection, turbulence and vertical motions.

## Finite water cycle and transport

Saturation uses a constant-latent-heat Clausius-Clapeyron law referenced to
611.2 Pa at freezing, using sublimation below freezing. A factor .30 times the
dry column mass maps lower-layer specific humidity to effective saturation vapor
mass. This imposed vertical humidity structure replaces vertical water profiles.

Evaporation relaxes vapor toward surface saturation over five days, multiplied
by material efficiency and min(W/150,1) when evaporating. Dew is unsuppressed.
Precipitation removes excess above .85 of lower-layer saturation over six hours.
It falls immediately as liquid or ice according to lower-layer temperature.
No individual cloud, raindrop, snowflake, storm or precipitation extremes exist.

Evaporation/deposition carries vapor enthalpy at surface temperature with equal
and opposite transfers. Precipitation carries condensed-phase enthalpy at lower
air temperature; latent heat stays in the atmosphere. This conserves total model
water and energy without global mass or energy corrections.

Meridional sensible heat transport is D*d/dx[(1-x^2)*dT/dx], with D=.6 W m-2 K-1
for lower air and .2*D for upper air. Vapor uses analogous diffusion with
coefficient .5*D/(cp*dry_column_mass). Vapor transport also carries its donor
enthalpy. Face fluxes are applied with opposite signs to adjacent equal-area
cells; polar boundary fluxes are zero. This cannot reproduce Hadley cells, jets,
storm tracks, mountain effects or circulation-dependent moisture convergence.

## Numerics and checks

Float64 SSPRK2 advances explicit coupled fluxes at 900-second timesteps.
Transport CFL bounds are checked before compilation. Reservoir-dependent mass
flux bounds prevent a stage from evaporating more than half of accessible water,
or removing more than a quarter of vapor through either dew or precipitation.
They constrain fluxes before exchange; no accepted state is clipped afterward.

Both Euler-stage and final states are checked on every step for finite values,
nonnegative water to 1e-10 kg/m2, 140–400 K temperatures and vapor mass fraction
at most .10. A state beyond this dilute/temperature domain is rejected and saved
as evidence, not silently interpreted as a physical prediction. Original total
water must stay within 1e-8 relative (at least 1e-8 kg/m2 absolute). Segment and
cumulative energy closure allow 1 J/m2 plus elapsed_time*1e-5 W/m2.

Colab executes two-year reference, half-dt and doubled-latitude comparisons for
six central heated/control cases. Over their second year, maximum monthly global
surface-temperature differences must be <=.5 K, overall zonal temperature RMS
<=1 K and mean absolute surface-water differences <=5 kg/m2. These thresholds
are declared screening choices, not evidence of observational accuracy. They
do not establish convergence of every sensitivity variant over a century.

All 100 years are retained in monthly time/area means. Reported final climate
windows use the last ten saved model years, or all available months for a partial
run. Check energy imbalance, deep-temperature drift and trends before claiming
equilibrium. Years within one deterministic trajectory are not independent
samples of climate uncertainty.

## Sensitivity design

Eleven variants: central; transport at .5 and 1.5 times central; grey dry/water
opacity at .75 and 1.25; cloud shortwave reflection coefficient at .75 and 1.25;
initial surface water at 100 and 1000 kg/m2; and all structural capacities at .5
and 2 times central. Each is paired with waste heat on/off for each material.
Only one parameter group changes at a time. These brackets omit parameter
interactions, structural uncertainty beyond this model and probabilistic weights.
Their range must not be described as a confidence or credible interval.

## Method references

These references motivate the model family, not validation of the custom closure:

- [CLIMLAB meridional heat diffusion](https://climlab.readthedocs.io/en/latest/api/climlab.dynamics.MeridionalHeatDiffusion.html)
- [CLIMLAB grey radiation with latitude](https://climlab.readthedocs.io/en/latest/courseware/Latitude-dependent_grey_radiation.html)
- [CLIMLAB seasonal energy-balance models](https://climlab.readthedocs.io/en/stable/api/climlab.model.ebm.html)
- [CLIMLAB moist transport](https://climlab.readthedocs.io/en/latest/api/climlab.dynamics.MeridionalMoistDiffusion.html)
- [JAX compiled scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html)
- [JAX GPU installation](https://docs.jax.dev/en/latest/installation.html)

The notebook implements its own two-layer energy/water equations. It does not
run CLIMLAB or reproduce any referenced model verbatim. No empirical accuracy
is implied by exact discrete conservation of these approximate equations.
