# Model specification and limits

## Scientific question

How does an Earth-sized rotating planet evolve when the entire lower boundary consists of one homogeneous urban surface class, with a finite accessible water inventory and prescribed waste heat? Uniformity describes material parameters and initial reservoirs; temperatures, liquid/ice partition, clouds, precipitation, humidity and winds evolve spatially. There are no terrestrial continents, mountains or exposed ocean, and no imported observed weather fields.

This is a conditional idealized experiment. The parameters are assumptions, not measurements of Coruscant. There is no available observation set that could establish its actual climate. A century of simulated time does not establish equilibrium or prediction accuracy.

## Atmospheric equations and numerics

The native engine is ClimaAtmos, pinned to commit `352fe9846d309c55ff3183f2fab76a3df2a8c62c`. The dependency manifest pins its coupled libraries. The model uses rotating, compressible, nonhydrostatic moist dynamics on a deep-atmosphere cubed sphere, horizontal spectral elements and a staggered vertical grid. Total energy, density, momentum and moisture species evolve dynamically. The selected preset provides prognostic EDMF turbulence/convection, turbulent kinetic energy and one-moment nonequilibrium microphysics for cloud liquid, cloud ice, rain and snow. Small-scale clouds and turbulent motions are parameterized, not resolved individually.

All-sky RRTMGP computes gaseous and cloud shortwave/longwave radiative transfer. Clear-sky fluxes are saved as diagnostics. Native molecular optical data are used, with an Earth-like gas mixture, prescribed CO₂ and the native idealized RCEMIP ozone profile. Ozone is an analytic altitude profile, not interactive chemistry. Other trace gases retain the pinned engine's prescribed values. Aerosol emissions, pollution chemistry and chemical feedbacks are absent. The upper boundary is finite; space weather, atmospheric escape and a thermosphere are absent.

The native discretization, quasi-monotone tracer limiter, ARS343 implicit/explicit integration and hyperdiffusion remain in the solver. Vertical turbulent diffusion is implicit. The fourth-order vorticity coefficient is 0.150 × 1.238, divergence damping factor 5 and Prandtl number 1, following the engine's default scaling. An upper sponge damps only vertical velocity above 80% of the model top, with a sine-squared ramp to 0.1 s⁻¹. The prognostic total energy is retained, so removed resolved kinetic energy is converted through the total-energy temperature diagnostic; this is numerical damping, not resolved wave breaking. Custom surface equations are advanced by the same integrator. No artificial temperature relaxation toward an Earth climatology is added. Float64 is required in this delivery; substituting Float32 needs a separate precision and budget study. Restart time is explicitly stored without Float32 century-scale rounding.

The solver uses sixteen Newton iterations per implicit stage, updating its Jacobian at every iteration. Native implicit microphysics updates density weighting, terminal velocities and surface precipitation exchange at the current iterate. The bulk microphysical process rates themselves remain cached at the explicit stage according to the pinned engine's scheme. This is not a claim that every microphysical rate is solved fully implicitly. Timestep and nonlinear-solver convergence both matter; the upstream one-iteration default and explicit precipitation split did not pass the expanded wet/frozen conservation checks. Sixteen iterations were selected after an eight-versus-sixteen comparison reduced the wet-case water residual to near floating-point roundoff. The benchmark includes this additional computational cost.

Read the native implementation and its literature through [ClimaAtmos documentation](https://clima.github.io/ClimaAtmos.jl/dev/), [GPU support](https://clima.github.io/ClimaAtmos.jl/dev/gpu_and_mpi/) and [surface conditions](https://clima.github.io/ClimaAtmos.jl/dev/surface_conditions/). The custom extension is `source/UrbanPlanet.jl`; it is not a validated component supplied by the CliMA authors.

The inherited cloud-fraction closure is `GridScaleCloud`: a grid box is fully cloudy or clear from grid-mean conditions. This is a substantial approximation at the default resolution, even though cloud mass and radiation evolve. Comparing the engine's quadrature cloud closure and refining the grid are scientific follow-up priorities, not completed validation. The aerodynamic boundary is an effective city surface with bulk roughness, not a resolved roof/street geometry or a modeled urban roughness sublayer; a building height parameter does not mean that building is present in the grid.

Cloud optics retain the pinned native assumptions: liquid effective radius follows the Liu–Hallett closure with a prescribed droplet number concentration of 10⁸ m⁻³, while ice effective radius is fixed at 25 μm. The native aerosol/liquid-water calibration coefficients for droplet number are all zero in this configuration. There is no interactive aerosol activation or urban particulate source. These assumptions can materially change cloud radiative feedbacks; one-moment cloud mass does not determine a full particle-size distribution. See the pinned [radiation input implementation](https://github.com/CliMA/ClimaAtmos.jl/blob/352fe9846d309c55ff3183f2fab76a3df2a8c62c/src/parameterized_tendencies/radiation/update_inputs.jl).

## Planet and initial state

| Quantity | Default assumption |
|---|---:|
| Radius | 6,371,000 m |
| Gravity | 9.81 m s⁻² |
| Sidereal rotation period | 86,164 s |
| Orbital period | 360 × 86,400 s |
| Obliquity | 23.44° |
| Eccentricity | 0 |
| Stellar irradiance at reference distance | 1,361 W m⁻² |
| Nominal surface pressure | 100,000 Pa |
| CO₂ | 400 ppm |
| Initial accessible surface water | 500 kg m⁻² everywhere |
| Initial structural/surface temperature | 295 K |
| Initial atmospheric specific humidity | 2 × 10⁻⁶ |

Initial atmospheric temperature approaches 210 K aloft from 280 K at the surface with an 8 km exponential scale. Pressure is obtained from the corresponding hydrostatic integral. A 0.01 K longitude-dependent perturbation initiates asymmetry; member number changes its phase deterministically. Initial winds follow the native zero-wind initialization. The initial atmosphere and surface are deliberately out of equilibrium, so initial transients are expected.

Gravity is held constant with height in the native thermodynamics and initial hydrostatic profile. Deep-atmosphere geometry accounts for changing spherical area; it does not add a resolved planetary interior or an inverse-square gravity profile. Geothermal heat is absent from the three finite structural stores.

Astronomy is evaluated from an elliptic Kepler orbit and fixed spin axis, with daylight/night, latitude, longitude and obliquity. Phase reduction uses Float64 before field operations. The default circular orbit has no perihelion variation. For eccentricity experiments, perihelion and the ascending equinox coincide by convention; there is no precession. “Day” in output means 86,400 seconds and is not exactly the sidereal rotation period. The artificial calendar is elapsed model time, not Gregorian years.

## Urban thermal and water equations

Each horizontal column has three thermal stores: surface, middle structure and deep structure. Conductances and heat capacities are per unit horizontal plan area. The deep store has finite heat capacity; it is not an infinite fixed-temperature sink.

Let `Ts`, `Tm`, `Td` be their temperatures, `H` the surface energy including water phase enthalpy, `Hm` and `Hd` the other structural energies, and `W` the finite liquid-plus-ice water mass. With upward radiative and turbulent energy fluxes `R` and `F`, positive downward precipitation mass `P` and deposited precipitation energy `Jp`, the coupling is

```
dH/dt  = Qwaste - R - F - Gsm (Ts - Tm) + Jp
dHm/dt = Gsm (Ts - Tm) - Gmd (Tm - Td)
dHd/dt = Gmd (Tm - Td)
dW/dt  = P - E
Tm     = Tf + Hm/Cm
Td     = Tf + Hd/Cd
```

`E` is upward evaporation/sublimation; deposition gives negative `E`. The identical turbulent and precipitation exchanges are applied to the atmospheric and surface inventories with opposite signs. Native precipitation energy and thermodynamic reference energies are retained, including the energy transported with water. Surface turbulent energy already includes the native vapor sensible/latent transport; it is not counted twice.

The pinned engine's prognostic-EDMF precipitation cache omits the falling water's kinetic energy even though its atmospheric sedimentation tendency transports it. The custom interface explicitly adds the matching local bottom-boundary kinetic-energy flux for cloud liquid, cloud ice, rain and snow, using the same updraft/environment mass fluxes and geometric weights. It deposits this energy as surface heat. It does not alter a prognostic state to force a global budget to close. The numerical suite checks this interface directly against the native sedimentation tendency, in addition to checking integrated energy. Relevant pinned source: [sedimentation transport](https://github.com/CliMA/ClimaAtmos.jl/blob/352fe9846d309c55ff3183f2fab76a3df2a8c62c/src/prognostic_equations/water_advection.jl) and [precipitation cache](https://github.com/CliMA/ClimaAtmos.jl/blob/352fe9846d309c55ff3183f2fab76a3df2a8c62c/src/cache/microphysics_cache.jl).

The surface energy is `H = Cs (Ts - Tf) + Wi ui(Ts) + Wl ul(Ts)`, using the native liquid/ice internal-energy references and heat capacities. Below freezing all water is ice; above freezing it is liquid; across the latent-energy interval temperature remains at freezing while phase masses change. This supplies latent heat of melting/freezing and a consistent sublimation energy difference. It assumes local thermal equilibrium between the accessible water and the surface store. It does not resolve water depth, snow layers, liquid drainage or ice mechanics.

There is no external water replenishment, leakage, ocean, aquifer or transport between surface columns. Precipitation stays in the local accessible reservoir. Atmosphere-mediated transport can redistribute water. A 500 kg m⁻² reservoir represents an assumed distributed water supply (about 0.5 m liquid equivalent), not automatically a physically plausible water film on roofs. This assumption strongly affects the climate and should be varied.

Surface exchange uses native Monin–Obukhov similarity with momentum and scalar roughness. The effective humidity approaches saturation with `beta = evaporation_efficiency × clamp(W / water_scale, 0, 1)` on evaporation; deposition is not suppressed. Positive evaporation is capped before coupling at 0.1 of the available reservoir per timestep as a stage safety margin. This is a flux constraint, not a post-step mass repair. Surface water negativity stops the run. Saturation blends over liquid and ice according to their mass fractions; a dry surface uses liquid saturation above freezing and ice saturation below freezing to admit dew or frost. Exchange height is measured from the flat model boundary without a separate aerodynamic displacement-height correction. The bulk closure cannot represent winds inside individual street canyons.

## Material classes and radiation

| Parameter | Low-density residential | High-density residential | Commercial |
|---|---:|---:|---:|
| Material shortwave albedo | 0.20 | 0.18 | 0.22 |
| Roof fraction | 0.35 | 0.50 | 0.65 |
| Building height (m) | 12 | 30 | 50 |
| Canyon width (m) | 24 | 20 | 25 |
| Surface heat capacity (J m⁻² K⁻¹) | 600,000 | 900,000 | 1,200,000 |
| Middle capacity (J m⁻² K⁻¹) | 2,000,000 | 3,000,000 | 4,000,000 |
| Deep capacity (J m⁻² K⁻¹) | 6,000,000 | 9,000,000 | 12,000,000 |
| Surface–middle conductance (W m⁻² K⁻¹) | 4 | 5 | 6 |
| Middle–deep conductance (W m⁻² K⁻¹) | 0.5 | 0.5 | 0.5 |
| Waste heat (W m⁻²) | 20 | 40 | 60 |
| Evaporation efficiency | 0.30 | 0.20 | 0.10 |

These are inherited scenario choices with an explicit middle/deep split, not calibrated material databases. The effective canyon sky-view factor is `v = 1/(sqrt(1+(height/width)^2)+height/width)`. The shortwave albedo is `roof_fraction*a + (1-roof_fraction)*a*v/[1-a*(1-v)]`. This simple multiple-reflection closure is isotropic and does not resolve orientations, sunlit/shaded walls or ray tracing. Bulk ice cover blends albedo toward 0.55 using `1-exp(-ice_mass/10)` with mass in kg m⁻². Roughness momentum length is 5% of building height, scalar length 0.02 m, and moisture availability scale 150 kg m⁻². The lowest air level must be sufficiently above the effective roughness.

Waste heat is an imposed external energy input at the surface, constant in space and time. At 40 W m⁻² the global power is approximately 2.04 × 10¹⁶ W. This is not computed from population, industry, HVAC, electricity generation or fuel chemistry. Changing it changes the energy budget explicitly. No urban expansion, maintenance, material degradation, fire or economic feedback is modeled.

## Conservation, output and interpretation

Annual temperature statistics use duration weights. Default 360-day year boundaries align with daily segments. For other orbital periods, a segment crossing an anniversary is treated as constant at its saved segment mean for the overlapping fractions; sub-segment fluctuations are not reconstructed. Annual water/ice inventory statistics use saved segment-end states with the same weights. Annual restart retention keeps the first completed segment on or after each model-year boundary.

Native quadrature calculates atmosphere-plus-surface energy, total water and dry-air inventories. External energy is integrated at the same numerical stages as the surface, using top-of-atmosphere net radiation and prescribed waste heat. Deep-atmosphere top area is accounted for. Residuals are measured relative to the original checkpoint baseline across sessions; segment energy closure is also gated to prevent compensating errors from hiding in a cumulative average. A stage-integrated surface temperature supplies time-and-area means without sampling only one phase of the day. NetCDF remaps are for analysis and display, not for computing conservation closure.

Accepted segment states are checked using grid-mean atmospheric temperature before the native Newton-stage temperature floor is applied. Grid-mean states below that 150 K floor or above the reviewed 400 K atmospheric bound are rejected, as are negative atmospheric total water or a condensate/total-water inconsistency beyond the explicit numerical tolerance. This check does not independently audit every internal subgrid thermodynamic state. The floor remains an internal solver safeguard, not an accepted grid-mean temperature adjustment.

A completely dry initial planet is permitted. Relative error is undefined for a zero reference inventory. For initial total water at or below 10⁻¹² kg m⁻², an explicit 10⁻¹² kg m⁻² absolute inventory-change bound replaces the relative water criterion. This is comparable to double-precision roundoff against the roughly 10⁴ kg m⁻² atmospheric mass column. The actual absolute residual is saved, and relative error is recorded as undefined (`null`), not as zero. This does not modify the water state. Larger initial water inventories retain the usual relative criterion. The budget plot divides each error by its applicable acceptance threshold.

Longwave surface emissivity is explicitly 0.95 in all bands by default, including the bulk ice-covered state. It is an assumed effective emissivity; spectral material properties and resolved longwave canyon exchange are absent.

Daily mean maps include surface temperature, precipitation/rain-snow partition, evaporation, cloud fraction, top-of-atmosphere clear/all-sky fluxes, accessible water, ice and deep structural temperature. Selected 3-D fields are saved at the first segment, monthly and at the final segment. A snapshot is not a monthly mean. The native `hus` field is total specific water including condensates, not vapor-only relative humidity. Zonal sections count the duplicated longitude seam only once. Output latitude/longitude pixels do not determine native model resolution. Fine street-scale or hourly extrema cannot be reconstructed from daily mean maps.

Numerical verification must be followed by longer stability tests, timestep and radiation-cadence refinement, spatial refinement, water/material sensitivity, matched unheated controls and multiple initial perturbations. Compare equal post-spin-up windows and climate distributions; chaotic weather should not be expected to match pointwise indefinitely. Year-to-year variation is not an independent-sample uncertainty estimate. Ten spin-up years is only an initial analysis choice. A 100-year integration with ten years excluded provides 90 analysis years.

The current physical formulation excludes resolved buildings and indoor energy balances, horizontal surface hydrology and infrastructure, interactive aerosols/chemistry, ocean circulation, vegetation/ecology, demographics, tectonics, weathering and space physics. These omissions can matter. Adding equations without defensible parameters, coupling and validation would not make the result more accurate. The notebook is a base for measured model development and uncertainty studies, not a claim to have captured every detail.
