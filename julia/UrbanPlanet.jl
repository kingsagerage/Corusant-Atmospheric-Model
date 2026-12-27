# SPDX-License-Identifier: Apache-2.0
# Custom experimental boundary for pinned ClimaAtmos. See MODEL.md for limits.
module UrbanPlanet

import ClimaAtmos as CA
import ClimaAtmos.SurfaceConditions as SC
import ClimaCore: Fields, Geometry, Spaces, InputOutput
import ClimaComms
import Thermodynamics as TD
import SurfaceFluxes as SF
import ClimaParams as CP
import JSON3
import Dates
import LinearAlgebra: dot

const HALF = Fields.half
const RRT = CA.RRTMGP

"""Uniform material parameters; all state fields are allowed to vary spatially."""
struct City{T} <: SC.SurfaceTemperature
    capacity_skin::T
    capacity_middle::T
    capacity_deep::T
    conductance_skin::T
    conductance_deep::T
    waste_heat::T
    initial_temperature::T
    initial_water::T
    water_scale::T
    evaporation_efficiency::T
    roughness_momentum::T
    roughness_scalar::T
    albedo::T
    emissivity::T
    ice_albedo::T
    ice_cover_scale::T
    freeze_temperature::T
    ice_energy_freezing::T
    liquid_energy_freezing::T
    ice_capacity::T
    liquid_capacity::T
    dt::T
end

Base.broadcastable(c::City) = (c,)

function City(::Type{T}, u, tp, dt) where {T}
    tf = TD.Parameters.T_freeze(tp)
    # Difference quotients use the native constant heat capacities and references.
    ei = TD.internal_energy_ice(tp, tf)
    el = TD.internal_energy_liquid(tp, tf)
    ci = TD.internal_energy_ice(tp, tf + one(T)) - ei
    cl = TD.internal_energy_liquid(tp, tf + one(T)) - el
    h_over_w = T(u["building_height_m"] / u["canyon_width_m"])
    svf = inv(sqrt(1 + h_over_w^2) + h_over_w)
    a = T(u["material_albedo"])
    f = T(u["roof_fraction"])
    a_eff = f * a + (1 - f) * a * svf / (1 - a * (1 - svf))
    return City{T}(
        T(u["capacity_skin"]), T(u["capacity_middle"]), T(u["capacity_deep"]),
        T(u["conductance_skin"]), T(u["conductance_deep"]), T(u["waste_heat"]),
        T(u["initial_temperature"]), T(u["initial_water_kg_m2"]),
        T(u["water_scale_kg_m2"]), T(u["evaporation_efficiency"]),
        T(u["building_height_m"] * u["roughness_height_fraction"]),
        T(u["roughness_scalar_m"]), a_eff, T(u["longwave_emissivity"]), T(u["ice_albedo"]),
        T(u["ice_cover_scale_kg_m2"]), tf, ei, el, ci, cl, T(dt),
    )
end

"""Invert conserved top-layer enthalpy and water into temperature and phase masses."""
@inline function thermal_state(h, water, c::City)
    w = max(water, zero(water))
    hi = w * c.ice_energy_freezing
    hl = w * c.liquid_energy_freezing
    ti = c.freeze_temperature + (h - hi) / (c.capacity_skin + w * c.ice_capacity)
    tl = c.freeze_temperature + (h - hl) / (c.capacity_skin + w * c.liquid_capacity)
    liquid = clamp((h - hi) / (c.liquid_energy_freezing - c.ice_energy_freezing), zero(w), w)
    temp = ifelse(h < hi, ti, ifelse(h > hl, tl, c.freeze_temperature))
    return (; temperature = temp, liquid, ice = w - liquid)
end

@inline function surface_enthalpy(temp, water, c::City)
    d = temp - c.freeze_temperature
    ew = ifelse(d >= 0, c.liquid_energy_freezing + c.liquid_capacity * d,
                c.ice_energy_freezing + c.ice_capacity * d)
    return c.capacity_skin * d + water * ew
end

"""Phase controlling saturation; a dry substrate can still collect dew or frost."""
@inline function saturation_liquid_fraction(water, th, c::City)
    w = max(water, zero(water))
    wet_fraction = th.liquid / max(w, eps(typeof(w)))
    dry_fraction = ifelse(th.temperature >= c.freeze_temperature, one(w), zero(w))
    return ifelse(w > eps(typeof(w)), wet_fraction, dry_fraction)
end

"""Inventory error, including a genuinely dry planet with zero reference water."""
function inventory_relative_error(value, reference)
    isfinite(value) && isfinite(reference) || error("Nonfinite inventory")
    if iszero(reference)
        iszero(value) || error("A zero initial inventory became nonzero")
        return zero(value)
    end
    return (value - reference) / reference
end

"""Use an explicit absolute bound when a water inventory is effectively empty.

The relative error is undefined there, so return `nothing`, not a fabricated zero.
This checks a numerical residual and never changes atmospheric or surface water.
"""
function water_inventory_error(value, reference, area, relative_tolerance, absolute_tolerance)
    isfinite(value) && isfinite(reference) && isfinite(area) && area > 0 ||
        error("Invalid water inventory or area")
    absolute = (value-reference)/area
    relative = abs(reference)/area <= absolute_tolerance ? nothing :
        inventory_relative_error(value,reference)
    passed = isnothing(relative) ? abs(absolute) <= absolute_tolerance :
        abs(relative) <= relative_tolerance
    return (; relative, absolute, passed)
end

function CA.Setups.surface_kwargs(space, c::City)
    function initial(lg)
        T = Geometry.float_type(lg.coordinates)
        d = c.initial_temperature - c.freeze_temperature
        return (; heat = surface_enthalpy(c.initial_temperature, c.initial_water, c),
            heat_middle = c.capacity_middle * d, heat_deep = c.capacity_deep * d,
            water = c.initial_water, external_energy = T(0), temperature_integral = T(0))
    end
    return (; sfc = initial.(Fields.local_geometry_field(space)))
end

# Return the full local surface state to the custom pointwise exchange method.
SC.surface_temperature(::City, Y, p, t) = Fields.field_values(Y.sfc)

struct CityExchange{T,C} <: SC.SurfaceParameterization{T}
    city::C
end
CityExchange(c::City{T}) where {T} = CityExchange{T,typeof(c)}(c)
Base.broadcastable(e::CityExchange) = (e,)

function SC.surface_state_to_conditions(
    overrides::SC.SurfaceBoundaryOverrides, e::CityExchange, state, lg,
    ti, rhoi, qi, qli, qii, ui, vi, zi, tp, sfp, stp, microphysics, time,
)
    c = e.city
    T = eltype(tp)
    th = thermal_state(state.heat, state.water, c)
    ts = th.temperature
    dz = zi - lg.coordinates.z
    rhos = SF.surface_density(sfp, ti, rhoi, ts, dz, qi, qli, qii)
    qsat_l = TD.q_vap_saturation(tp, ts, rhos, TD.Liquid())
    qsat_i = TD.q_vap_saturation(tp, ts, rhos, TD.Ice())
    # Smooth phase blend on a finite water reservoir; deposition is not suppressed.
    fl = saturation_liquid_fraction(state.water, th, c)
    qs = fl * qsat_l + (1 - fl) * qsat_i
    qair = max(qi - qli - qii, zero(T))
    beta = c.evaporation_efficiency * clamp(state.water / c.water_scale, zero(T), one(T))
    qsurface = ifelse(qs > qair, qair + beta * (qs - qair), qs)
    moist_override = SC.SurfaceBoundaryOverrides(;
        q_vap = qsurface, u = overrides.u, v = overrides.v, gustiness = overrides.gustiness,
    )
    native = SC.surface_state_to_conditions(
        moist_override, SC.MoninObukhov(; z0m = c.roughness_momentum, z0b = c.roughness_scalar),
        ts, lg, ti, rhoi, qi, qli, qii, ui, vi, zi, tp, sfp, stp, microphysics, time,
    )
    # Cap outward evaporation before applying the SAME flux to both reservoirs.
    # The 0.1 factor is a stage safety margin, not a post-step water correction.
    normal = SC.surface_normal(lg)
    normal_contra = Geometry.Contravariant3Vector(normal, lg)
    evaporation = dot(native.ρ_flux_q_tot, normal_contra)
    cap = T(0.1) * max(state.water, zero(T)) / c.dt
    evap_used = min(evaporation, cap)
    native_energy = dot(native.ρ_flux_h_tot, normal_contra)
    # Native SHF already includes vapor sensible enthalpy transported with E.
    # Retain that reference exactly; fusion/sublimation follow from H(T,water).
    lv0 = TD.Parameters.LH_v0(tp)
    vse = TD.vapor_static_energy(tp, ts, T(0)) # flat city datum has zero geopotential
    energy = native_energy + (evap_used - evaporation) * (vse + lv0)
    shf_used = native_energy - evaporation * lv0 + (evap_used - evaporation) * vse
    buoyancy = SF.buoyancy_flux(sfp, shf_used, evap_used * lv0, ts, rhos, qsurface)
    return merge(native, (; ρ_flux_q_tot = SC.vector_from_component(evap_used, normal),
        ρ_flux_h_tot = SC.vector_from_component(energy, normal), buoyancy_flux = buoyancy))
end

function CA.surface_precipitation_tendency!(dY, Y, p, time, ::City, microphysics)
    @. dY.sfc.heat -= p.precomputed.col_integrated_precip_energy_tendency
    @. dY.sfc.water -= p.precomputed.surface_rain_flux + p.precomputed.surface_snow_flux
    precipitation_kinetic_deposition!(dY, Y, p, p.atmos.turbconv_model)
    return nothing
end

# At the pinned upstream revision the prognostic-EDMF precipitation cache
# contains internal + potential energy, while water_advection.jl also transports
# the falling water's kinetic energy. Deposit that SAME boundary flux as heat.
# This is a local, physical interface flux, not a correction to a global budget.
precipitation_kinetic_deposition!(dY, Y, p, model) = nothing
function precipitation_kinetic_deposition!(dY, Y, p, model::CA.PrognosticEDMFX)
    CA.n_mass_flux_subdomains(model) == 1 || error("Pinned sedimentation scheme supports one updraft")
    bottom(x) = Fields.level(x, 1)
    values(x) = Fields.field_values(bottom(x))
    dest = Fields.field_values(dY.sfc.heat)
    jc = values(Fields.local_geometry_field(Y.c).J)
    jf = Fields.field_values(Fields.level(Fields.local_geometry_field(Y.f).J, HALF))
    ra = values(Y.c.sgsʲs.:(1).ρa)
    u0 = bottom(p.precomputed.ᶜu⁰)
    uj = bottom(p.precomputed.ᶜuʲs.:(1))
    k0 = bottom(p.scratch.ᶜtemp_scalar_3)
    kj = bottom(p.scratch.ᶜtemp_scalar_4)
    species = ((:q_lcl,:ρq_lcl,:ᶜwₗ,:ᶜwₗʲs), (:q_icl,:ρq_icl,:ᶜwᵢ,:ᶜwᵢʲs),
               (:q_rai,:ρq_rai,:ᶜwᵣ,:ᶜwᵣʲs), (:q_sno,:ρq_sno,:ᶜwₛ,:ᶜwₛʲs))
    CA.MatrixFields.unrolled_foreach(species) do (qn,rqn,wn,wjn)
        w = bottom(getproperty(p.precomputed,wn))
        wj = bottom(getproperty(p.precomputed,wjn).:(1))
        k0 .= CA.Kin(w,u0)
        kj .= CA.Kin(wj,uj)
        rq = values(getproperty(Y.c,rqn))
        qj = values(getproperty(Y.c.sgsʲs.:(1),qn))
        wv,wjv = Fields.field_values(w),Fields.field_values(wj)
        k0v,kjv = Fields.field_values(k0),Fields.field_values(kj)
        @. dest += jc/jf * ((rq*wv-ra*qj*wjv)*k0v + ra*qj*wjv*kjv)
    end
    return nothing
end

function CA.surface_temp_tendency!(dY, Y, p, time, c::City)
    # Positive fluxes point from surface to atmosphere.
    rad = isnothing(p.atmos.radiation_mode) ? zero(eltype(Y)) :
        Fields.level(p.radiation.ᶠradiation_flux, HALF).components.data.:1
    lg = Fields.local_geometry_field(Y.sfc)
    energy = Geometry.WVector.(p.precomputed.sfc_conditions.ρ_flux_h_tot, lg).components.data.:1
    moisture = Geometry.WVector.(p.precomputed.sfc_conditions.ρ_flux_q_tot, lg).components.data.:1
    # All conductances are per horizontal plan area. No fixed-temperature sink.
    @. dY.sfc.heat += c.waste_heat - rad - energy - c.conductance_skin *
        (thermal_state(Y.sfc.heat, Y.sfc.water, c).temperature -
         (c.freeze_temperature + Y.sfc.heat_middle / c.capacity_middle))
    @. dY.sfc.heat_middle += c.conductance_skin *
        (thermal_state(Y.sfc.heat, Y.sfc.water, c).temperature -
         (c.freeze_temperature + Y.sfc.heat_middle / c.capacity_middle)) -
        c.conductance_deep * (Y.sfc.heat_middle / c.capacity_middle - Y.sfc.heat_deep / c.capacity_deep)
    @. dY.sfc.heat_deep += c.conductance_deep *
        (Y.sfc.heat_middle / c.capacity_middle - Y.sfc.heat_deep / c.capacity_deep)
    @. dY.sfc.water -= moisture
    @. dY.sfc.temperature_integral += thermal_state(Y.sfc.heat, Y.sfc.water, c).temperature
    # Integrate external energy with the SAME RK stages, persisted in checkpoints.
    # Deep-atmosphere TOA flux is mapped back to the surface area analytically.
    ext = Fields.field_values(dY.sfc.external_energy)
    if isnothing(p.atmos.radiation_mode)
        @. ext += c.waste_heat
    else
        top = Fields.level(p.radiation.ᶠradiation_flux, Spaces.nlevels(axes(Y.c)) + HALF)
        ztop = Fields.level(Fields.coordinate_field(Y.f).z, Spaces.nlevels(axes(Y.c)) + HALF)
        ftop = Fields.field_values(top.components.data.:1)
        zv = Fields.field_values(ztop)
        radius = CA.Parameters.planet_radius(p.params)
        @. ext += c.waste_heat - ftop * (1 + zv / radius)^2
    end
    return nothing
end

"""Bulk ice cover affects shortwave reflectivity; no resolved snowpack geometry."""
struct CityAlbedo{C} <: CA.SurfaceAlbedoModel
    city::C
end

function CA.set_surface_albedo!(Y, p, t, a::CityAlbedo)
    c = a.city
    scratch = p.scratch.temp_field_level
    sv = Fields.field_values(scratch)
    heat = Fields.field_values(Y.sfc.heat)
    water = Fields.field_values(Y.sfc.water)
    @. sv = c.albedo + (c.ice_albedo - c.albedo) *
        (1 - exp(-thermal_state(heat, water, c).ice / c.ice_cover_scale))
    solver = p.radiation.rrtmgp_solver
    RRT.direct_sw_surface_albedo(solver) .= Fields.field2array(scratch)'
    RRT.diffuse_sw_surface_albedo(solver) .= Fields.field2array(scratch)'
    RRT.surface_emissivity(solver) .= c.emissivity
    return nothing
end

"""Elliptic orbit with a fixed spin axis, evaluated in Float64 before GPU broadcasts."""
struct Orbit{T} <: CA.AbstractInsolation
    period::T
    rotation::T
    obliquity::T
    eccentricity::T
    solar_constant::T
end
Base.broadcastable(o::Orbit) = (o,)

function sun_position(o::Orbit, t)
    m = 2pi * mod(Float64(t), o.period) / o.period
    ecc = m
    for _ in 1:12
        ecc -= (ecc - o.eccentricity * sin(ecc) - m) / (1 - o.eccentricity * cos(ecc))
    end
    lam = 2atan(sqrt(1 + o.eccentricity) * sin(ecc / 2),
                sqrt(1 - o.eccentricity) * cos(ecc / 2))
    eps = deg2rad(o.obliquity)
    dec = asin(sin(eps) * sin(lam))
    ra = atan(cos(eps) * sin(lam), cos(lam))
    spin = 2pi * mod(Float64(t), o.rotation) / o.rotation
    beam = o.solar_constant / (1 - o.eccentricity * cos(ecc))^2
    return dec, spin - ra, beam
end

@inline mu_sun(lat, lon, dec, angle) =
    sind(lat) * sin(dec) + cosd(lat) * cos(dec) * cos(deg2rad(lon) + angle)

function CA.set_insolation_variables!(Y, p, t, orbit::Orbit)
    T = eltype(p.params)
    dec, angle, beam = T.(sun_position(orbit, t))
    coords = Fields.coordinate_field(Fields.level(Y.c, 1))
    solver = p.radiation.rrtmgp_solver
    mu = Fields.array2field(RRT.cos_zenith(solver), axes(coords))
    flux = Fields.array2field(RRT.toa_sw_flux_dn(solver), axes(coords))
    if :lat in propertynames(coords)
        @. mu = max(mu_sun(coords.lat, coords.long, dec, angle), eps(T))
        @. flux = ifelse(mu_sun(coords.lat, coords.long, dec, angle) > 0, beam, zero(T))
    else
        mu .= max(mu_sun(T(0), T(0), dec, angle), eps(T))
        flux .= ifelse(mu_sun(T(0), T(0), dec, angle) > 0, beam, zero(T))
    end
    return nothing
end

struct InitialAtmosphere{T}
    surface_pressure::T
    temperature_bottom::T
    temperature_top::T
    scale_height::T
    humidity::T
    phase::T
end

function CA.Setups.center_initial_condition(s::InitialAtmosphere, lg, params)
    T = eltype(params)
    z = lg.coordinates.z
    tp = CA.Parameters.thermodynamics_params(params)
    rd = TD.Parameters.R_d(tp)
    rv = TD.Parameters.R_v(tp)
    r = (1 - s.humidity) * rd + s.humidity * rv
    g = TD.Parameters.grav(tp)
    delta = s.temperature_bottom - s.temperature_top
    temp = s.temperature_top + delta * exp(-z / s.scale_height)
    integ = s.scale_height / s.temperature_top *
        log((s.temperature_top * exp(z / s.scale_height) + delta) / s.temperature_bottom)
    pres = s.surface_pressure * exp(-g / r * integ)
    if :lat in propertynames(lg.coordinates)
        temp += T(0.01) * cosd(lg.coordinates.lat)^2 *
            sin(deg2rad(lg.coordinates.long) + s.phase) * exp(-z / T(5000))
    end
    return CA.Setups.physical_state(; T = temp, p = pres, q_tot = s.humidity)
end

function raw_air_temperature(Y, p)
    tp = CA.Parameters.thermodynamics_params(p.params)
    return @. TD.air_temperature(tp, Y.c.ρe_tot/Y.c.ρ - p.precomputed.ᶜK - p.core.ᶜΦ,
        p.precomputed.ᶜq_tot_nonneg, p.precomputed.ᶜq_liq, p.precomputed.ᶜq_ice)
end

function inventories(Y, p, time)
    c = p.atmos.surface.temperature
    integral = CA.horizontal_integral_at_boundary
    area = integral(one.(Y.sfc.water))
    energy_air = sum(Y.c.ρe_tot)
    energy_city = integral(Y.sfc.heat .+ Y.sfc.heat_middle .+ Y.sfc.heat_deep)
    water_air = sum(Y.c.ρq_tot)
    water_city = integral(Y.sfc.water)
    temp = thermal_state.(Y.sfc.heat, Y.sfc.water, c).temperature
    phase = thermal_state.(Y.sfc.heat, Y.sfc.water, c)
    # Do not mistake the native Newton-stage temperature floor for a physically
    # valid accepted state. Inspect temperature BEFORE that floor is applied.
    air_temp = raw_air_temperature(Y, p)
    qtotal = Y.c.ρq_tot ./ Y.c.ρ
    return Dict(
        "time_seconds" => Float64(time), "area_m2" => Float64(area),
        "energy_j" => Float64(energy_air + energy_city),
        "external_energy_j" => Float64(integral(Y.sfc.external_energy)),
        "temperature_integral_k_s" => Float64(integral(Y.sfc.temperature_integral) / area),
        "water_kg" => Float64(water_air + water_city),
        "water_air_kg" => Float64(water_air), "water_surface_kg" => Float64(water_city),
        "mass_air_kg" => Float64(sum(Y.c.ρ)),
        "dry_air_kg" => Float64(sum(Y.c.ρ) - water_air),
        "surface_temperature_k" => Float64(integral(temp) / area),
        "min_surface_temperature_k" => Float64(minimum(temp)),
        "max_surface_temperature_k" => Float64(maximum(temp)),
        "min_surface_water_kg_m2" => Float64(minimum(Y.sfc.water)),
        "surface_ice_kg" => Float64(integral(phase.ice)),
        "min_raw_air_temperature_k" => Float64(minimum(air_temp)),
        "max_raw_air_temperature_k" => Float64(maximum(air_temp)),
        "min_total_specific_water" => Float64(minimum(qtotal)),
        "max_water_partition_excess" => Float64(maximum(
            p.precomputed.ᶜq_liq .+ p.precomputed.ᶜq_ice .- qtotal)),
    )
end

function check_state(Y, p, time)
    stats = inventories(Y, p, time)
    all(isfinite, values(stats)) || error("Nonfinite planetary inventories")
    minimum(parent(Y.c.ρ)) > 0 || error("Nonpositive air density")
    all(isfinite, parent(Y)) || error("Nonfinite prognostic state")
    stats["min_raw_air_temperature_k"] >= CA.Parameters.T_min_sgs(p.params)-1e-6 ||
        error("Accepted atmosphere activates the native temperature floor: " *
            string(stats["min_raw_air_temperature_k"]) * " K")
    stats["max_raw_air_temperature_k"] < 400 || error("Atmosphere outside reviewed thermal range")
    stats["min_total_specific_water"] >= -1e-10 || error("Negative atmospheric total water")
    stats["max_water_partition_excess"] <= 1e-7 || error("Condensed water exceeds total water")
    stats["min_surface_water_kg_m2"] >= -1e-7 || error("Negative water: timestep convergence required")
    140 < stats["min_surface_temperature_k"] < 380 || error("Surface outside reviewed thermal range")
    stats["max_surface_temperature_k"] < 380 || error("Surface too hot for this model's reviewed regime")
    return stats
end

"""Write integer model time without the upstream Float32 checkpoint-time rounding."""
function checkpoint(sim)
    it = sim.integrator
    seconds = round(Int64, Float64(it.t))
    path = joinpath(sim.output_dir, "day$(seconds ÷ 86400).$(seconds % 86400).hdf5")
    writer = InputOutput.HDF5Writer(path, ClimaComms.context(it.u.c))
    try
        InputOutput.HDF5.write_attribute(writer.file, "time", Float64(it.t))
        InputOutput.HDF5.write_attribute(writer.file, "atmos_model_hash", CA.hash_physics(it.p.atmos))
        InputOutput.write!(writer, it.u, "Y")
    finally
        close(writer)
    end
    return path
end

end
