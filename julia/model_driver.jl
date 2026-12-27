# SPDX-License-Identifier: Apache-2.0
import ClimaComms
ClimaComms.@import_required_backends
if get(ENV, "CLIMACOMMS_DEVICE", "CPU") == "CUDA"
    import CUDA
    CUDA.functional() || error("CUDA is not functional")
    CUDA.allowscalar(false)
end
import ClimaAtmos as CA
import ClimaCore: Fields
import ClimaParams as CP
import JSON3
import Dates
import TOML
include("UrbanPlanet.jl")
using .UrbanPlanet

function write_json(path, data)
    mkpath(dirname(path))
    tmp = path * ".tmp"
    open(tmp, "w") do io
        JSON3.pretty(io, data)
    end
    mv(tmp, path; force = true)
end

function build_model(config; column = false, radiation = true, convection = true)
    FT = config["numerics"]["precision"] == "float64" ? Float64 : Float32
    n, p, u = config["numerics"], config["planet"], config["urban"]
    override = Dict(
        "planet_radius" => Dict("value" => p["radius_m"], "type" => "float"),
        "angular_velocity_planet_rotation" => Dict("value" => 2pi/p["rotation_seconds"], "type" => "float"),
        "gravitational_acceleration" => Dict("value" => p["gravity_m_s2"], "type" => "float"),
        "CO2_fixed_value" => Dict("value" => p["co2_ppm"]*1e-6, "type" => "float"),
    )
    overrides_path = joinpath(config["run_dir"], "parameters.toml")
    mkpath(dirname(overrides_path))
    open(io -> TOML.print(io, override), overrides_path, "w")
    pd = CP.create_toml_dict(FT; override_file = overrides_path)
    micro = CA.NonEquilibriumMicrophysics1M()
    params = CA.ClimaAtmosParameters(pd; microphysics_model = micro)
    city = UrbanPlanet.City(FT, u, CA.Parameters.thermodynamics_params(params), n["dt_seconds"])
    grid = column ? CA.ColumnGrid(FT; z_elem=n["levels"], z_max=FT(n["top_m"]),
        dz_bottom=FT(n["bottom_layer_m"])) :
        CA.SphereGrid(FT; h_elem=n["h_elem"], z_elem=n["levels"], nh_poly=3,
            radius=FT(p["radius_m"]), z_max=FT(n["top_m"]),
            dz_bottom=FT(n["bottom_layer_m"]), deep_atmosphere=true,
            topography=CA.NoTopography(), bubble=true)
    initial = UrbanPlanet.InitialAtmosphere{FT}(FT(p["pressure_pa"]),
        FT(p["initial_air_temperature_k"]), FT(p["initial_upper_temperature_k"]),
        FT(8000), FT(p["initial_specific_humidity"]), FT(config["member"] * 2.399963229728653))
    defaults = convection ? CA.Presets.prognostic_edmf_1m(FT) : CA.Presets.nonequil_moist_1m()
    return CA.AtmosModel(grid; params, setup=initial, defaults,
        surface=CA.AtmosSurface(; temperature=city, flux_scheme=UrbanPlanet.CityExchange(city),
            surface_albedo=UrbanPlanet.CityAlbedo(city)),
        insolation=UrbanPlanet.Orbit{Float64}(p["year_days"]*86400., p["rotation_seconds"],
            p["obliquity_degrees"], p["eccentricity"], p["solar_constant_w_m2"]),
        radiation_mode=radiation ? CA.RRTMGPI.AllSkyRadiationWithClearSkyDiagnostics(
            reset_rng_seed=true, deep_atmosphere=true) : nothing,
        microphysics_model=micro, microphysics_tendency_timestepping=CA.Implicit(),
        # Limit tracer transport and treat stiff vertical turbulent diffusion implicitly.
        limiter=CA.QuasiMonotoneLimiter(), diff_mode=CA.Implicit(),
        hyperdiff=CA.Hyperdiffusion{FT}(; ν₄_vorticity_coeff=FT(.150*1.238),
            divergence_damping_factor=FT(5), prandtl_number=FT(1)),
        rayleigh_sponge=CA.RayleighSponge{FT}(; zd=FT(.8*n["top_m"]),
            α_uₕ=FT(0), α_w=FT(.1), α_tracer=FT(0)),
        # Deterministic cloud reconstruction is needed at every daily restart.
        reproducible_restart=true,
    )
end

function register_diagnostics()
    D = CA.Diagnostics
    D.add_diagnostic_variable!(short_name="citywater", units="kg m^-2",
        long_name="Finite accessible urban water, liquid plus ice", compute=(Y,p,t)->Y.sfc.water)
    D.add_diagnostic_variable!(short_name="cityice", units="kg m^-2",
        long_name="Surface ice water equivalent", compute=(Y,p,t)->
            UrbanPlanet.thermal_state.(Y.sfc.heat,Y.sfc.water,p.atmos.surface.temperature).ice)
    D.add_diagnostic_variable!(short_name="citydeep", units="K",
        long_name="Deep structural temperature", compute=(Y,p,t)->
            p.atmos.surface.temperature.freeze_temperature .+
                Y.sfc.heat_deep ./ p.atmos.surface.temperature.capacity_deep)
end

function diagnostic_config(config, endpoint; enabled=true)
    enabled || return CA.DiagnosticsConfig(default=false)
    step = config["run"]["segment_seconds"]
    specs = [name => (; period="$(step)secs", reduction="average") for name in
        ["ts","pr","prsn","evspsbl","rsdt","rsut","rlut","rsutcs","rlutcs","clt","citywater","cityice","citydeep"]]
    total = round(Int, config["run"]["years"]*config["planet"]["year_days"]*86400)
    if endpoint == step || endpoint % (config["output"]["volume_snapshot_days"]*86400) == 0 || endpoint == total
        append!(specs, [name => (; period="$(step)secs", reduction="inst") for name in ["ta","ua","va","hus","pfull"]])
    end
    return CA.DiagnosticsConfig(default=false, additional=specs,
        interpolation_num_points=(config["output"]["nlon"],config["output"]["nlat"],config["numerics"]["levels"]))
end

function simulation(model, config, endpoint, out; restart=nothing, diagnostics=true)
    return CA.AtmosSimulation(model; dt=config["numerics"]["dt_seconds"],
        t_end=endpoint, start_date=Dates.DateTime(2000,1,1), job_id="urban_planet",
        # Coupled precipitation uses the same implicit stage on both sides.
        # The upstream one-iteration default did not pass wet/ice budget tests.
        ode_config=CA.CTS.IMEXAlgorithm(CA.CTS.ARS343(),CA.CTS.NewtonsMethod(;
            max_iters=16, update_j=CA.CTS.UpdateEvery(CA.CTS.NewNewtonIteration))),
        output_dir=out, output_dir_style="removepreexisting", restart_file=restart,
        checkpoint_frequency=Inf, diagnostics=diagnostic_config(config, endpoint; enabled=diagnostics),
        callback_kwargs=(; dt_rad="$(config["numerics"]["radiation_seconds"])secs", check_nan_every=20),
        verbose=true)
end

function main(config_path)
    config = JSON3.read(read(config_path, String), Dict{String,Any})
    register_diagnostics()
    model = build_model(config)
    actual_device = string(ClimaComms.device(model.grid))
    if config["run"]["require_gpu"] && !occursin("CUDA", actual_device)
        error("A CUDA GPU was required, but model device is $actual_device")
    end
    root = config["run_dir"]
    total = round(Int, config["run"]["years"]*config["planet"]["year_days"]*86400)
    segment = config["run"]["segment_seconds"]
    start = config["run"]["start_seconds"]
    checkpoint_path = get(config["run"], "restart_file", nothing)
    baseline = get(config["run"], "baseline", nothing)
    wall_start = time()
    timings = Float64[]
    for endpoint in (start+segment):segment:total
        if time()-wall_start > config["run"]["session_hours"]*3600 || isfile(joinpath(root,"STOP"))
            break
        end
        out = joinpath(root, "segments", lpad(string(endpoint),12,'0'))
        ispath(out) && error("Output already exists: $out; restore only a committed checkpoint into fresh scratch")
        sim = simulation(model, config, endpoint, out; restart=checkpoint_path)
        before = UrbanPlanet.check_state(sim.integrator.u, sim.integrator.p, sim.integrator.t)
        isnothing(baseline) && (baseline = before)
        wall = time()
        result = CA.solve_atmos!(sim)
        elapsed = time()-wall
        result.ret_code == :success || error("Atmospheric solve failed; no commit published")
        abs(Float64(sim.integrator.t)-endpoint) < 1e-5 || error("Run stopped before the segment endpoint")
        stats = Dict{String,Any}(UrbanPlanet.check_state(sim.integrator.u, sim.integrator.p, sim.integrator.t))
        # Exact native quadrature, never calculated from the remapped plotting grid.
        stats["energy_residual_j"] = stats["energy_j"]-baseline["energy_j"]-
            (stats["external_energy_j"]-baseline["external_energy_j"])
        water_error = UrbanPlanet.water_inventory_error(stats["water_kg"],baseline["water_kg"],stats["area_m2"],
            config["checks"]["water_relative_tolerance"],config["checks"]["dry_water_absolute_tolerance_kg_m2"])
        stats["water_relative_error"] = water_error.relative
        stats["water_absolute_error_kg_m2"] = water_error.absolute
        stats["dry_air_relative_error"] = UrbanPlanet.inventory_relative_error(stats["dry_air_kg"],baseline["dry_air_kg"])
        duration = endpoint-baseline["time_seconds"]
        stats["energy_residual_w_m2"] = stats["energy_residual_j"]/stats["area_m2"]/max(duration,1)
        stats["segment_energy_residual_w_m2"] = (stats["energy_j"]-before["energy_j"]-
            (stats["external_energy_j"]-before["external_energy_j"]))/stats["area_m2"]/segment
        stats["segment_mean_surface_temperature_k"] =
            (stats["temperature_integral_k_s"]-before["temperature_integral_k_s"])/segment
        if !water_error.passed ||
           abs(stats["dry_air_relative_error"]) > config["checks"]["dry_air_relative_tolerance"] ||
           abs(stats["energy_residual_w_m2"]) > config["checks"]["energy_tolerance_w_m2"] ||
           abs(stats["segment_energy_residual_w_m2"]) > config["checks"]["energy_tolerance_w_m2"]
            write_json(joinpath(out,"FAILED_BUDGET.json"), stats)
            error("Conservation gate failed. Inspect FAILED_BUDGET.json; do not erase the error with a state fixer.")
        end
        checkpoint_path = UrbanPlanet.checkpoint(sim)
        push!(timings, elapsed)
        report = Dict("endpoint_seconds"=>endpoint,"checkpoint"=>basename(checkpoint_path),
            "baseline"=>baseline,"stats"=>stats,"device"=>actual_device,
            "wall_seconds"=>elapsed,"solver_wall_seconds"=>result.walltime,
            "config_fingerprint"=>config["fingerprint"])
        write_json(joinpath(out,"READY.json"), report)
        println("SEGMENT_READY ", endpoint); flush(stdout)
        if config["run"]["wait_for_archive"]
            deadline=time()+600
            while !isfile(joinpath(out,"ARCHIVED"))
                time()>deadline && error("Persistent archive acknowledgment timed out; completed state retained")
                sleep(1)
            end
        end
        # No century-long in-memory history. The next segment reads its checkpoint.
        sim = nothing
        result = nothing
        GC.gc()
    end
    write_json(joinpath(root,"SESSION_DONE.json"), Dict("segments_this_session"=>length(timings),"device"=>actual_device))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
