# SPDX-License-Identifier: Apache-2.0
# Executes the SAME moist/cloud/radiation/surface physics at an explicit test grid.
include("model_driver.jl")
import Test
import LinearAlgebra

function native_checks(config_path, output_root)
    c = JSON3.read(read(config_path, String), Dict{String,Any})
    c["run_dir"] = output_root
    c["numerics"] = Dict("precision"=>"float64", "h_elem"=>1, "levels"=>12,
        "dt_seconds"=>20, "radiation_seconds"=>60, "top_m"=>40000., "bottom_layer_m"=>200.)
    c["run"]["segment_seconds"] = 600
    c["output"]["nlon"] = 24; c["output"]["nlat"] = 12
    register_diagnostics()
    model = build_model(c)
    if c["run"]["require_gpu"] && !occursin("CUDA",string(ClimaComms.device(model.grid)))
        error("Tests required CUDA but the model is on another device")
    end
    city = model.surface.temperature
    counts = Dict{String,Any}()
    Test.@testset "Surface enthalpy and phase consistency" begin
        for water in (0., 1e-8, 10., 500.), temp in (230.,270.,275.,295.,330.)
            heat=UrbanPlanet.surface_enthalpy(temp,water,city)
            th=UrbanPlanet.thermal_state(heat,water,city)
            Test.@test isapprox(th.temperature,temp;atol=2e-10)
            Test.@test isapprox(th.liquid+th.ice,water;atol=1e-12)
            Test.@test th.liquid>=0 && th.ice>=0
        end
        for fraction in (0.,.25,.5,.75,1.)
            water=500.
            heat=water*(city.ice_energy_freezing+fraction*(city.liquid_energy_freezing-city.ice_energy_freezing))
            th=UrbanPlanet.thermal_state(heat,water,city)
            Test.@test th.temperature ≈ city.freeze_temperature
            Test.@test th.liquid ≈ fraction*water atol=1e-8
        end
        for (temp,expected) in ((295.,1.),(260.,0.))
            th=UrbanPlanet.thermal_state(UrbanPlanet.surface_enthalpy(temp,0.,city),0.,city)
            Test.@test UrbanPlanet.saturation_liquid_fraction(0.,th,city) == expected
        end
        Test.@test UrbanPlanet.inventory_relative_error(0.,0.) == 0.
        Test.@test_throws ErrorException UrbanPlanet.inventory_relative_error(1e-20,0.)
        dry_error=UrbanPlanet.water_inventory_error(1e-25,0.,1.,1e-9,1e-12)
        Test.@test dry_error.passed
        Test.@test isnothing(dry_error.relative)
        Test.@test dry_error.absolute == 1e-25
        Test.@test !UrbanPlanet.water_inventory_error(2e-12,0.,1.,1e-9,1e-12).passed
    end
    Test.@testset "Astronomy and thermal exchange" begin
        orbit=model.insolation
        for t in (0.0,86400.0,360.0 * 86400*99+43200.0)
            dec,angle,beam=UrbanPlanet.sun_position(orbit,t)
            mus=[UrbanPlanet.mu_sun(asind(-1+(j-.5)*2/300), (i-.5)*360/600, dec, angle)
                 for j in 1:300, i in 1:600]
            Test.@test isapprox(sum(max.(mus,0))/length(mus),.25;atol=2e-4)
            if orbit.eccentricity == 0
                Test.@test beam ≈ orbit.solar_constant
            else
                Test.@test orbit.solar_constant/(1+orbit.eccentricity)^2*(1-1e-12) <= beam <=
                    orbit.solar_constant/(1-orbit.eccentricity)^2*(1+1e-12)
            end
        end
        for (t1,t2,t3) in ((295.,280.,270.),(230.,280.,300.))
            q12=city.conductance_skin*(t1-t2)
            q23=city.conductance_deep*(t2-t3)
            Test.@test -q12+(q12-q23)+q23 ≈ 0 atol=1e-12
        end
    end
    run_native(name,endpoint; restart=nothing,diagnostics=false) = begin
        out=joinpath(output_root,name)
        ispath(out) && error("Test output already exists: $out")
        s=simulation(model,c,endpoint,out;restart,diagnostics)
        a=UrbanPlanet.check_state(s.integrator.u,s.integrator.p,s.integrator.t)
        result=CA.solve_atmos!(s)
        Test.@test result.ret_code == :success
        b=UrbanPlanet.check_state(s.integrator.u,s.integrator.p,s.integrator.t)
        Test.@test Float64(s.integrator.t) ≈ endpoint
        residual=(b["energy_j"]-a["energy_j"]-(b["external_energy_j"]-a["external_energy_j"])) /
            b["area_m2"]/max(endpoint-a["time_seconds"],1)
        water_error=UrbanPlanet.water_inventory_error(b["water_kg"],a["water_kg"],b["area_m2"],
            1e-9,c["checks"]["dry_water_absolute_tolerance_kg_m2"])
        Test.@test water_error.passed
        Test.@test abs(residual) < .01
        checkpoint=UrbanPlanet.checkpoint(s)
        return s,checkpoint,b,residual
    end
    Test.@testset "Native coupled dynamics, budgets, diagnostics and restart" begin
        whole,_,whole_stats,whole_error=run_native("continuous",1200;diagnostics=true)
        # Independently compare the actual sedimentation RHS with the local
        # surface deposition flux. This exercises liquid, ice and kinetic energy.
        y,pc=whole.integrator.u,whole.integrator.p
        dy=similar(y); dy .= 0
        CA.vertical_advection_of_water_tendency!(dy,y,pc,whole.integrator.t)
        CA.surface_precipitation_tendency!(dy,y,pc,whole.integrator.t,
            model.surface.temperature,model.microphysics_model)
        hi=CA.horizontal_integral_at_boundary
        boundary_energy=(sum(dy.c.ρe_tot)+hi(dy.sfc.heat))/whole_stats["area_m2"]
        boundary_water=(sum(dy.c.ρq_tot)+hi(dy.sfc.water))/whole_stats["area_m2"]
        Test.@test abs(boundary_energy)<1e-8
        Test.@test abs(boundary_water)<1e-12
        counts["precipitation_boundary_energy_residual_w_m2"]=boundary_energy
        counts["precipitation_boundary_water_residual_kg_m2_s"]=boundary_water
        first,cp,first_stats,_=run_native("first",600)
        resumed,_,resume_stats,resume_error=run_native("resumed",1200;restart=cp)
        Test.@test isapprox(whole_stats["water_kg"],resume_stats["water_kg"];rtol=1e-10)
        Test.@test isapprox(whole_stats["energy_j"],resume_stats["energy_j"];rtol=1e-10)
        # Record actual state difference; do not infer reproducibility from a file existing.
        dif=maximum(abs.(parent(whole.integrator.u) .- parent(resumed.integrator.u)))
        counts["maximum_restart_state_absolute_difference_mixed_units"]=dif
        Test.@test dif < 1e-5
        counts["continuous_energy_residual_w_m2"]=whole_error
        counts["resumed_energy_residual_w_m2"]=resume_error
        counts["continuous_final_inventories"]=whole_stats
        counts["resumed_final_inventories"]=resume_stats
        counts["native_diagnostic_directory"]=whole.output_dir
    end
    counts["passed"]=true
    counts["device"]=string(ClimaComms.device(model.grid))
    counts["model_commit"]=c["model_commit"]
    counts["scope"]="1200-second numerical verification on h_elem=1, 12 layers; NOT climate validation"
    counts["gpu_verified"]=occursin("CUDA",counts["device"])
    write_json(joinpath(output_root,"native_checks.json"),counts)
    println("NATIVE_CHECKS_PASSED")
end

if abspath(PROGRAM_FILE)==@__FILE__
    native_checks(ARGS[1],ARGS[2])
end
