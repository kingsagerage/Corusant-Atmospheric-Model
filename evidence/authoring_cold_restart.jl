# Fresh-process restart regression. Only genuine native checkpoints are inputs.
include("../outputs/Coruscant_Colab/source/model_driver.jl")
import Test
c=JSON3.read(read(ARGS[1],String),Dict{String,Any})
source=ARGS[2]
out=ARGS[3]
c["run_dir"]=out
c["run"]["segment_seconds"]=600
c["output"]["nlon"]=24; c["output"]["nlat"]=12
register_diagnostics()
model=build_model(c)
restart=joinpath(source,"first/day0.600.hdf5")
sim=simulation(model,c,1200,joinpath(out,"resumed");restart,diagnostics=false)
before=UrbanPlanet.check_state(sim.integrator.u,sim.integrator.p,sim.integrator.t)
result=CA.solve_atmos!(sim)
Test.@test result.ret_code==:success
after=UrbanPlanet.check_state(sim.integrator.u,sim.integrator.p,sim.integrator.t)
context=ClimaComms.context(sim.integrator.u.c)
reader=UrbanPlanet.InputOutput.HDF5Reader(joinpath(source,"continuous/day0.1200.hdf5"),context)
expected=UrbanPlanet.InputOutput.read_field(reader,"Y")
close(reader)
delta=maximum(abs.(parent(expected).-parent(sim.integrator.u)))
water=UrbanPlanet.water_inventory_error(after["water_kg"],before["water_kg"],after["area_m2"],
    1e-9,c["checks"]["dry_water_absolute_tolerance_kg_m2"])
energy=(after["energy_j"]-before["energy_j"]-(after["external_energy_j"]-before["external_energy_j"])) /
    after["area_m2"]/(after["time_seconds"]-before["time_seconds"])
Test.@test delta<1e-5
Test.@test water.passed
Test.@test abs(energy)<.01
write_json(joinpath(out,"cold_restart.json"),Dict("passed"=>true,
    "scope"=>"Fresh Julia process resumes 600-second native checkpoint to 1200 seconds and compares with prior process continuous state",
    "device"=>string(ClimaComms.device(model.grid)),"maximum_state_absolute_difference_mixed_units"=>delta,
    "water_relative_error"=>water.relative,"water_absolute_error_kg_m2"=>water.absolute,
    "energy_residual_w_m2"=>energy))
println("FRESH_PROCESS_RESTART_PASSED")
