# One process amortizes compilation across default, wet, frozen and dry cases.
include("phase_checks.jl")
native_checks(ARGS[1],joinpath(ARGS[2],"default"))
phase_checks(ARGS[1],joinpath(ARGS[2],"phases"))
default=JSON3.read(read(joinpath(ARGS[2],"default/native_checks.json"),String),Dict{String,Any})
phases=JSON3.read(read(joinpath(ARGS[2],"phases/phase_checks.json"),String),Dict{String,Any})
report=Dict("passed"=>true,"gpu_verified"=>default["gpu_verified"] && all(x["gpu_verified"] for x in values(phases)),
    "device"=>default["device"],"default"=>default,"stress_cases"=>phases,
    "scope"=>"Short numerical verification only; no century or climate validation")
write_json(joinpath(ARGS[2],"verification.json"),report)
println("ALL_NATIVE_CHECKS_PASSED")
