# Additional numerical stress cases, not alternative research initial conditions.
# Usage: julia --project=ENV phase_checks.jl CONFIG.json UNIQUE_OUTPUT_DIRECTORY
include("native_checks.jl")
import NCDatasets

function phase_checks(config_path, root)
    original=JSON3.read(read(config_path,String),Dict{String,Any})
    summaries=Dict{String,Any}()
    for (label,humidity,airtemp,uppertemp,surfacetemp,water) in (
        ("wet",0.005,280.0,210.0,295.0,500.0),
        ("frozen",0.002,270.0,200.0,260.0,500.0),
        ("dry",0.0,280.0,210.0,295.0,0.0),
    )
        c=deepcopy(original)
        c["planet"]["initial_specific_humidity"]=humidity
        c["planet"]["initial_air_temperature_k"]=airtemp
        c["planet"]["initial_upper_temperature_k"]=uppertemp
        c["urban"]["initial_temperature"]=surfacetemp
        c["urban"]["initial_water_kg_m2"]=water
        input=joinpath(root,label*".json")
        write_json(input,c)
        case=joinpath(root,label)
        native_checks(input,case)
        report=JSON3.read(read(joinpath(case,"native_checks.json"),String),Dict{String,Any})
        files=readdir(joinpath(case,"continuous");join=true)
        rainfile=only(filter(f->startswith(basename(f),"pr_"),files))
        cloudfile=only(filter(f->startswith(basename(f),"clt_"),files))
        maxrain=NCDatasets.NCDataset(rainfile) do ds
            maximum(-ds["pr"][:])
        end
        maxcloud=NCDatasets.NCDataset(cloudfile) do ds
            maximum(ds["clt"][:])
        end
        if label=="dry"
            Test.@test maxrain == 0
            Test.@test maxcloud == 0
            dry=report["continuous_final_inventories"]
            Test.@test abs(dry["water_kg"])/dry["area_m2"] <= c["checks"]["dry_water_absolute_tolerance_kg_m2"]
        else
            Test.@test maxrain > 1e-12
            Test.@test maxcloud > 0
        end
        if label=="frozen"
            Test.@test report["continuous_final_inventories"]["surface_ice_kg"] > 0
        end
        report["maximum_segment_mean_precipitation_kg_m2_s"]=maxrain
        report["maximum_cloud_cover_percent"]=maxcloud
        report["initial_specific_humidity"]=humidity
        report["initial_surface_temperature_k"]=surfacetemp
        report["initial_surface_water_kg_m2"]=water
        summaries[label]=report
        GC.gc()
    end
    write_json(joinpath(root,"phase_checks.json"),summaries)
    println("WET_FROZEN_AND_DRY_CHECKS_PASSED")
end

if abspath(PROGRAM_FILE)==@__FILE__
    phase_checks(ARGS[1],ARGS[2])
end
