# Authoring harness: execute the delivered verifier and driver in one process.
# Physics/source code is loaded unchanged. Only a known broken CPU diagnostic's
# repetitive log messages are throttled; every state/budget assertion stays on.
import JSON3
import Logging
mutable struct CountRepeatedLimiterLogs{L} <: Logging.AbstractLogger
    delegate::L
    repeats::Int
end
Logging.min_enabled_level(l::CountRepeatedLimiterLogs)=Logging.min_enabled_level(l.delegate)
Logging.shouldlog(l::CountRepeatedLimiterLogs,a...)=Logging.shouldlog(l.delegate,a...)
Logging.catch_exceptions(l::CountRepeatedLimiterLogs)=Logging.catch_exceptions(l.delegate)
function Logging.handle_message(l::CountRepeatedLimiterLogs,level,message,mod,group,id,file,line;kwargs...)
    msg=string(message)
    if level==Logging.Warn && endswith(string(mod),"Limiters") &&
       occursin("Limiter convergence stats:",msg) && occursin("max_rel_err = NaN",msg) && occursin("min_tracer_mass = Inf",msg)
        l.repeats+=1
        l.repeats>1 && return
    end
    Logging.handle_message(l.delegate,level,message,mod,group,id,file,line;kwargs...)
end
config_path=ARGS[1]
cfg=JSON3.read(read(config_path,String),Dict{String,Any})
push!(ARGS,joinpath(cfg["run_dir"],"authoring_verification"))
logger=CountRepeatedLimiterLogs(Logging.current_logger(),0)
try
    Logging.with_logger(logger) do
        println("AUTHORING: executing delivered verify_all.jl, then delivered main; repeated known CPU zero-mass limiter diagnostics counted")
        flush(stdout)
        include(joinpath(@__DIR__,"../outputs/Coruscant_Colab/source/verify_all.jl"))
        Base.invokelatest(main,config_path)
    end
finally
    println("AUTHORING_REPEATED_ZERO_MASS_LIMITER_LOG_COUNT ",logger.repeats)
end
