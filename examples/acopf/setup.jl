# Resolve both unregistered packages together; this also works on Julia 1.10,
# which ignores [sources]. Reuse a resolved manifest when resuming a run.
using Pkg
Pkg.activate(@__DIR__)
if parse(Bool, get(ENV, "PDL_RESUME", "false"))
    isfile(joinpath(@__DIR__, "Manifest.toml")) ||
        error("resuming requires the original Manifest.toml")
else
    Pkg.develop([
        PackageSpec(path = joinpath(@__DIR__, "../..")),
        PackageSpec(url = "https://github.com/LearningToOptimize/BatchNLPKernels.jl"),
    ])
    if get(ENV, "L2OALM_CUDA", "0") == "1"
        Pkg.add(["CUDA", "LuxCUDA"])
    end
end
Pkg.instantiate()
