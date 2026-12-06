# Julia 1.11+ resolves the unregistered packages through [sources]. Julia 1.10
# needs explicit development specs. Reuse the manifest when resuming a run.
using Pkg
Pkg.activate(@__DIR__)
if parse(Bool, get(ENV, "PDL_RESUME", "false"))
    isfile(joinpath(@__DIR__, "Manifest.toml")) ||
        error("resuming requires the original Manifest.toml")
else
    if VERSION < v"1.11"
        Pkg.develop([
            PackageSpec(path = joinpath(@__DIR__, "../..")),
            PackageSpec(url = "https://github.com/LearningToOptimize/BatchNLPKernels.jl"),
        ])
    end
    if get(ENV, "L2OALM_CUDA", "0") == "1"
        Pkg.add(["CUDA", "LuxCUDA"])
    end
end
Pkg.instantiate()
