# Small local check: julia --project=examples/acopf examples/acopf/case57.jl --smoke
# Full held-out evaluation: use case57.sbatch on a compute node.
using L2OALM, L2OCore
using BatchNLPKernels, ExaModels, KernelAbstractions
using GPUArraysCore: @allowscalar
using Lux, Optimisers, Zygote, Random, Statistics, TOML, Serialization
using PowerModels, PGLib
PowerModels.silence()

if get(ENV, "L2OALM_CUDA", "0") == "1"
    using CUDA, LuxCUDA
end

include("power.jl")
include("refbus.jl")
include("case57_config.jl")
include("checkpoint.jl")

function run_case57(config, backend, dev; output_dir, resume::Bool = false)
    T = Float32
    model, nbus, ngen, narc, refs =
        create_reduced_ac_power_model("pglib_opf_case57_ieee.m"; backend, T)
    bm = BatchModel(model, config.batchsize; config = BatchModelConfig(:viol_grad))
    form = ALMFormulation(bm)
    nin, nx, nlambda = length(model.θ), model.meta.nvar, num_rows(form)
    @assert nx == 128 && model.meta.ncon == 435
    @info "case57 dimensions" nbus ngen narc nx constraints = model.meta.ncon

    # Independent fixed seeds reproduce the load law of the earlier case57 scripts.
    loads(seed, n) = dev(T(1) .+ T(0.1) .* randn(Random.Xoshiro(seed), T, nin, n))
    Ptrain = loads(0xCA5E5701, config.train_samples)
    Ptest = loads(0xCA5E5702, config.test_samples)
    Pval = loads(0xCA5E5703, config.validation_samples)
    method = ALMMethod(;
        ρ_init = config.rho_init,
        ρmax = config.rho_max,
        α = config.alpha,
        τ = config.tau,
        max_dual = config.max_dual,
        equality_scale = config.equality_scale,
        dual_norm_eps = 1.0f-8,
        bounds = FixRefBus(form, refs),
        augmentation = config.analytical ? PHRAugmentation() : PDLAugmentation(),
    )
    rng = Random.Xoshiro(2026_05_22)
    width = config.width
    primal = Chain(Dense(nin, width, relu), Dense(width, width, relu), Dense(width, nx))
    dual = Chain(
        Dense(nin, width, relu),
        Dense(width, width, relu),
        Dense(width, nlambda; init_weight = zeros32, init_bias = zeros32),
    )
    ps, st = Lux.setup(rng, primal)
    pd, sd = Lux.setup(rng, dual)
    trainer = ALMTrainer(
        Training.TrainState(primal, dev(ps), dev(st), Optimisers.Adam(config.lr_primal)),
        Training.TrainState(dual, dev(pd), dev(sd), Optimisers.Adam(config.lr_dual));
        ρ = method.ρ_init,
    )
    mkpath(output_dir)
    project = Base.active_project()
    if project !== nothing
        cp(project, joinpath(output_dir, "Project.toml"); force = true)
        manifest = joinpath(dirname(project), "Manifest.toml")
        isfile(manifest) &&
            cp(manifest, joinpath(output_dir, "Manifest.toml"); force = true)
    end
    checkpoint = joinpath(output_dir, "checkpoint.bin")
    if resume
        trainer, rng = load_case57_checkpoint(checkpoint, config, dev)
    end
    open(joinpath(output_dir, "config.toml"), "w") do io
        TOML.print(io, Dict(string(k) => v for (k, v) in pairs(config)))
    end
    if !resume
        open(joinpath(output_dir, "training.csv"), "w") do io
            println(io, "iteration,rho,violation,primal_loss,dual_loss")
        end
    end
    function record_iteration(trainer, entry)
        open(joinpath(output_dir, "training.csv"), "a") do io
            println(io, join(values(entry), ','))
        end
        save_case57_checkpoint(checkpoint, trainer, rng, config)
        @info "outer iteration" entry
    end
    start = time()
    if !resume
        L2OALM.train!(
            trainer,
            method,
            form,
            Ptrain;
            outer_iterations = 0,
            warmup_epochs = config.warmup_epochs,
            batchsize = config.batchsize,
            rng,
        )
        save_case57_checkpoint(checkpoint, trainer, rng, config)
    end
    L2OALM.train!(
        trainer,
        method,
        form,
        Ptrain;
        outer_iterations = max(0, config.outer_iterations - trainer.iteration),
        primal_epochs = config.primal_epochs,
        dual_epochs = config.dual_epochs,
        warmup_epochs = 0,
        use_dual_learning = config.use_dual_learning,
        violation_reduction = config.mean_violation ? mean : maximum,
        validation = Pval,
        lr_decay = config.lr_decay,
        batchsize = config.batchsize,
        rng,
        callback = record_iteration,
    )

    # Evaluate every held-out sample in bounded-size chunks, including the tail.
    # Test loads are never used for training, penalty updates or rate selection.
    max_eq = max_ineq = max_bound = objective_sum = 0.0
    for first = 1:config.batchsize:config.test_samples
        last = min(first + config.batchsize - 1, config.test_samples)
        P = Ptest[:, first:last]
        raw = L2OCore.predict_batch(trainer, P)
        X = map_primal(method, form, raw[1:nx, :])
        report = violation_report(form, P, X)
        max_eq = max(max_eq, Float64(maximum(report.max_equality_violation)))
        max_ineq = max(max_ineq, Float64(maximum(report.max_inequality_violation)))
        bounds = max.(form.xlower .- X, 0) .+ max.(X .- form.xupper, 0)
        max_bound = max(max_bound, Float64(maximum(bounds)))
        objective_sum += Float64(sum(report.objective))
    end
    all(isfinite, (max_eq, max_ineq, max_bound, objective_sum)) ||
        error("case57 evaluation produced a nonfinite metric")
    max_bound == 0 || error("the bound map produced a variable-bound violation")
    metrics = (
        samples = config.test_samples,
        max_eq = max_eq,
        max_ineq = max_ineq,
        max_bound = max_bound,
        mean_objective = objective_sum / config.test_samples,
        seconds = time() - start,
    )
    open(joinpath(output_dir, "metrics.toml"), "w") do io
        TOML.print(io, Dict(string(k) => v for (k, v) in pairs(metrics)))
    end
    @info "held-out case57 metrics" metrics
    return (; metrics, trainer, method, form)
end

function case57_main(args = ARGS)
    all(arg -> arg in ("--smoke", "--reproduce"), args) ||
        error("use --smoke or --reproduce")
    length(args) == 1 || error("choose exactly one of --smoke or --reproduce")
    smoke = only(args) == "--smoke"
    config = case57_config(; smoke)
    output_dir = get(
        ENV,
        "PDL_OUTPUT_DIR",
        joinpath(@__DIR__, "outputs", smoke ? "smoke" : "case57"),
    )
    resume = parse(Bool, get(ENV, "PDL_RESUME", "false"))
    if get(ENV, "L2OALM_CUDA", "0") == "1"
        CUDA.functional() || error("a functional CUDA device is required for this run")
        CUDA.allowscalar(false)
        return run_case57(config, CUDA.CUDABackend(), gpu_device(); output_dir, resume)
    end
    return run_case57(config, KernelAbstractions.CPU(), cpu_device(); output_dir, resume)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    case57_main()
end
