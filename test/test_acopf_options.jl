@testset "warm-up is penalty-only at ρmax and preserves outer state" begin
    rng = Random.Xoshiro(81)
    method = ALMMethod(;
        ρ_init = 2.0,
        ρmax = 17.0,
        equality_scale = 3.0,
        augmentation = PHRAugmentation(),
    )
    pipe = L2OPipeline(ParametricProblem(qp_model()), method)
    form = ALMFormulation(pipe)
    P = randn(rng, 2, 4)
    tr = lux_trainer(rng, 2, 3, 9, 2.0; width = 4)
    # A nonzero dual prediction must still be ignored during warm-up.
    tr.dual.parameters.layer_2.bias .= 7.0
    dual_before = deepcopy(tr.dual)
    expected = deepcopy(tr.primal)
    obj = function (model, ps, st, inputs)
        Z, newstate = model(inputs, ps, st)
        loss = primal_loss(method, form, inputs, Z, zeros(9, size(inputs, 2)); ρ = 17.0)
        return loss, newstate, (;)
    end
    # Exactly two full epochs, including shuffled sample order.
    manual_rng = Random.Xoshiro(82)
    for _ = 1:2
        idx = Random.randperm(manual_rng, 4)
        _, _, _, expected =
            Lux.Training.single_train_step!(AutoZygote(), obj, P[:, idx], expected)
    end
    L2OCore.train_proxy!(
        method,
        pipe,
        tr,
        L2ODataset(P);
        warmup_epochs = 2,
        outer_iterations = 0,
        batchsize = 4,
        rng = Random.Xoshiro(82),
    )
    @test tr.primal.parameters == expected.parameters
    @test tr.primal.step == expected.step
    @test tr.dual.parameters == dual_before.parameters
    @test tr.dual.step == dual_before.step
    @test tr.dual.states == dual_before.states
    @test tr.ρ == 2.0 && tr.v_prev == Inf && tr.iteration == 0 && isempty(tr.history)
    @test isempty(tr.options)
end

@testset "dual-learning ablation freezes state, optimizer and predictions" begin
    rng = Random.Xoshiro(83)
    method = ALMMethod(; augmentation = PHRAugmentation())
    pipe = L2OPipeline(ParametricProblem(qp_model()), method)
    P = randn(rng, 2, 5) # include a short last minibatch
    tr = lux_trainer(rng, 2, 3, 9, 1.0; width = 4)
    primal_before, dual_before = deepcopy(tr.primal), tr.dual
    dual_parameters = deepcopy(tr.dual.parameters)
    prediction = copy(L2OCore.predict_batch(tr, P)[4:end, :])
    L2OALM.train!(
        tr,
        pipe,
        P;
        outer_iterations = 2,
        warmup_epochs = 1,
        primal_epochs = 1,
        dual_epochs = 3,
        batchsize = 2,
        use_dual_learning = false,
        validation = P,
        lr_decay = 0.5,
        rng = Random.Xoshiro(84),
    )
    @test tr.dual === dual_before
    @test tr.dual.parameters == dual_parameters
    @test L2OCore.predict_batch(tr, P)[4:end, :] == prediction
    @test tr.primal.parameters != primal_before.parameters
    @test all(h.dual_loss == 0 for h in tr.history)
    @test !haskey(tr.options, :dual_eta) && !haskey(tr.options, :dual_decays)
    # Re-enabling learning on the same trainer resumes the dual optimizer.
    L2OALM.train!(tr, pipe, P; batchsize = 2, rng = Random.Xoshiro(85))
    @test tr.dual.step > dual_before.step
    @test tr.dual.parameters != dual_parameters
end

@testset "new training defaults preserve Algorithm 1 exactly" begin
    rng = Random.Xoshiro(86)
    pipe = qp_pipe()
    P = randn(rng, 2, 5)
    a = lux_trainer(rng, 2, 3, 9, 1.0; width = 4)
    b = deepcopy(a)
    L2OALM.train!(a, pipe, P; batchsize = 2, rng = Random.Xoshiro(87))
    L2OALM.train!(
        b,
        pipe,
        P;
        batchsize = 2,
        rng = Random.Xoshiro(87),
        warmup_epochs = 0,
        use_dual_learning = true,
        violation_reduction = maximum,
    )
    @test a.primal.parameters == b.primal.parameters
    @test a.dual.parameters == b.dual.parameters
    @test a.history == b.history && a.ρ == b.ρ && a.v_prev == b.v_prev
    for kw in (
        (; warmup_epochs = -1),
        (; outer_iterations = -1),
        (; primal_epochs = -1),
        (; dual_epochs = -1),
        (; batchsize = 0),
    )
        @test_throws ArgumentError L2OALM.train!(a, pipe, P; kw...)
    end
    @test_throws ArgumentError L2OALM.train!(a, pipe, P[:, 1:0])
end

include(joinpath(@__DIR__, "../examples/acopf/refbus.jl"))
include(joinpath(@__DIR__, "../examples/acopf/case57_config.jl"))

@testset "FixRefBus composes with SigmoidBoundMap and differentiates" begin
    pipe = qp_pipe()
    form = ALMFormulation(pipe)
    boundmap = FixRefBus(form, [1, 3])
    Z = [0.1 -0.2; 0.3 0.7; -0.5 0.9]
    X = map_primal(boundmap, form, Z)
    @test X[[1, 3], :] == zeros(2, 2)
    @test X[2, :] == map_primal(SigmoidBoundMap(), form, Z)[2, :]
    @test enforces_bounds(boundmap) && all(-2 .<= X .<= 2)
    gradient = Zygote.gradient(z -> sum(map_primal(boundmap, form, z)), Z)[1]
    @test gradient[[1, 3], :] == zeros(2, 2)
    @test all(gradient[2, :] .> 0)
    @test gradient ≈ fd_grad(z -> sum(map_primal(boundmap, form, z)), Z)
    @test map_primal(FixRefBus(form, Int[]), form, Z) ==
          map_primal(SigmoidBoundMap(), form, Z)
    invalid = ALMFormulation(
        form.evaluator,
        form.lower,
        form.upper,
        ones(3),
        fill(2.0, 3),
        form.equality;
        bound = form.bound,
    )
    @test_throws ArgumentError FixRefBus(invalid, [1])
    @test_throws BoundsError FixRefBus(form, [4])
    method = ALMMethod(; bounds = boundmap)
    @test all(iszero, project_multipliers(method, form, ones(9, 2))[4:9, :])
end

@testset "case57 profiles: step conversion and bounded smoke work" begin
    config = case57_config(; env = Dict{String,String}())
    @test config.train_samples == config.test_samples == 5000
    @test config.batchsize == 200 && config.outer_iterations == 100
    @test config.primal_epochs == config.dual_epochs == 100
    @test config.warmup_epochs == 1000
    @test config.analytical && config.use_dual_learning && config.mean_violation
    @test config.rho_max == 1.0f4 && config.max_dual == 1.0f6
    smoke = case57_config(; smoke = true, env = Dict{String,String}())
    @test smoke.train_samples == smoke.test_samples == 4
    @test smoke.primal_epochs == smoke.dual_epochs == smoke.warmup_epochs == 1
    @test steps_to_epochs(0, 5, 2) == 0
    @test steps_to_epochs(6, 5, 2) == 2
    @test_throws ArgumentError steps_to_epochs(5, 5, 2)
    @test_throws ArgumentError steps_to_epochs(-1, 5, 2)
    @test_throws ArgumentError steps_to_epochs(0, 0, 2)
    @test_throws ArgumentError case57_config(;
        smoke = true,
        env = Dict("PDL_TEST_SAMPLES" => "5000"),
    )
    @test_throws ArgumentError case57_config(; env = Dict("PDL_WIDTH" => "0"))
    ablation = case57_config(;
        env = Dict(
            "PDL_USE_ANALYTICAL_DUAL" => "false",
            "PDL_USE_DUAL_LEARNING" => "false",
            "PDL_MEAN_VIOLATION" => "false",
            "PDL_EQUALITY_SCALE" => "3",
        ),
    )
    @test !ablation.analytical && !ablation.use_dual_learning && !ablation.mean_violation
    @test ablation.equality_scale == 3
end

using Serialization
include(joinpath(@__DIR__, "../examples/acopf/checkpoint.jl"))

@testset "case57 checkpoint resumes optimizer, schedule and random state" begin
    rng = Random.Xoshiro(92)
    pipe = qp_pipe()
    P = randn(rng, 2, 5)
    trainer = lux_trainer(rng, 2, 3, 9, 1.0; width = 4)
    config = (; problem = "qp", iterations = 2)
    L2OALM.train!(trainer, pipe, P; batchsize = 2, rng)
    mktempdir() do dir
        path = joinpath(dir, "checkpoint.bin")
        save_case57_checkpoint(path, trainer, rng, config)
        restored, restored_rng = load_case57_checkpoint(path, config, cpu_device())
        @test restored.primal.parameters == trainer.primal.parameters
        @test restored.dual.parameters == trainer.dual.parameters
        @test restored.primal.step == trainer.primal.step
        @test restored.history == trainer.history
        @test restored.options == trainer.options
        @test restored.ρ == trainer.ρ && restored.v_prev == trainer.v_prev
        L2OALM.train!(trainer, pipe, P; batchsize = 2, rng)
        L2OALM.train!(restored, pipe, P; batchsize = 2, rng = restored_rng)
        @test restored.primal.parameters == trainer.primal.parameters
        @test restored.dual.parameters == trainer.dual.parameters
        @test restored.history == trainer.history
        @test_throws ArgumentError load_case57_checkpoint(
            path,
            (; problem = "other"),
            cpu_device(),
        )
    end
end

@testset "Slurm job syntax and free-QOS guard" begin
    job = joinpath(@__DIR__, "../examples/acopf/case57.sbatch")
    @test success(`bash -n $job`)
    command = setenv(`bash $job`, ["PACE_ACCOUNT" => "unused", "SLURM_JOB_QOS" => "other"])
    process = run(pipeline(ignorestatus(command); stdout = devnull, stderr = devnull))
    @test process.exitcode != 0 # rejected before any setup, compute or scheduler command
end
