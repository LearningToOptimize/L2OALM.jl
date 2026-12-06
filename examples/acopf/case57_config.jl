# The former scripts counted gradient steps; train! counts complete epochs.
function steps_to_epochs(steps::Integer, samples::Integer, batchsize::Integer)
    steps >= 0 || throw(ArgumentError("step count must be nonnegative"))
    samples > 0 && batchsize > 0 ||
        throw(ArgumentError("sample and batch counts must be positive"))
    batches = cld(samples, batchsize)
    steps % batches == 0 || throw(
        ArgumentError("step count must be divisible by the number of batches ($batches)"),
    )
    return steps ÷ batches
end

function case57_config(; smoke::Bool = false, env = ENV)
    readopt(T, name, default) = parse(T, get(env, name, string(default)))
    samples = readopt(Int, "PDL_TRAIN_SAMPLES", smoke ? 4 : 5000)
    batchsize = readopt(Int, "PDL_BATCH_SIZE", smoke ? 2 : 200)
    primal_steps = readopt(Int, "PDL_L_PRIMAL", smoke ? 2 : 2500)
    dual_steps = readopt(Int, "PDL_L_DUAL", smoke ? 2 : 2500)
    warmup_steps = readopt(Int, "PDL_WARMUP_STEPS", smoke ? 2 : 25000)
    config = (
        train_samples = samples,
        test_samples = readopt(Int, "PDL_TEST_SAMPLES", smoke ? 4 : 5000),
        validation_samples = readopt(Int, "PDL_VALIDATION_SAMPLES", smoke ? 2 : 200),
        batchsize = batchsize,
        outer_iterations = readopt(Int, "PDL_K", smoke ? 2 : 100),
        primal_epochs = steps_to_epochs(primal_steps, samples, batchsize),
        dual_epochs = steps_to_epochs(dual_steps, samples, batchsize),
        warmup_epochs = steps_to_epochs(warmup_steps, samples, batchsize),
        width = readopt(Int, "PDL_WIDTH", smoke ? 8 : round(Int, 1.2 * 128)),
        rho_init = readopt(Float32, "PDL_RHO_INIT", 10),
        rho_max = readopt(Float32, "PDL_RHO_MAX", 1e4),
        equality_scale = readopt(Float32, "PDL_EQUALITY_SCALE", 1),
        max_dual = readopt(Float32, "PDL_MAX_DUAL", 1e6),
        alpha = readopt(Float32, "PDL_ALPHA", 2),
        tau = readopt(Float32, "PDL_TAU", 0.8),
        lr_primal = readopt(Float32, "PDL_LR_PRIMAL", 1e-4),
        lr_dual = readopt(Float32, "PDL_LR_DUAL", 1e-3),
        lr_decay = readopt(Float32, "PDL_LR_DECAY", 0.99),
        analytical = readopt(Bool, "PDL_USE_ANALYTICAL_DUAL", true),
        use_dual_learning = readopt(Bool, "PDL_USE_DUAL_LEARNING", true),
        mean_violation = readopt(Bool, "PDL_MEAN_VIOLATION", true),
    )
    config.test_samples > 0 && config.validation_samples > 0 && config.width > 0 ||
        throw(ArgumentError("test, validation and width counts must be positive"))
    if smoke
        # Environment overrides must not accidentally turn a smoke test into a full run.
        config.train_samples <= 8 &&
            config.test_samples <= 8 &&
            config.validation_samples <= 8 &&
            config.outer_iterations <= 2 &&
            max(config.primal_epochs, config.dual_epochs, config.warmup_epochs) <= 2 &&
            config.width <= 16 || throw(
            ArgumentError(
                "smoke mode permits at most 8 samples, 2 epochs/iterations, and width 16",
            ),
        )
    end
    return config
end
