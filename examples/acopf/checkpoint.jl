# Save optimizer and random-number states as well as weights, so a preempted
# backfill run can continue at the next outer iteration on the same versions.
function save_case57_checkpoint(path, trainer, rng, config)
    cpu = cpu_device()
    state = (
        config = config,
        primal = cpu(trainer.primal),
        dual = cpu(trainer.dual),
        ρ = trainer.ρ,
        v_prev = trainer.v_prev,
        iteration = trainer.iteration,
        history = trainer.history,
        options = trainer.options,
        rng = rng,
    )
    temporary = path * ".tmp"
    Serialization.serialize(temporary, state)
    mv(temporary, path; force = true)
    return path
end

function load_case57_checkpoint(path, config, dev)
    state = Serialization.deserialize(path)
    state.config == config ||
        throw(ArgumentError("checkpoint configuration differs from this run"))
    trainer = ALMTrainer(dev(state.primal), dev(state.dual); ρ = state.ρ)
    trainer.v_prev = state.v_prev
    trainer.iteration = state.iteration
    trainer.history = state.history
    trainer.options = state.options
    return trainer, state.rng
end
