using PGLib, PowerModels
using GPUArraysCore: @allowscalar
PowerModels.silence()
include(joinpath(@__DIR__, "../examples/acopf/power.jl"))

@testset "reduced AC-OPF agrees with the full branch-flow equations" begin
    case = "pglib_opf_case14_ieee.m"
    reduced, nb, ng, na, refs = create_reduced_ac_power_model(case)
    full, _, _, _ = create_parametric_ac_power_model(case)
    data = _parse_ac_data_raw(case)
    nr = length(data.branch)
    @test reduced.meta.nvar == 2nb + 2ng
    @test reduced.meta.ncon == 4nr + length(refs) + 2nb
    @test count(
        ==(1),
        ALMFormulation(BatchModel(reduced, 2)).equality[1:reduced.meta.ncon],
    ) == length(refs) + 2nb
    rng = Random.Xoshiro(90)
    X = randn(rng, reduced.meta.nvar, 2) ./ 20
    X[nb+1:2nb, :] .+= 1
    X[refs, :] .= 0
    va, vm = X[1:nb, :], X[nb+1:2nb, :]
    p, q = zeros(na, 2), zeros(na, 2)
    for b in data.branch
        f, t = b.f_bus, b.t_bus
        angle = va[f, :] .- va[t, :]
        vprod = vm[f, :] .* vm[t, :]
        p[b.f_idx, :] =
            b.c5 .* vm[f, :] .^ 2 .+ b.c3 .* vprod .* cos.(angle) .+
            b.c4 .* vprod .* sin.(angle)
        q[b.f_idx, :] =
            -b.c6 .* vm[f, :] .^ 2 .- b.c4 .* vprod .* cos.(angle) .+
            b.c3 .* vprod .* sin.(angle)
        p[b.t_idx, :] =
            b.c7 .* vm[t, :] .^ 2 .+ b.c1 .* vprod .* cos.(-angle) .+
            b.c2 .* vprod .* sin.(-angle)
        q[b.t_idx, :] =
            -b.c8 .* vm[t, :] .^ 2 .- b.c2 .* vprod .* cos.(-angle) .+
            b.c1 .* vprod .* sin.(-angle)
    end
    Xfull = vcat(X, p, q)
    P = 1 .+ randn(rng, nb, 2) ./ 10
    fr = ALMFormulation(BatchModel(reduced, 2; config = BatchModelConfig(:viol_grad)))
    ff = ALMFormulation(BatchModel(full, 2; config = BatchModelConfig(:viol_grad)))
    Cr = L2OCore.constraint_values(fr.evaluator, X, P)
    Cf = L2OCore.constraint_values(ff.evaluator, Xfull, P)
    nref = length(refs)
    @test maximum(abs, Cf[nref+1:nref+4nr, :]) < 1e-12
    @test Cr[4nr+1:4nr+nref, :] ≈ Cf[1:nref, :]
    @test Cr[4nr+nref+1:reduced.meta.ncon, :] ≈ Cf[full.meta.ncon-2nb+1:full.meta.ncon, :]
    @test Cr[2nr+1:4nr, :] ≈ Cf[nref+5nr+1:nref+7nr, :]
    angles = Cf[nref+4nr+1:nref+5nr, :]
    @test Cr[1:nr, :] ≈ angles .- data.angmax
    @test Cr[nr+1:2nr, :] ≈ data.angmin .- angles
    @test L2OCore.batch_objective(fr.evaluator, X, P) ≈
          L2OCore.batch_objective(ff.evaluator, Xfull, P)
    method = ALMMethod(;
        bounds = FixRefBus(fr, refs),
        augmentation = PHRAugmentation(),
        equality_scale = 3,
    )
    Z = randn(rng, size(X)...)
    objective =
        z -> primal_loss(
            method,
            fr,
            P,
            map_primal(method, fr, z),
            zeros(num_rows(fr), 2);
            ρ = 2.0,
        )
    @test Zygote.gradient(objective, Z)[1] ≈ fd_grad(objective, Z) rtol = 1e-5 atol = 1e-5
end

@testset "case57 dimensions and architectural reference angles" begin
    model, nb, ng, na, refs =
        create_reduced_ac_power_model("pglib_opf_case57_ieee.m"; T = Float32)
    @test (nb, ng, na, model.meta.nvar, model.meta.ncon) == (57, 7, 160, 128, 435)
    form = ALMFormulation(BatchModel(model, 2; config = BatchModelConfig(:viol_grad)))
    bounds = FixRefBus(form, refs)
    X = map_primal(bounds, form, zeros(Float32, 128, 2))
    @test all(iszero, X[refs, :])
    @test all(form.xlower .<= X .<= form.xupper)
    C = L2OCore.constraint_values(form.evaluator, X, ones(Float32, 57, 2))
    eqrows = findall(==(1), Array(form.equality[1:435]))
    @test length(eqrows) == 115
    @test all(iszero, C[eqrows[1:length(refs)], :])
end
