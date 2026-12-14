using Test, SMC, ModelConstructors, Distributions, JLD2, Random, LinearAlgebra, Statistics

# frozen_params: free parameters that no MH block proposes (each particle keeps its value), left
# out of the drift diagnostic, and resuming a checkpoint written before they were frozen.
#   1. without frozen_params (or with an empty list) a run is bitwise unchanged
#   2. frozen parameters never change, for every particle, at every stage and in every MH
#      proposal, with and without param_blocks; the others move
#   3. frozen parameters are left out of the drift diagnostic and the health flags
#   4. a checkpoint written before the freeze resumes, its frozen values kept; a frozen run's
#      own checkpoint resumes bitwise, and a frozen checkpoint does not resume unfrozen
#   5. argument checks

# Toy posterior: x1..x6 ~ N(0.1k, 1), r ∈ (0, 1) near 1, a free dummy d that the likelihood
# ignores (the parameter to freeze) and a fixed parameter f
function frozen_test_parameters()
    m = GenericModel()
    for k in 1:6
        m <= parameter(Symbol("x$k"), 0., (-20., 20.), (-20., 20.), Untransformed(), Normal(0, 3), fixed = false)
    end
    m <= parameter(:r, 0.5, (0., 1.), (0., 1.), Untransformed(), Uniform(0, 1), fixed = false)
    m <= parameter(:d, 0., (-20., 20.), (-20., 20.), Untransformed(), Normal(0, 1), fixed = false)
    m <= parameter(:f, 0.3, fixed = true)
    return m.parameters
end
function frozen_test_likelihood(p, data)
    r = p[7].value
    0 < r < 1 || return -Inf
    return -0.5 * sum(abs2, [p[k].value - 0.1 * k for k in 1:6]) + 60 * log(r) + log(1 - r)
end
const FZ_D    = 8          # index of d (full vector and free parameters: f is last)
const FZ_GATE = 1:7        # the free parameters other than d

mktempdir() do dir
    # One run (serial). `rec` collects d at every likelihood evaluation: the n_parts initial
    # draws first (one per particle, in order), then every MH proposal.
    function run(name; resume = false, loadpath = "", rec = Float64[], increment = 5, kwargs...)
        path = joinpath(dir, name * ".jld2")
        lik(p, data) = (push!(rec, p[FZ_D].value); frozen_test_likelihood(p, data))
        SMC.smc(lik, frozen_test_parameters(), zeros(1, 1);
                n_parts = 200, n_Φ = 12, n_mh_steps = 2, verbose = :none, smc_seed = 7,
                α = 0.9, savepath = path, particle_store_path = replace(path, ".jld2" => ".h5"),
                continue_intermediate = resume, loadpath = loadpath,
                intermediate_stage_increment = increment, kwargs...)
        return load(path)
    end
    ckpt(name, s) = joinpath(dir, "$(name)_stage=$s.jld2")
    same_run(a, b) = a["cloud"].particles == b["cloud"].particles && a["w"] == b["w"] &&
                     a["W"] == b["W"] && a["cloud"].c == b["cloud"].c &&
                     a["log_mdd_estimates"]["smc"] == b["log_mdd_estimates"]["smc"] &&
                     all(isequal(a["stage_health"][k], b["stage_health"][k])
                         for k in keys(a["stage_health"]) if !occursin("time", k))
    blk = (param_blocks = [[:r]], blockwise_c = true)

    @testset "Without frozen_params nothing changes" begin
        base   = run("base"; save_intermediate = true)
        empty1 = run("empty1"; frozen_params = [])
        empty2 = run("empty2"; frozen_params = Symbol[])
        @test same_run(base, empty1) && same_run(base, empty2)
        @test !haskey(base, "frozen_params") && !haskey(empty1, "frozen_params")
        @test !("frozen_params" in keys(load(ckpt("base", 5))))
        bb  = run("bb"; blk...)
        bbe = run("bbe"; blk..., frozen_params = Int[])
        @test same_run(bb, bbe) && bb["c_blocks"] == bbe["c_blocks"]
        # d moves in a run without frozen_params
        @test length(unique(base["cloud"].particles[:, FZ_D])) > 100
        # generate_stage_blocks: rest = all free parameters draws exactly as before; a shorter
        # rest without fixed blocks is split alone, in one group
        for nb in (1, 2, 3)
            b, g = SMC.generate_stage_blocks(Vector{Vector{Int}}(), collect(1:8), 8, nb; rng = Xoshiro(5))
            @test b == SMC.generate_free_blocks(8, nb; rng = Xoshiro(5)) && g == ones(Int, length(b))
            b, g = SMC.generate_stage_blocks(Vector{Vector{Int}}(), collect(1:7), 8, nb; rng = Xoshiro(5))
            @test sort(vcat(b...)) == collect(1:7) && g == ones(Int, length(b))
            @test b == [sort(collect(1:7)[x]) for x in SMC.generate_free_blocks(7, nb; rng = Xoshiro(5))]
        end
    end

    @testset "Frozen parameters never move; the others do" begin
        for (name, kw) in (("fz", (blk..., frozen_params = [:d])),          # with param_blocks
                           ("fzplain", (frozen_params = [FZ_D], n_blocks = 2)),   # without, by index
                           ("fzshared", (param_blocks = [[:r]], frozen_params = ["d"])))  # shared c
            rec = Float64[]
            out = run(name; rec = rec, save_intermediate = true, increment = 1, kw...)
            d0  = rec[1:200]                       # particle k's initial draw of d
            @test out["frozen_params"] == [:d]
            # Every MH proposal kept d at the particle's current value (one of the initial draws)
            @test length(rec) > 200 * 12 * 2
            @test Set(rec) == Set(d0)
            # At every stage each particle's d is its initial ancestor's (eve), bitwise
            stages = [s for s in 1:20 if isfile(ckpt(name, s))]
            @test length(stages) >= 10
            for s in stages
                f = load(ckpt(name, s))
                @test f["frozen_params"] == [:d]
                @test f["cloud"].particles[:, FZ_D] == d0[f["eve"]]
            end
            @test out["cloud"].particles == load(ckpt(name, stages[end]), "cloud").particles
            # The other free parameters move: between the last two stages, most particles get
            # new values (not any of the previous stage's)
            pa, pb = load(ckpt(name, stages[end-1]), "cloud").particles, out["cloud"].particles
            @test count(k -> !(pb[k, 1] in pa[:, 1]), 1:200) > 50
            @test length(unique(pb[:, 1])) > 50 && length(unique(pb[:, 7])) > 50
            # The fixed parameter stays at its value
            @test all(==(0.3), pb[:, 9])
            # The acceptance rate divides by the 7 free parameters that move
            h = out["stage_health"]
            @test all(0 .<= h["accept"] .<= 1)
            if haskey(h, "accept_blocks")
                @test h["block_labels"] == ["r", "rest"]
                @test out["param_blocks"] == [[:r], [:x1, :x2, :x3, :x4, :x5, :x6]]
                @test h["accept"][2:end] ≈ vec((1 * h["accept_blocks"][1, 2:end] + 6 * h["accept_blocks"][2, 2:end]) / 7)
            end
        end
        # The mutation step alone: blocks without d never change it
        params = frozen_test_parameters()
        θ0 = vcat(0.1 .* (1:6), 0.95, 0.42, 0.3)
        ModelConstructors.update!(params, θ0)
        p0 = vcat(θ0, frozen_test_likelihood(params, zeros(1, 1)), ModelConstructors.prior(params), 0.0, 0.0, 1.0)
        blocks, _ = SMC.generate_stage_blocks([[7]], collect(1:6), 8, 2; rng = Xoshiro(3))
        Random.seed!(2)
        p = SMC.mutation(frozen_test_likelihood, params, zeros(1, 1), copy(p0), θ0[1:8],
                         Matrix(Diagonal(fill(0.5, 8))), 7, blocks, blocks, 1.0; c = 0.5, n_mh_steps = 20)
        @test p[FZ_D] === 0.42 && p[1:7] != p0[1:7]
    end

    @testset "Frozen parameters are left out of the drift diagnostic and the health flags" begin
        out = load(joinpath(dir, "fz.jld2"))
        h   = out["stage_health"]
        @test all(iszero, h["drift_dir"][FZ_D, :])            # the direction u
        @test all(iszero, h["drift_delta"][FZ_D, :])          # d's shift (it never moves)
        @test any(!iszero, h["drift_dir"][FZ_GATE, :])
        @test out["drift_state"]["g"][FZ_D] == 0
        # drift_rms is the RMS over the other free parameters only
        for s in 1:length(h["stage"])
            @test h["drift_rms"][s] ≈ sqrt(mean(abs2, h["drift_delta"][FZ_GATE, s]))
        end
        # The health flags and the stage health CSV leave d out of the "not moving" check:
        # without the exclusion, d (correlation 1) would be flagged on every frozen run
        for name in ("fz", "fzplain", "fzshared")
            r = load(joinpath(dir, name * ".jld2"))
            hh = r["stage_health"]
            @test all(x -> isnan(x) || x > 0.999, hh["corr"][FZ_D, :])
            names = [:x1, :x2, :x3, :x4, :x5, :x6, :r, :d]
            @test any(f -> occursin("(e.g. d)", f), SMC.stage_health_flags(hh; para_names = names))
            @test !any(f -> occursin("(e.g. d)", f), SMC.stage_health_flags(hh; para_names = names, exclude = [FZ_D]))
            @test !any(f -> occursin("(e.g. d)", f), r["health_flags"])
            csv = split.(readlines(joinpath(dir, name * "_stage_health.csv")), ",")
            jc, je = findfirst(==("max_corr_para"), csv[1]), findfirst(==("min_esjd_para"), csv[1])
            @test all(row -> row[jc] != "d" && row[je] != "d", csv[2:end])
        end
        # An explicit drift_params that lists d leaves it out too
        dp = run("fzdp"; blk..., frozen_params = [:d], drift_params = [:x1, :x2, :d])
        @test all(iszero, dp["stage_health"]["drift_dir"][[3, 4, 5, 6, 7, FZ_D], :])
        @test dp["stage_health"]["drift_rms"] ≈
              vec(sqrt.(mean(abs2, dp["stage_health"]["drift_delta"][1:2, :], dims = 1)))
    end

    @testset "Resuming a checkpoint written before the freeze" begin
        for (name, kw) in (("pre", blk), ("preplain", NamedTuple()))
            # drift_direction_lag = 0: the alarm history fills from stage 3 on, so it is not
            # empty at the stage-5 checkpoint
            pre = run(name; save_intermediate = true, increment = 1, drift_direction_lag = 0, kw...)
            c5  = load(ckpt(name, 5))
            @test !("frozen_params" in keys(c5))
            @test c5["drift_state"]["g"][FZ_D] != 0          # d had drift weight before the freeze
            @test length(c5["drift_state"]["recent_z"]) >= 2
            rec = Float64[]
            res = run(name * "_res"; rec = rec, resume = true, loadpath = ckpt(name, 5),
                      save_intermediate = true, increment = 1, drift_direction_lag = 0,
                      frozen_params = [:d], kw...)
            # Every particle's d stays one of the checkpoint's values, at every proposal
            @test !isempty(rec)
            @test issubset(Set(rec), Set(c5["cloud"].particles[:, FZ_D]))
            @test issubset(Set(res["cloud"].particles[:, FZ_D]), Set(c5["cloud"].particles[:, FZ_D]))
            # Each particle keeps its own value: same eve (initial ancestor) → same d, at every stage
            for s in 6:20
                isfile(ckpt(name * "_res", s)) || continue
                f = load(ckpt(name * "_res", s))
                for (e, dv) in zip(f["eve"], f["cloud"].particles[:, FZ_D])
                    @test dv in c5["cloud"].particles[c5["eve"] .== e, FZ_D]
                end
            end
            # The others move on from the checkpoint
            @test count(k -> !(res["cloud"].particles[k, 1] in c5["cloud"].particles[:, 1]), 1:200) > 50
            @test res["frozen_params"] == [:d]
            # The drift direction drops d at the first resumed stage; the alarm history restarts
            h  = res["stage_health"]
            j6 = findfirst(==(6), h["stage"])
            @test all(iszero, h["drift_dir"][FZ_D, j6:end])
            @test length(load(ckpt(name * "_res", 6), "drift_state")["recent_z"]) <= 1
            @test length(load(ckpt(name, 6), "drift_state")["recent_z"]) >= 2   # without the restart
            if !isempty(kw)
                # Block scales continue from the checkpoint's; the rest group lost d
                @test h["c_blocks"][:, j6] == [SMC.update_c(c5["c_blocks"][g], c5["accept_blocks"][g], 0.25) for g in 1:2]
                @test res["param_blocks"] == [[:r], [:x1, :x2, :x3, :x4, :x5, :x6]]
                @test c5["param_blocks"][2] == [:x1, :x2, :x3, :x4, :x5, :x6, :d]
            end
        end
        # A frozen run's own checkpoint resumes bitwise; without frozen_params it is refused
        fz  = load(joinpath(dir, "fz.jld2"))
        fzr = run("fz_res"; resume = true, loadpath = ckpt("fz", 5), blk..., frozen_params = [:d])
        @test same_run(fz, fzr)
        err = try run("fz_unfreeze"; resume = true, loadpath = ckpt("fz", 5), blk...); nothing catch e; e end
        @test err isa ArgumentError && occursin("param_blocks differ", err.msg)
        # Another blocks layout than "checkpoint's last group = this run's + frozen" is refused
        @test_throws ArgumentError run("pre_bad"; resume = true, loadpath = ckpt("pre", 5),
                                       param_blocks = [[:r], [:x1]], blockwise_c = true, frozen_params = [:d])
        # Without param_blocks too: a frozen checkpoint resumed without frozen_params (or with
        # fewer) is refused rather than unfrozen silently; with the same list it resumes bitwise
        for kw in ((n_blocks = 2,), (n_blocks = 2, frozen_params = Symbol[]))
            err = try run("fzplain_unfreeze"; resume = true, loadpath = ckpt("fzplain", 5), kw...); nothing catch e; e end
            @test err isa ArgumentError && occursin("written with frozen_params", err.msg)
        end
        @test !isfile(joinpath(dir, "fzplain_unfreeze.jld2"))
        @test same_run(load(joinpath(dir, "fzplain.jld2")),
                       run("fzplain_res"; resume = true, loadpath = ckpt("fzplain", 5), n_blocks = 2,
                           frozen_params = [FZ_D]))
    end

    @testset "Argument checks" begin
        msg(kw) = try run("bad"; kw...); "" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError: $e" end
        @test occursin("frozen_params: unknown parameter", msg((frozen_params = [:nope],)))
        @test occursin("frozen_params: index 10 is outside", msg((frozen_params = [10],)))
        @test occursin("frozen_params: parameter f is fixed", msg((frozen_params = [:f],)))
        @test occursin("frozen_params: parameter d is listed more than once", msg((frozen_params = [:d, 8],)))
        @test occursin("must be parameter names or indices", msg((frozen_params = [1.5],)))
        @test occursin("must not be listed in param_blocks", msg((param_blocks = [[:d]], frozen_params = [:d])))
        @test occursin("ridge_mode = :off", msg((frozen_params = [:d], ridge_mode = :always)))
        @test occursin("every free parameter", msg((frozen_params = collect(1:8),)))
        @test occursin("every drift_params entry", msg((frozen_params = [:d], drift_params = [:d])))
        # Freezing everything outside the fixed blocks is allowed (the blocks still move)
        @test run("onlyr"; param_blocks = [[:r], [:x1, :x2, :x3, :x4, :x5, :x6]],
                  frozen_params = [:d])["frozen_params"] == [:d]
    end
end
