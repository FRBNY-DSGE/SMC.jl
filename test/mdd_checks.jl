using ModelConstructors, HDF5, Random, JLD2, FileIO, SMC, Test, Distributions, LinearAlgebra
include("modelsetup.jl")

# Checks on the SMC log MDD bookkeeping: smc_mdd_diagnostics and smc_check_resume
# (src/mdd_checks.jl), on hand-made weights, on the linear test model (stand-alone, from a
# checkpoint and resumed, and a μ = 0 bridge) and on deliberately broken weights.

@testset "smc_mdd_diagnostics on hand-made weights" begin
    # Three stages, two particles; stage 3 resampled (W[:, 3] = 1)
    φ = [0.0, 0.25, 1.0]
    w = [0.0 2.0 1.0; 0.0 4.0 3.0]
    W = [1.0 2/3 1.0; 1.0 4/3 1.0]
    d = smc_mdd_diagnostics(w, W, φ; resamples = 1)
    @test d.ok && all(values(d.checks))
    @test d.increments ≈ [log(3.0), log((1.0 * 2/3 + 3.0 * 4/3) / 2)]
    @test d.log_mdd == SMC.smc_log_mdd(w, W)
    @test d.n_resampled == 1 && d.resampled_stages == [3]
    @test d.dphi == [0.25, 0.75]
    @test d.mean_loglh[1] ≈ (log(2.0) + log(4.0)) / 2 / 0.25
    @test d.ti ≈ sum(d.dphi .* d.mean_loglh)
    @test d.ti_gap ≈ d.log_mdd - d.ti && d.ti_gap >= 0
    # ESS / N of the corrected weights, and the conditional ESS
    @test d.ess[1] ≈ 36 / (2 * 20)
    @test d.cess[1] ≈ SMC.conditional_ess([2.0, 4.0], [1.0, 1.0])
    s = smc_mdd_diagnostics(w, W, φ; phi_breaks = [0.5])
    @test [r.n_stages for r in s.by_phi] == [1, 1]
    @test [r.log_mdd for r in s.by_phi] == d.increments
    @test !haskey(d.checks, :logged_matches)
    @test smc_mdd_diagnostics(w, W, φ; logged = d.log_mdd).checks.logged_matches
    @test smc_mdd_diagnostics(w, W, φ; logged = d.log_mdd + 2.0, log_mdd_offset = 2.0).checks.logged_matches
end

# The linear test model (modelsetup.jl), adaptive schedule, with checkpoints every 10 stages
mc_data = h5read("reference/test_data.h5", "data")
mc_dir  = mktempdir()
function mc_smc(name, data = mc_data; kwargs...)
    path = joinpath(mc_dir, name * ".jld2")
    SMC.smc(loglik_fn, setup_linear_model().parameters, data; verbose = :none, n_parts = 500,
            n_mh_steps = 1, use_fixed_schedule = false, tempering_target = 0.95, α = 0.9,
            savepath = path, particle_store_path = joinpath(mc_dir, name * ".h5"), kwargs...)
    return path
end

mc_path = mc_smc("run"; smc_seed = 31, save_intermediate = true, intermediate_stage_increment = 10)
mc_out  = load(mc_path)
mc_w, mc_W, mc_cloud = mc_out["w"], mc_out["W"], mc_out["cloud"]
mc_φ    = mc_cloud.tempering_schedule

@testset "smc_mdd_diagnostics on an SMC run" begin
    d = smc_mdd_diagnostics(mc_path; phi_breaks = [0.01, 0.1, 0.5])
    d.ok || @show d.checks d.n_zero_w d.max_zero_share d.ess_cloud_maxdev   # which check failed, if any
    @test d.ok
    @test all(values(d.checks))
    @test haskey(d.checks, :logged_matches) && haskey(d.checks, :resamples_match)
    @test haskey(d.checks, :complete) && haskey(d.checks, :ess_matches_cloud) && !haskey(d.checks, :ti_gap_nonneg)
    @test d.ess_cloud_maxdev < 1e-12
    # Bitwise: the stage-by-stage recomputation, smc_log_mdd and the logged estimate
    @test d.log_mdd === SMC.smc_log_mdd(mc_w, mc_W)
    @test d.log_mdd === mc_out["log_mdd_estimates"]["smc"]
    @test d.n_stages == length(mc_φ) == size(mc_w, 2) == mc_cloud.stage_index
    @test d.phi_end == 1.0
    @test d.n_resampled == mc_cloud.resamples
    @test d.ti_gap >= 0 && all(d.increments .- d.ti_terms .>= -1e-12)
    @test sum(r.n_stages for r in d.by_phi) == d.n_stages - 1
    @test sum(r.log_mdd for r in d.by_phi) ≈ d.log_mdd
    @test sum(r.ti for r in d.by_phi) ≈ d.ti
    @test all(0 .< d.ess .<= 1) && all(0 .< d.cess .<= 1 + 1e-12)
    # The ESS / N recorded in the stage health is the same quantity
    @test d.ess ≈ mc_out["stage_health"]["ess"]
    @test isfinite(d.loglh_final_mean) && d.loglh_final_mean ≈ mean(SMC.get_loglh(mc_cloud))
    # Same answer from the Cloud method and from the arrays
    c = smc_mdd_diagnostics(mc_cloud, mc_w, mc_W; phi_breaks = [0.01, 0.1, 0.5],
                            logged = mc_out["log_mdd_estimates"]["smc"])
    @test c.checks == d.checks && c.log_mdd === d.log_mdd && c.increments == d.increments
    @test smc_mdd_diagnostics(mc_path; tempering_schedule = mc_φ).log_mdd === d.log_mdd
end

@testset "smc_mdd_diagnostics catches broken weights" begin
    base = smc_mdd_diagnostics(mc_w, mc_W, mc_φ; resamples = mc_cloud.resamples)
    @test base.ok
    k = 5   # some stage in the middle

    # A dropped column of w (or of W): stage count and the recomputation both fail
    d = smc_mdd_diagnostics(mc_w[:, setdiff(1:end, k)], mc_W, mc_φ)
    @test !d.ok && !d.checks.n_columns && !d.checks.log_mdd_matches
    d = smc_mdd_diagnostics(mc_w, mc_W[:, setdiff(1:end, k)], mc_φ)
    @test !d.ok && !d.checks.n_columns
    d = smc_mdd_diagnostics(mc_w, mc_W, mc_φ[1:end-1])
    @test !d.ok && !d.checks.n_columns

    # A NaN, an Inf and a negative incremental weight
    i = findfirst(>(0), mc_w[:, k])   # a particle with a positive incremental weight
    for bad in (NaN, Inf, -1.0)
        w = copy(mc_w); w[i, k] = bad
        d = smc_mdd_diagnostics(w, mc_W, mc_φ)
        @test !d.ok && !d.checks.weights_valid && !d.checks.loglh_finite
    end
    # A zero (an underflowed exp(Δφ log L)) is legitimate: counted, not flagged
    w = copy(mc_w); w[i, k] = 0.0
    d = smc_mdd_diagnostics(w, mc_W, mc_φ)
    @test d.ok && d.n_zero_w == base.n_zero_w + 1 && isfinite(d.ti) && d.ti_gap >= 0
    # A stage whose weights are all zero is not
    w = copy(mc_w); w[:, k] .= 0.0
    d = smc_mdd_diagnostics(w, mc_W, mc_φ)
    @test !d.ok && !d.checks.weights_valid && d.checks.loglh_finite
    W = copy(mc_W); W[3, k] = NaN
    d = smc_mdd_diagnostics(mc_w, W, mc_φ)
    @test !d.ok && !d.checks.weights_valid && d.n_nonfinite == 1

    # Mis-normalized W: a column scaled by 1.01, or one particle's weight moved
    W = copy(mc_W); W[:, k] .*= 1.01
    d = smc_mdd_diagnostics(mc_w, W, mc_φ)
    @test !d.ok && !d.checks.W_sums && d.W_sum_maxdev ≈ 0.01
    W = copy(mc_W); W[1, k] += 1e-3
    @test !smc_mdd_diagnostics(mc_w, W, mc_φ).checks.W_sums

    # w[:, 1] is not where SMC leaves it
    w = copy(mc_w); w[:, 1] .= 1.0
    d = smc_mdd_diagnostics(w, mc_W, mc_φ)
    @test !d.ok && !d.checks.w_first_column && d.checks.log_mdd_matches   # the sum never uses it

    # A broken schedule, a logged value off by one ulp, a wrong resampling count
    φ = copy(mc_φ); φ[k] = φ[k+1]
    @test !smc_mdd_diagnostics(mc_w, mc_W, φ).checks.phi_path
    d = smc_mdd_diagnostics(mc_w, mc_W, mc_φ; logged = nextfloat(base.log_mdd))
    @test !d.ok && !d.checks.logged_matches
    d = smc_mdd_diagnostics(mc_w, mc_W, mc_φ; resamples = mc_cloud.resamples + 1)
    @test !d.ok && !d.checks.resamples_match

    # A schedule shifted by one stage (same length, still increasing): a final file must end at 1
    φs = vcat(0.0, mc_φ[2] / 2, mc_φ[2:end-1])
    @test smc_mdd_diagnostics(mc_w, mc_W, φs).ok                     # nothing else sees it
    d = smc_mdd_diagnostics(mc_w, mc_W, φs; logged = base.log_mdd)
    @test !d.ok && !d.checks.complete && d.checks.logged_matches

    # Swapped columns and zeroed weights: valid-looking weights that only the cloud's ESS
    # history (or `logged`) ties to their stage. The Jensen gap stays ≥ 0 regardless.
    ess_kw = (ess_cloud = mc_cloud.ESS, resamples = mc_cloud.resamples)
    @test smc_mdd_diagnostics(mc_w, mc_W, mc_φ; ess_kw...).ok
    j = first(j for j in 3:size(mc_w, 2)-1 if !(j in base.resampled_stages) && !(j + 1 in base.resampled_stages))
    W = copy(mc_W); W[:, [j, j+1]] = W[:, [j+1, j]]
    @test smc_mdd_diagnostics(mc_w, W, mc_φ).ok                      # no cloud: not caught
    d = smc_mdd_diagnostics(mc_w, W, mc_φ; ess_kw...)
    @test !d.ok && !d.checks.ess_matches_cloud && d.ti_gap >= 0
    w = copy(mc_w); w[:, [j, j+1]] = w[:, [j+1, j]]
    d = smc_mdd_diagnostics(w, mc_W, mc_φ; ess_kw...)
    @test !d.ok && !d.checks.ess_matches_cloud
    w = copy(mc_w); w[1:end÷2, j] .= 0.0
    d = smc_mdd_diagnostics(w, mc_W, mc_φ)
    @test d.ok && d.max_zero_share >= 0.5                             # visible, not flagged
    @test !smc_mdd_diagnostics(w, mc_W, mc_φ; ess_kw...).checks.ess_matches_cloud
    @test !smc_mdd_diagnostics(mc_w, mc_W, mc_φ; ess_cloud = mc_cloud.ESS[1:end-1]).checks.ess_matches_cloud
end

@testset "smc_check_resume after a real resume" begin
    ckpts = sort([f for f in readdir(mc_dir) if startswith(f, "run_stage=")],
                 by = f -> parse(Int, match(r"stage=(\d+)", f)[1]))
    @test !isempty(ckpts)
    ckpt = joinpath(mc_dir, first(ckpts))
    s = parse(Int, match(r"stage=(\d+)", ckpt)[1])
    @test s < size(mc_w, 2)

    # The run that wrote the checkpoint
    r = smc_check_resume(ckpt, mc_path)
    @test r.ok && r.stage == s && r.n_stages == size(mc_w, 2)
    @test r.w_equal && r.W_equal && r.phi_equal && r.cloud_weights_equal
    # Stage s+1 was weighted with the checkpoint's particles (not a bridge: the check applies)
    @test r.loglh_next === true && r.loglh_next_maxdev < 1e-9

    # A run resumed from it (SMC's continue_intermediate)
    res_path = mc_smc("resumed"; smc_seed = 31, continue_intermediate = true, loadpath = ckpt)
    r = smc_check_resume(ckpt, res_path)
    @test r.ok && r.stage == s && r.loglh_next === true
    res = load(res_path)
    d = smc_mdd_diagnostics(res_path)
    @test d.ok && d.log_mdd === res["log_mdd_estimates"]["smc"]
    @test res["w"] == mc_w && res["W"] == mc_W     # seeded resume is bitwise
    @test d.log_mdd === smc_mdd_diagnostics(mc_path).log_mdd

    # The checkpoint itself is a consistent partial run
    dc = smc_mdd_diagnostics(ckpt)
    @test dc.ok && dc.phi_end < 1 && dc.logged === nothing
    @test dc.increments == d.increments[1:s-1]

    # Array method, and what it catches
    w0, W0, c0 = JLD2.jldopen(f -> (f["w"], f["W"], f["cloud"]), ckpt, "r")
    φ0 = c0.tempering_schedule
    @test smc_check_resume(w0, W0, φ0, mc_w, mc_W, mc_φ).ok
    l0 = SMC.get_loglh(c0)
    r = smc_check_resume(w0, W0, φ0, mc_w, mc_W, mc_φ; loglh_ckpt = l0)
    @test r.ok && r.loglh_next === true
    # Stages after the checkpoint out of order: the first s columns agree, the next does not
    @test s + 2 <= size(mc_w, 2)
    w = copy(mc_w); w[:, [s+1, s+2]] = w[:, [s+2, s+1]]
    r = smc_check_resume(w0, W0, φ0, w, mc_W, mc_φ; loglh_ckpt = l0)
    @test !r.ok && r.w_equal && r.W_equal && r.phi_equal && r.loglh_next === false
    # Skipped without a stage after s, or without loglh_ckpt
    @test smc_check_resume(w0, W0, φ0, w0, W0, φ0; loglh_ckpt = l0).loglh_next === nothing
    @test smc_check_resume(w0, W0, φ0, w, mc_W, mc_φ).loglh_next === nothing
    w = copy(mc_w); w[findfirst(>(0), w[:, s]), s] *= 1 + eps()
    r = smc_check_resume(w0, W0, φ0, w, mc_W, mc_φ)
    @test !r.ok && !r.w_equal && r.W_equal && r.phi_equal
    W = copy(mc_W); W[1, 2] += 1.0
    @test !smc_check_resume(w0, W0, φ0, mc_w, W, mc_φ).W_equal
    φ = copy(mc_φ); φ[s] = nextfloat(φ[s])
    @test !smc_check_resume(w0, W0, φ0, mc_w, mc_W, φ).phi_equal
    # A final file that dropped a stage of the checkpoint (or the checkpoint's last column)
    r = smc_check_resume(w0, W0, φ0, mc_w[:, setdiff(1:end, 2)], mc_W[:, setdiff(1:end, 2)],
                         mc_φ[setdiff(1:end, 2)])
    @test !r.ok && !r.w_equal
    r = smc_check_resume(w0, W0, φ0, mc_w[:, 1:s-1], mc_W[:, 1:s-1], mc_φ[1:s-1])
    @test !r.ok && !r.sizes_ok
end

@testset "smc_mdd_diagnostics on a μ = 0 bridge with log_prob_old_data" begin
    # Old cloud on the first half of the sample, bridged to the full sample (B1: the saved w
    # leave log p̃(Ỹ) out, and the logged estimate adds it once)
    old_data = mc_data[:, 1:50]
    old_path = mc_smc("old", old_data; smc_seed = 41)
    old      = load(old_path)
    lpod     = old["log_mdd_estimates"]["smc"]
    br_path  = mc_smc("bridge"; smc_seed = 42, old_data = old_data,
                      old_cloud = old["cloud"], tempered_update_prior_weight = 0.0,
                      log_prob_old_data = lpod, save_intermediate = true, intermediate_stage_increment = 2)
    br = load(br_path)
    d  = smc_mdd_diagnostics(br_path; log_mdd_offset = lpod)
    @test d.ok && all(values(d.checks))
    @test br["log_mdd_estimates"]["smc"] == d.log_mdd + lpod
    @test d.log_mdd === SMC.smc_log_mdd(br["w"], br["W"])
    @test d.ti_gap >= 0
    # Without the offset the logged value (a level) is not the bare sum (an increment)
    @test !smc_mdd_diagnostics(br_path).checks.logged_matches
    @test haskey(d.checks, :ess_matches_cloud)
    # Resume check on a bridge checkpoint: columns compared, the loglh tie skipped (bridge factor)
    ck = joinpath(mc_dir, "bridge_stage=2.jld2")
    if isfile(ck)
        r = smc_check_resume(ck, br_path)
        @test r.ok && r.loglh_next === nothing
    end
end

@testset "Fixed tempering schedule (SMC's default): checkpoint and resume" begin
    # The cloud holds all n_Φ values of a fixed schedule from the start, so a checkpoint's
    # schedule is longer than its w; only the stages that ran are compared
    fx_path = mc_smc("fixed"; smc_seed = 51, use_fixed_schedule = true, n_Φ = 40,
                     save_intermediate = true, intermediate_stage_increment = 10)
    ck = joinpath(mc_dir, "fixed_stage=10.jld2")
    @test isfile(ck)
    w0, c0 = JLD2.jldopen(f -> (f["w"], f["cloud"]), ck, "r")
    @test size(w0, 2) == 10 && length(c0.tempering_schedule) == 40
    d = smc_mdd_diagnostics(fx_path)
    @test d.ok && d.n_stages == 40 && d.phi_end == 1.0
    dc = smc_mdd_diagnostics(ck)
    @test dc.ok && dc.n_stages == 10 && dc.phi_end == c0.tempering_schedule[10] < 1
    @test dc.increments == d.increments[1:9]
    r = smc_check_resume(ck, fx_path)
    @test r.ok && r.sizes_ok && r.stage == 10 && r.loglh_next === true
    res_path = mc_smc("fixed_resumed"; smc_seed = 51, use_fixed_schedule = true, n_Φ = 40,
                      continue_intermediate = true, loadpath = ck)
    @test load(res_path, "w") == load(fx_path, "w") && load(res_path, "W") == load(fx_path, "W")
    r = smc_check_resume(ck, res_path)
    @test r.ok && r.sizes_ok && r.loglh_next === true
    @test smc_mdd_diagnostics(res_path).ok
    # A final schedule shorter than its w is still an error
    @test !smc_mdd_diagnostics(load(fx_path, "w"), load(fx_path, "W"),
                               c0.tempering_schedule[1:39]).checks.n_columns
end
