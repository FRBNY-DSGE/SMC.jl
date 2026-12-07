# Checks on the SMC log MDD bookkeeping (reliability plan, item 3): recompute `smc_log_mdd`
# from the saved incremental (w) and normalized (W) weight matrices, check their shapes and
# values against the tempering schedule and the cloud, split the sum by stage and φ range,
# report the left-Riemann thermodynamic integral of the same weights, and check that a run
# resumed from a checkpoint kept the checkpoint's columns.
#
# These check that the sum is computed correctly for the path the sampler took. They do not
# check the path: a cloud that lags the tempered targets biases the sum low with every check
# here passing (see the warning in `smc_log_mdd`).

"""
```
smc_mdd_diagnostics(w, W, tempering_schedule; phi_breaks = Float64[], logged = nothing,
                    log_mdd_offset = 0.0, resamples = nothing, ess_cloud = nothing,
                    loglh_final = nothing, rtol = 1e-10)
smc_mdd_diagnostics(cloud::Cloud, w, W; kwargs...)
smc_mdd_diagnostics(path::AbstractString; tempering_schedule = nothing, kwargs...)
```
Recompute and check the SMC log MDD from the weight matrices `smc` saves: `w` (N × S, the
incremental weights w̃ₙ, column 1 unused and zero) and `W` (N × S, the normalized weights after
stage n's correction, set to one when stage n resampled; column 1 the initial weights), with
`tempering_schedule` the tempering values φ₁ = 0 < φ₂ < …. Only its first S values are used:
with `use_fixed_schedule = true` (the default) the cloud holds all n_Φ values from the start,
so a checkpoint's schedule is longer than its `w`.

The log MDD is recomputed stage by stage as Σₙ log((1/N) Σᵢ w̃ⁱₙ Wⁱₙ₋₁), with
N = Σᵢ Wⁱ₁ as `smc_log_mdd` uses, by different code; `checks.log_mdd_matches` requires the
two to agree bitwise.

The `Cloud` method takes `resamples`, `ess_cloud` and `loglh_final` from the cloud. The file
method reads `w`, `W` and `cloud` from an `smc` output or checkpoint file, and
`log_mdd_estimates["smc"]` as `logged` when present (a final file). Clouds written by an older
SMC load as JLD2 reconstructions, whose fields are read the same way; pass
`tempering_schedule` to skip the cloud.

Keyword arguments:
- `phi_breaks`: φ values that split the log MDD into ranges (0, b₁], (b₁, b₂], …, (b_K, 1];
  a stage belongs to the range holding its φₙ.
- `logged`: the logged estimate (`log_mdd_estimates["smc"]`), checked bitwise against
  log MDD + `log_mdd_offset`. For a μ = 0 bridge run with `log_prob_old_data`, pass that as
  `log_mdd_offset` (the saved `w` leave it out, B1). Giving it also requires φ_S = 1.
- `resamples`: the cloud's resampling count, checked against the number of resampled columns.
- `ess_cloud`: the cloud's ESS history (`cloud.ESS`, one entry per stage, recorded before
  resampling), checked against the ESS recomputed from `w` and `W`. This ties each `w`/`W`
  column pair to its stage: swapped or shifted columns fail it even without `logged`.
- `loglh_final`: the final cloud's log-likelihoods; their mean is returned beside the
  reconstructed mean at the last stage (information only: those are the particles before the
  last mutation).
- `rtol`: relative tolerance for the W column sums and the ESS comparison.

Returns a NamedTuple:
- `log_mdd`: the recomputed sum; `smc_log_mdd`: `smc_log_mdd(w, W)`; `logged`.
- `checks`: a NamedTuple of Bools, and `ok = all(checks)`:
  - `n_columns`: `w` and `W` have the same number S of columns, and the schedule at least S
    values;
  - `phi_path`: φ₁ = 0, φ₁, …, φ_S increasing, φ_S ≤ 1;
  - `w_first_column`: `w[:, 1]` is zero, as `smc` writes it (it never enters the sum);
  - `W_sums`: every column of `W` sums to N = size(W, 1) (within `rtol`);
  - `weights_valid`: no NaN, Inf or negative value in `w` or `W`, and every stage's
    Σᵢ w̃ⁱₙ Wⁱₙ₋₁ > 0 (else its log increment is -Inf);
  - `loglh_finite`: the reconstructed log-likelihoods log w̃ₙ / Δφₙ are finite for every
    particle with w̃ > 0. Implied by `weights_valid` and `phi_path` (barring overflow);
    kept as the direct statement;
  - `log_mdd_matches`: `log_mdd == smc_log_mdd(w, W)`. Both are computed from the same `w`
    and `W`, so this guards against the two formulas drifting apart in the code, not against
    bad weights;
  - `logged_matches` and `complete` (φ_S = 1) when `logged` is given, `resamples_match` when
    `resamples` is given, `ess_matches_cloud` when `ess_cloud` is given.
  Zero incremental weights are legitimate and counted in `n_zero_w` (largest share in one
  stage: `max_zero_share`): exp(Δφ log L) underflows for particles with a very low likelihood
  (diffuse priors, early stages), and a bridge gives particles with a -Inf new-data likelihood
  zero weight. Their reconstructed log-likelihood is unknown (below log(nextfloat(0.0)) / Δφ);
  `mean_loglh` and `ti` use that bound for them. Without `logged` or `ess_cloud`, a partly
  zeroed column shows only in `max_zero_share`.
- `n_stages` (S), `n_parts`, `phi_end` (φ_S), `n_resampled` and `resampled_stages`: the
  stages 2:S whose `W` column is all ones, which is how `smc` marks a resampled stage (a stage
  whose corrected weights happened to be exactly equal would count too);
  `w_col1_zero`, `W_sum_maxdev` (max |column sum - N| / N), `n_nonfinite` (NaN or Inf in `w`
  or `W`), `n_zero_w`, `max_zero_share`, `n_zero_W`, `ess_cloud_maxdev`.
- Per stage n = 2:S (vectors of length S - 1): `stages`, `phi`, `dphi`, `increments` (the
  terms of the log MDD), `ess` (ESS / N of the weights after the correction, before any
  resampling: (Σ w̃W)² / (N Σ (w̃W)²), = `cloud.ESS[n] / N`), `cess`
  (`conditional_ess(w̃ₙ, Wₙ₋₁)`, the incremental ESS relative to the previous weights),
  `mean_loglh` (E_{φₙ₋₁} of log w̃ₙ / Δφₙ under the weights Wₙ₋₁ / N) and `ti_terms`
  (Δφₙ · `mean_loglh`).
- `ti`: the left-Riemann thermodynamic integral Σₙ Δφₙ E_{φₙ₋₁}[log L], and
  `ti_gap = log_mdd - ti`. Information, not a check: by Jensen's inequality
  (log E[w̃] ≥ E[log w̃]) the gap is ≥ 0 stage by stage for any nonnegative weights, so it
  cannot tell whether `w` and `W` belong together. A large gap means the incremental weights
  are dispersed (large steps in φ).
- `by_phi`: one NamedTuple (`lo`, `hi`, `n_stages`, `log_mdd`, `ti`) per φ range.
- `loglh_last_mean`, `loglh_final_mean`.

For a bridge (`tempered_update`), log w̃ₙ / Δφₙ is the log-likelihood less the old-data bridge
factor, and `ti` integrates that; the identities are the same.
"""
function smc_mdd_diagnostics(w::AbstractMatrix, W::AbstractMatrix, tempering_schedule::AbstractVector;
                             phi_breaks::AbstractVector{<:Real} = Float64[],
                             logged::Union{Nothing, Real} = nothing, log_mdd_offset::Real = 0.0,
                             resamples::Union{Nothing, Integer} = nothing,
                             ess_cloud::Union{Nothing, AbstractVector} = nothing,
                             loglh_final::Union{Nothing, AbstractVector} = nothing,
                             rtol::Real = 1e-10)
    n_parts, S = size(W)
    size(w, 1) == n_parts ||
        throw(DimensionMismatch("w has $(size(w, 1)) rows but W has $n_parts"))
    issorted(phi_breaks) || throw(ArgumentError("phi_breaks must be sorted"))
    # A fixed schedule holds all n_Φ values from the start: use the stages that ran
    φ = tempering_schedule[1:min(size(w, 2), length(tempering_schedule))]

    # Stages 2:K have everything they need (w column, previous W column and φ); with matching
    # shapes K = S. A mismatch fails `n_columns` and the rest uses the common stages.
    K = min(size(w, 2), S, length(φ))
    stages = collect(2:K)
    N = sum(W[:, 1])        # as smc_log_mdd

    increments = Float64[_nanlog(sum(w[:, k] .* W[:, k-1]) / N) for k in stages]
    # Plain sum (pairwise, as smc_log_mdd): `init` would switch to a sequential fold
    log_mdd    = isempty(increments) ? 0.0 : sum(increments)
    # smc_log_mdd throws on matrices whose column counts do not line up
    smc_value  = try smc_log_mdd(w, W) catch err; err isa DimensionMismatch || rethrow(); NaN end

    dφ   = Float64[φ[k] - φ[k-1] for k in stages]
    ess  = Float64[(p = w[:, k] .* W[:, k-1]; sum(p)^2 / (n_parts * sum(abs2, p))) for k in stages]
    cess = Float64[conditional_ess(w[:, k], W[:, k-1]) for k in stages]
    # E_{φ_{n-1}}[log L] under W_{n-1}/N; particles with W = 0 drop out (no 0 · -Inf), and an
    # incremental weight of zero counts at the smallest positive Float64 (an upper bound)
    mean_loglh = Float64[sum((W[i, k-1] == 0 ? 0.0 : W[i, k-1] * _nanlog(_floorzero(w[i, k])) / dφ[k-1])
                             for i in 1:n_parts) / N for k in stages]
    ti_terms = dφ .* mean_loglh
    ti       = sum(ti_terms; init = 0.0)
    ti_gap   = log_mdd - ti

    resampled_stages = [k for k in 2:S if all(==(1), W[:, k])]
    col_sums     = vec(sum(W, dims = 1))
    W_sum_maxdev = maximum(abs.(col_sums .- n_parts)) / n_parts
    n_nonfinite  = count(!isfinite, w) + count(!isfinite, W)
    w_rest       = w[:, 2:end]
    zero_shares  = Float64[count(iszero, w[:, k]) / n_parts for k in stages]
    loglh_ok     = all(k -> all(i -> w[i, k] == 0 || isfinite(_nanlog(w[i, k]) / dφ[k-1]), 1:n_parts), stages)
    stage_sums_ok = all(k -> sum(w[:, k] .* W[:, k-1]) > 0, stages)
    phi_end      = isempty(φ) ? NaN : Float64(φ[end])

    checks = (n_columns       = size(w, 2) == S && length(tempering_schedule) >= S,
              phi_path        = !isempty(φ) && φ[1] == 0 && all(>(0), diff(φ)) && φ[end] <= 1,
              w_first_column  = size(w, 2) >= 1 && all(iszero, w[:, 1]),
              W_sums          = W_sum_maxdev <= rtol,
              weights_valid   = n_nonfinite == 0 && all(>=(0), w) && all(>=(0), W) && stage_sums_ok,
              loglh_finite    = loglh_ok,
              log_mdd_matches = log_mdd == smc_value)
    logged === nothing ||
        (checks = merge(checks, (logged_matches = logged == log_mdd + log_mdd_offset,
                                 complete       = phi_end == 1)))
    resamples === nothing ||
        (checks = merge(checks, (resamples_match = resamples == length(resampled_stages),)))
    ess_cloud_maxdev = NaN
    if ess_cloud !== nothing
        ess_ok = length(ess_cloud) == S && K == S
        if ess_ok
            ess_cloud_maxdev = maximum(abs.(ess_cloud[2:S] ./ n_parts .- ess); init = 0.0)
            ess_ok = ess_cloud_maxdev <= max(rtol, 1e-10)
        end
        checks = merge(checks, (ess_matches_cloud = ess_ok,))
    end

    phi_k  = Float64[φ[k] for k in stages]
    edges  = vcat(0.0, Float64.(phi_breaks), 1.0)
    by_phi = map(1:length(edges)-1) do r
        lo, hi = edges[r], edges[r+1]
        idx = findall(x -> lo < x <= hi, phi_k)
        (lo = lo, hi = hi, n_stages = length(idx),
         log_mdd = sum(increments[idx]; init = 0.0), ti = sum(ti_terms[idx]; init = 0.0))
    end

    return (log_mdd = log_mdd, smc_log_mdd = smc_value, logged = logged,
            ok = all(values(checks)), checks = checks,
            n_stages = S, n_parts = n_parts, phi_end = phi_end,
            n_resampled = length(resampled_stages), resampled_stages = resampled_stages,
            w_col1_zero = checks.w_first_column, W_sum_maxdev = W_sum_maxdev,
            n_nonfinite = n_nonfinite, n_zero_w = count(iszero, w_rest),
            max_zero_share = maximum(zero_shares; init = 0.0), n_zero_W = count(iszero, W),
            ess_cloud_maxdev = ess_cloud_maxdev,
            stages = stages, phi = phi_k, dphi = dφ, increments = increments, ess = ess, cess = cess,
            mean_loglh = mean_loglh, ti_terms = ti_terms, ti = ti, ti_gap = ti_gap, by_phi = by_phi,
            loglh_last_mean = isempty(mean_loglh) ? NaN : mean_loglh[end],
            loglh_final_mean = loglh_final === nothing ? NaN : sum(loglh_final) / length(loglh_final))
end

function smc_mdd_diagnostics(cloud::Cloud, w::AbstractMatrix, W::AbstractMatrix; kwargs...)
    return smc_mdd_diagnostics(w, W, cloud.tempering_schedule; resamples = cloud.resamples,
                               ess_cloud = cloud.ESS, loglh_final = get_loglh(cloud), kwargs...)
end

function smc_mdd_diagnostics(path::AbstractString; tempering_schedule = nothing, kwargs...)
    w, W, cloud, logged = JLD2.jldopen(path, "r") do f
        f["w"], f["W"], tempering_schedule === nothing ? f["cloud"] : nothing,
        haskey(f, "log_mdd_estimates") ? f["log_mdd_estimates"]["smc"] : nothing
    end
    cloud === nothing && return smc_mdd_diagnostics(w, W, tempering_schedule; logged = logged, kwargs...)
    # Read by field (and the loglh column by `ind_loglh`), so a cloud reconstructed from an
    # older SMC's Cloud type works too
    loglh = cloud.particles[:, ind_loglh(size(cloud.particles, 2))]
    return smc_mdd_diagnostics(w, W, cloud.tempering_schedule; logged = logged,
                               resamples = cloud.resamples, ess_cloud = cloud.ESS,
                               loglh_final = loglh, kwargs...)
end

"""
```
smc_check_resume(w_ckpt, W_ckpt, φ_ckpt, w, W, φ; loglh_ckpt = nothing, rtol = 1e-9)
smc_check_resume(checkpoint_path, final_path)
```
Check a run resumed from a checkpoint (`smc(...; continue_intermediate = true)` with the
`<savepath>_stage=s.jld2` file that `save_intermediate` writes): the final `w`, `W` and
tempering schedule must start with the checkpoint's s columns (and s values) exactly, so the
log MDD neither drops nor double-counts a stage. Holds for the run that wrote the checkpoint
too. Only the first s values of `φ_ckpt` (and the first size(w, 2) of `φ`) are used: a fixed
schedule holds all n_Φ values from the start.

`loglh_ckpt`, the checkpoint cloud's log-likelihoods, adds `loglh_next`: the first stage after
the checkpoint must have been weighted with them, log w̃_{s+1} / Δφ_{s+1} = log L within
`rtol` (relative to max(1, |log L|)), for every particle with w̃ > 0 (a zero is an underflow).
It applies to runs whose cloud has no old-data likelihood (not a bridge: there log w̃ / Δφ is
log L less the bridge factor) and needs a final file with a stage after s; otherwise
`loglh_next = nothing` and it is skipped. This ties the stages after the checkpoint to the
checkpoint's particles.

Returns a NamedTuple with `ok`, `stage` (= s), `n_stages` (final), `sizes_ok`, `w_equal`,
`W_equal`, `phi_equal`, `loglh_next` and `loglh_next_maxdev`. The file method passes
`loglh_ckpt` when the checkpoint cloud's old-data log-likelihoods are all zero, and also
returns `cloud_weights_equal`: the checkpoint cloud's weights equal its last `W` column
(what the next stage's increment uses).
"""
function smc_check_resume(w_ckpt::AbstractMatrix, W_ckpt::AbstractMatrix, φ_ckpt::AbstractVector,
                          w::AbstractMatrix, W::AbstractMatrix, φ::AbstractVector;
                          loglh_ckpt::Union{Nothing, AbstractVector} = nothing, rtol::Real = 1e-9)
    s = size(w_ckpt, 2)
    sizes_ok = size(W_ckpt, 2) == s && length(φ_ckpt) >= s &&
               size(w, 1) == size(w_ckpt, 1) && size(W, 1) == size(W_ckpt, 1) &&
               size(w, 2) >= s && size(W, 2) >= s && length(φ) >= s
    w_equal   = sizes_ok && isequal(w[:, 1:s], w_ckpt)
    W_equal   = sizes_ok && isequal(W[:, 1:s], W_ckpt)
    phi_equal = sizes_ok && isequal(φ[1:s], φ_ckpt[1:s])
    loglh_next, maxdev = nothing, NaN
    if loglh_ckpt !== nothing && sizes_ok && size(w, 2) > s && length(φ) > s
        Δφ  = φ[s+1] - φ[s]
        idx = findall(>(0), w[:, s+1])
        dev = [abs(log(w[i, s+1]) / Δφ - loglh_ckpt[i]) / max(1.0, abs(loglh_ckpt[i])) for i in idx]
        maxdev     = maximum(dev; init = 0.0)
        loglh_next = length(loglh_ckpt) == size(w, 1) && maxdev <= rtol    # NaN fails
    end
    ok = sizes_ok && w_equal && W_equal && phi_equal && loglh_next !== false
    return (ok = ok, stage = s, n_stages = size(w, 2), sizes_ok = sizes_ok, w_equal = w_equal,
            W_equal = W_equal, phi_equal = phi_equal, loglh_next = loglh_next,
            loglh_next_maxdev = maxdev)
end

function smc_check_resume(checkpoint_path::AbstractString, final_path::AbstractString)
    w0, W0, c0 = JLD2.jldopen(f -> (f["w"], f["W"], f["cloud"]), checkpoint_path, "r")
    w1, W1, c1 = JLD2.jldopen(f -> (f["w"], f["W"], f["cloud"]), final_path, "r")
    # Read by field and column index, so clouds reconstructed from an older SMC work too
    n_cols   = size(c0.particles, 2)
    old      = c0.particles[:, ind_old_loglh(n_cols)]
    loglh    = all(iszero, old) ? c0.particles[:, ind_loglh(n_cols)] : nothing   # skip bridges
    r = smc_check_resume(w0, W0, c0.tempering_schedule, w1, W1, c1.tempering_schedule;
                         loglh_ckpt = loglh)
    # The weight column is the last one of the particle matrix (`ind_weight`)
    cloud_weights_equal = isequal(c0.particles[:, ind_weight(n_cols)], W0[:, end])
    return merge(r, (ok = r.ok && cloud_weights_equal, cloud_weights_equal = cloud_weights_equal))
end

# log that returns NaN for a negative argument instead of throwing (broken weights are reported)
_nanlog(x::Real) = x < 0 ? NaN : log(x)
# an incremental weight that underflowed to zero, at the smallest positive Float64
_floorzero(x::Real) = x == 0 ? nextfloat(0.0) : x
