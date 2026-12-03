# Checks on the SMC log MDD bookkeeping (reliability plan, item 3): recompute `smc_log_mdd`
# from the saved incremental (w) and normalized (W) weight matrices, check their shapes and
# values against the tempering schedule, split the sum by stage and φ range, compare it with
# the left-Riemann thermodynamic integral of the same weights (Jensen), and check that a run
# resumed from a checkpoint kept the checkpoint's columns.
#
# These check that the sum is computed correctly for the path the sampler took. They do not
# check the path: a cloud that lags the tempered targets biases the sum low with every check
# here passing (see the warning in `smc_log_mdd`).

"""
```
smc_mdd_diagnostics(w, W, tempering_schedule; phi_breaks = Float64[], logged = nothing,
                    log_mdd_offset = 0.0, resamples = nothing, loglh_final = nothing,
                    rtol = 1e-10)
smc_mdd_diagnostics(cloud::Cloud, w, W; kwargs...)
smc_mdd_diagnostics(path::AbstractString; tempering_schedule = nothing, kwargs...)
```
Recompute and check the SMC log MDD from the weight matrices `smc` saves: `w` (N × S, the
incremental weights w̃ₙ, column 1 unused and zero) and `W` (N × S, the normalized weights after
stage n's correction, set to one when stage n resampled; column 1 the initial weights), with
`tempering_schedule` the S tempering values φ₁ = 0 < … < φ_S.

The log MDD is recomputed stage by stage as Σₙ log((1/N) Σᵢ w̃ⁱₙ Wⁱₙ₋₁), with
N = Σᵢ Wⁱ₁ as `smc_log_mdd` uses, by different code; `checks.log_mdd_matches` requires the
two to agree bitwise.

The file method reads `w`, `W` and `cloud` (the tempering schedule, `resamples` and the final
log-likelihoods) from an `smc` output or checkpoint file, and `log_mdd_estimates["smc"]` as
`logged` when present. Clouds written by an older SMC load as JLD2 reconstructions, whose
fields are read the same way; pass `tempering_schedule` to skip the cloud.

Keyword arguments:
- `phi_breaks`: φ values that split the log MDD into ranges (0, b₁], (b₁, b₂], …, (b_K, 1];
  a stage belongs to the range holding its φₙ.
- `logged`: the logged estimate (`log_mdd_estimates["smc"]`), checked bitwise against
  log MDD + `log_mdd_offset`. For a μ = 0 bridge run with `log_prob_old_data`, pass that as
  `log_mdd_offset` (the saved `w` leave it out, B1).
- `resamples`: the cloud's resampling count, checked against the number of resampled columns.
- `loglh_final`: the final cloud's log-likelihoods; their mean is returned beside the
  reconstructed mean at the last stage (information only: those are the particles before the
  last mutation).
- `rtol`: relative tolerance for the W column sums.

Returns a NamedTuple:
- `log_mdd`: the recomputed sum; `smc_log_mdd`: `smc_log_mdd(w, W)`; `logged`.
- `checks`: a NamedTuple of Bools, and `ok = all(checks)`:
  - `n_columns`: `w`, `W` and the schedule all have S columns (stages);
  - `phi_path`: φ₁ = 0, φ increasing, φ_S ≤ 1;
  - `w_first_column`: `w[:, 1]` is zero, as `smc` writes it (it never enters the sum);
  - `W_sums`: every column of `W` sums to N = size(W, 1) (within `rtol`);
  - `weights_valid`: no NaN, Inf or negative value in `w` or `W`, and every stage's
    Σᵢ w̃ⁱₙ Wⁱₙ₋₁ > 0 (else its log increment is -Inf);
  - `loglh_finite`: the reconstructed log-likelihoods log w̃ₙ / Δφₙ are finite for every
    particle with w̃ > 0;
  - `log_mdd_matches`: `log_mdd == smc_log_mdd(w, W)`;
  - `ti_gap_nonneg`: `ti_gap ≥ 0` (up to rounding);
  - `logged_matches` (when `logged` is given), `resamples_match` (when `resamples` is given).
  Zero incremental weights are legitimate and counted in `n_zero_w`: exp(Δφ log L) underflows
  for particles with a very low likelihood (diffuse priors, early stages), and a bridge gives
  particles with a -Inf new-data likelihood zero weight. Their reconstructed log-likelihood is
  unknown (below log(nextfloat(0.0)) / Δφ); `mean_loglh` and `ti` use that bound for them,
  which keeps the Jensen inequality.
- `n_stages`, `n_parts`, `phi_end`, `n_resampled` (columns 2:S that are all one) and
  `resampled_stages`, `w_col1_zero`, `W_sum_maxdev` (max |column sum - N| / N), `n_nonfinite`
  (NaN or Inf in `w` or `W`), `n_zero_w`, `n_zero_W`.
- Per stage n = 2:S (vectors of length S - 1): `stages`, `phi`, `dphi`, `increments` (the
  terms of the log MDD), `ess` (ESS / N of the weights after the correction, before any
  resampling: (Σ w̃W)² / (N Σ (w̃W)²)), `cess` (`conditional_ess(w̃ₙ, Wₙ₋₁)`, the incremental
  ESS relative to the previous weights), `mean_loglh` (E_{φₙ₋₁} of log w̃ₙ / Δφₙ under the
  weights Wₙ₋₁ / N) and `ti_terms` (Δφₙ · `mean_loglh`).
- `ti`: the left-Riemann thermodynamic integral Σₙ Δφₙ E_{φₙ₋₁}[log L], and
  `ti_gap = log_mdd - ti`, ≥ 0 stage by stage by Jensen's inequality
  (log E[w̃] ≥ E[log w̃]); a negative gap means `w` and `W` do not belong together.
- `by_phi`: one NamedTuple (`lo`, `hi`, `n_stages`, `log_mdd`, `ti`) per φ range.
- `loglh_last_mean`, `loglh_final_mean`.

For a bridge (`tempered_update`), log w̃ₙ / Δφₙ is the log-likelihood less the old-data bridge
factor, and `ti` integrates that; the identities are the same.
"""
function smc_mdd_diagnostics(w::AbstractMatrix, W::AbstractMatrix, tempering_schedule::AbstractVector;
                             phi_breaks::AbstractVector{<:Real} = Float64[],
                             logged::Union{Nothing, Real} = nothing, log_mdd_offset::Real = 0.0,
                             resamples::Union{Nothing, Integer} = nothing,
                             loglh_final::Union{Nothing, AbstractVector} = nothing,
                             rtol::Real = 1e-10)
    φ = tempering_schedule
    n_parts, S = size(W)
    size(w, 1) == n_parts ||
        throw(DimensionMismatch("w has $(size(w, 1)) rows but W has $n_parts"))
    issorted(phi_breaks) || throw(ArgumentError("phi_breaks must be sorted"))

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
    loglh_ok     = all(k -> all(i -> w[i, k] == 0 || isfinite(_nanlog(w[i, k]) / dφ[k-1]), 1:n_parts), stages)
    stage_sums_ok = all(k -> sum(w[:, k] .* W[:, k-1]) > 0, stages)

    checks = (n_columns       = size(w, 2) == S == length(φ),
              phi_path        = !isempty(φ) && φ[1] == 0 && all(>(0), diff(φ)) && φ[end] <= 1,
              w_first_column  = size(w, 2) >= 1 && all(iszero, w[:, 1]),
              W_sums          = W_sum_maxdev <= rtol,
              weights_valid   = n_nonfinite == 0 && all(>=(0), w) && all(>=(0), W) && stage_sums_ok,
              loglh_finite    = loglh_ok,
              log_mdd_matches = log_mdd == smc_value,
              ti_gap_nonneg   = ti_gap >= -sqrt(eps()) * max(1.0, abs(log_mdd)))
    logged === nothing ||
        (checks = merge(checks, (logged_matches = logged == log_mdd + log_mdd_offset,)))
    resamples === nothing ||
        (checks = merge(checks, (resamples_match = resamples == length(resampled_stages),)))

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
            n_stages = S, n_parts = n_parts, phi_end = isempty(φ) ? NaN : Float64(φ[end]),
            n_resampled = length(resampled_stages), resampled_stages = resampled_stages,
            w_col1_zero = checks.w_first_column, W_sum_maxdev = W_sum_maxdev,
            n_nonfinite = n_nonfinite, n_zero_w = count(iszero, w_rest), n_zero_W = count(iszero, W),
            stages = stages, phi = phi_k, dphi = dφ, increments = increments, ess = ess, cess = cess,
            mean_loglh = mean_loglh, ti_terms = ti_terms, ti = ti, ti_gap = ti_gap, by_phi = by_phi,
            loglh_last_mean = isempty(mean_loglh) ? NaN : mean_loglh[end],
            loglh_final_mean = loglh_final === nothing ? NaN : sum(loglh_final) / length(loglh_final))
end

function smc_mdd_diagnostics(cloud::Cloud, w::AbstractMatrix, W::AbstractMatrix; kwargs...)
    return smc_mdd_diagnostics(w, W, cloud.tempering_schedule; resamples = cloud.resamples,
                               loglh_final = get_loglh(cloud), kwargs...)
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
                               resamples = cloud.resamples, loglh_final = loglh, kwargs...)
end

"""
```
smc_check_resume(w_ckpt, W_ckpt, φ_ckpt, w, W, φ)
smc_check_resume(checkpoint_path, final_path)
```
Check a run resumed from a checkpoint (`smc(...; continue_intermediate = true)` with the
`<savepath>_stage=s.jld2` file that `save_intermediate` writes): the final `w`, `W` and
tempering schedule must start with the checkpoint's s columns (and s values) exactly, so the
log MDD neither drops nor double-counts a stage. Holds for the run that wrote the checkpoint
too.

Returns a NamedTuple with `ok`, `stage` (= s), `n_stages` (final), `sizes_ok`, `w_equal`,
`W_equal` and `phi_equal`. The file method also returns `cloud_weights_equal`: the
checkpoint cloud's weights equal its last `W` column (what the next stage's increment uses).
"""
function smc_check_resume(w_ckpt::AbstractMatrix, W_ckpt::AbstractMatrix, φ_ckpt::AbstractVector,
                          w::AbstractMatrix, W::AbstractMatrix, φ::AbstractVector)
    s = size(w_ckpt, 2)
    sizes_ok = size(W_ckpt, 2) == s && length(φ_ckpt) == s &&
               size(w, 1) == size(w_ckpt, 1) && size(W, 1) == size(W_ckpt, 1) &&
               size(w, 2) >= s && size(W, 2) >= s && length(φ) >= s
    w_equal   = sizes_ok && isequal(w[:, 1:s], w_ckpt)
    W_equal   = sizes_ok && isequal(W[:, 1:s], W_ckpt)
    phi_equal = sizes_ok && isequal(φ[1:s], φ_ckpt)
    return (ok = sizes_ok && w_equal && W_equal && phi_equal, stage = s, n_stages = size(w, 2),
            sizes_ok = sizes_ok, w_equal = w_equal, W_equal = W_equal, phi_equal = phi_equal)
end

function smc_check_resume(checkpoint_path::AbstractString, final_path::AbstractString)
    w0, W0, c0 = JLD2.jldopen(f -> (f["w"], f["W"], f["cloud"]), checkpoint_path, "r")
    w1, W1, c1 = JLD2.jldopen(f -> (f["w"], f["W"], f["cloud"]), final_path, "r")
    r = smc_check_resume(w0, W0, c0.tempering_schedule, w1, W1, c1.tempering_schedule)
    # The weight column is the last one of the particle matrix (`ind_weight`), in any Cloud version
    cloud_weights_equal = isequal(c0.particles[:, end], W0[:, end])
    return merge(r, (ok = r.ok && cloud_weights_equal, cloud_weights_equal = cloud_weights_equal))
end

# log that returns NaN for a negative argument instead of throwing (broken weights are reported)
_nanlog(x::Real) = x < 0 ? NaN : log(x)
# an incremental weight that underflowed to zero, at the smallest positive Float64
_floorzero(x::Real) = x == 0 ? nextfloat(0.0) : x
