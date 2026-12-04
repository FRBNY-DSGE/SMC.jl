## Marginal Data Density

```@meta
CurrentModule = SMC
```

`smc` saves several log marginal data density (MDD) estimates in `log_mdd_estimates`. They
can disagree by tens of log points in large models, and only some of them can be trusted
there. Which one to use:

| Estimator | Cost | Use it for |
|:----------|:-----|:-----------|
| `bridge_sampling` (real line, t proposal) | one likelihood per proposal draw (M ≈ N) | **the MDD to report and compare models with** |
| `is_lower_bound` | ~1,000 likelihoods | a check: an estimate well below the bound is wrong |
| `modified_harmonic_mean` (`real_line = true`) | none | a cheap cross-check on the final cloud |
| SMC incremental weights (`smc_log_mdd`) | none | only once it agrees with the bridge |

Why:

- **SMC's sum of incremental weights is biased low when the mutation lags the target.** If
  the MH mutation mixes slowly, each stage's cloud sits in lower-likelihood regions than the
  tempered posterior, every increment is too small, and the shortfall adds up over the stages.
  The bookkeeping can be exactly right and the estimate still 50 log points too low (ss114,
  d = 93). Nothing in the run itself flags it.
- **Bridge sampling** (Meng and Wong 1996) uses only the final cloud and fresh draws from a
  proposal fitted to it, so it does not inherit the path's error. The defaults (parameters
  mapped to the real line by `bounds_transform`, a multivariate t with ν = 7 fitted to a
  random half of the cloud, the other half the posterior side) matched analytic MDDs to
  within 0.01 in conjugate tests at d = 93 and were stable to ±0.25 across ν, splits and
  proposal halves on the ss114 cloud. Fitting and estimating on the same particles
  (`split = :all`) is biased by about -0.15 there. Its standard error is Frühwirth-Schnatter's
  (2004), with the posterior-side variance cluster-robust over duplicate particles (or Eve
  indices), plus a batch-means SE.
- **The modified harmonic mean** (Geweke 1999) needs no likelihood evaluations, but in
  model space its normal f puts mass outside the parameter bounds when the posterior sits near
  a bound, which biases it **up** (by -log F_τ; `support_correction = true` estimates it). On the
  real line that bias disappears, but with a non-Gaussian posterior one particle can still
  carry much of the harmonic sum (`max_share`), and neither SE sees regions the cloud never
  visited.
- **Prior normalization.** All estimators use the stored log prior, which is not renormalized
  to the value bounds or to the region with a finite likelihood, whereas SMC's initial draws
  are. Add `effective_prior_lognorm(parameters; …)` (`lognorm` keyword) to put an estimate on
  SMC's footing; it is usually a fraction of a log point.

The estimation-AI note "MDD-TIEBREAK" has the ss114 case and the conjugate tests behind these
recommendations.

### Production use (likelihoods on SGE arrays)

```julia
bd = bridge_draws(θ, logpost, weights; free_para_inds = free, bounds = bounds_transform(m.parameters;
                  regime_switching = true), M = 15_000, rng = Xoshiro(1))
P  = proposal_parameters(bd)            # evaluate log likelihood + log prior at the rows of P
                                        # with bd.in_support (others: -Inf), e.g. as an SGE array
res = bridge_combine(bd, logkernel; lognorm = effective_prior_lognorm(m.parameters;
                     regime_switching = true, p_valid = (n_valid, n_draws)).lognorm)
res.log_mdd, res.nse, res.nse_batch, res.is_log_mdd
```

### Checking the incremental-weight bookkeeping

`smc_mdd_diagnostics` recomputes `smc_log_mdd` stage by stage from the saved `w` and `W`
and checks the matrices:
- they have one column per stage;
- the `W` columns sum to N, and `w[:, 1]` is unused;
- there are no NaN, Inf or negative weights (zeros from underflow are counted, not flagged);
- the resampled columns (all ones) match `cloud.resamples`;
- the ESS recomputed from `w` and `W` matches `cloud.ESS`, which ties each column pair to its
  stage;
- the logged value matches, and a final file ends at φ = 1.

It also returns the per-stage increments, the incremental ESS, a split by φ range and the
left-Riemann thermodynamic integral of the same weights. The SMC sum exceeds that integral by
Jensen's inequality for any weights, so the gap is information, not a check.

`smc_check_resume` checks that a run resumed from a checkpoint kept the checkpoint's columns
of `w`, `W` and φ. For a run that is not a bridge, it also checks that the next stage was
weighted with the checkpoint's log-likelihoods.

Passing them shows the sum is computed correctly for the path the sampler took; it says
nothing about the low bias above.

```julia
d = smc_mdd_diagnostics("smc_cloud_….jld2"; phi_breaks = [0.01, 0.1, 0.5])
d.ok, d.checks, d.log_mdd, d.ti_gap, d.by_phi
smc_check_resume("smc_cloud_…_stage=590.jld2", "smc_cloud_….jld2").ok
```

### Functions

```@docs
bridge_sampling
bridge_draws
bridge_combine
bridge_estimate
is_lower_bound
is_bound_draws
is_bound_combine
modified_harmonic_mean
effective_prior_lognorm
prior_inbounds_logmass
BoundsTransform
parameter_slots
duplicate_clusters
smc_log_mdd
smc_mdd_diagnostics
smc_check_resume
```
