# Unreleased

New Features:
- `smc_mdd_diagnostics(w, W, tempering_schedule)` (also from a `Cloud` with `w`/`W`, or an
  `smc` output or checkpoint file): recomputes `smc_log_mdd` stage by stage (bitwise) and
  checks the weight bookkeeping (columns per stage, `W` column sums, `w[:, 1]`, NaN/Inf/
  negative weights, resampled columns vs `cloud.resamples`, the ESS history vs `cloud.ESS`,
  the logged value and φ_S = 1 for a final file). Returns per-stage increments, ESS/N and
  conditional ESS, the largest share of zero incremental weights, a split by φ range, and the
  left-Riemann thermodynamic integral with its Jensen gap (information only).
  `smc_check_resume(w_ckpt, W_ckpt, φ_ckpt, w, W, φ)` (or two file paths) checks that a run
  resumed from a checkpoint kept the checkpoint's columns exactly and, for a run that is not
  a bridge, weighted the next stage with the checkpoint's log-likelihoods. Both handle fixed
  schedules, whose cloud holds all n_Φ values from the start. Diagnostics only: no change to
  `smc`.
- Marginal data density estimators (`src/mdd_estimators.jl`, docs page "Marginal Data
  Density"): `bridge_sampling` (Meng–Wong on the real line with a multivariate t proposal;
  one-shot with any `map`/`pmap`, or `bridge_draws` → evaluate `proposal_parameters` →
  `bridge_combine` for SGE arrays), with the Frühwirth-Schnatter SE (cluster-robust over
  duplicate particles or Eves, or the earlier i.i.d.-ESS form), a batch-means SE and the IS
  estimate from the same draws; `is_lower_bound`; `effective_prior_lognorm` (SMC's effective
  prior: in-bounds masses from the CDFs, RootInverseGamma via the InverseGamma CDF of θ², and
  P(finite likelihood)); `bounds_transform` and friends; `parameter_slots`.
- `modified_harmonic_mean` returns per-p estimates with a cluster-bootstrap (or batch) SE,
  the largest term's share and the number of particles inside each ellipsoid, and takes
  `lognorm`, `real_line = true` (with `bounds`) and `support_correction`. Its `log_mdd`
  (and `smc`'s `log_mdd_estimates["mhm"]`) is unchanged; `smc` also saves `mhm_p`,
  `mhm_by_p`, `mhm_se` and `mhm_max_share`.
- `mvnormal_mixture_draw` takes an `rng` keyword (default: the global RNG), so callers such as
  DSGE's Metropolis–Hastings can draw proposals from their own RNG. SMC results are unchanged.
- `smc` takes `param_blocks`: fixed mutation blocks of free parameters (by name or index),
  kept across stages; the parameters no block lists form one more block (split at random by
  `n_blocks`). With `blockwise_c = true` each fixed block, and the rest together, adapts its
  own scale c from its own acceptance rate (same rule and target as `c`). Per-group
  acceptance and scales are recorded in `stage_health` (extra CSV columns) and saved in
  checkpoints (with `blockwise_c`; resuming with other blocks or another `blockwise_c` is
  refused). Both are off by default, and default runs are bitwise unchanged.
- `smc` takes `frozen_params`: free parameters (names or indices) that no MH block proposes,
  so every particle keeps its value. They stay free in the model but leave the mutation
  blocks and the drift diagnostic (`drift_params`); the acceptance rate divides by the free
  parameters that move. Saved in checkpoints and the output. A checkpoint written before the
  freeze resumes (with `param_blocks`: its last group = this run's plus the frozen ones), with
  its block scales and drift state, the frozen entries of the drift direction zeroed and the
  alarm history restarted. For parameters the likelihood does not depend on (e.g. a dummy in
  both models of a bridge; their marginal is kept only in expectation, as resampling erodes
  their diversity, so leave them out of MDD estimates on the final cloud). They are left out
  of the health flags' correlation check and of the stage health CSV's largest-correlation
  and smallest-jump columns. A checkpoint written with them must be resumed with at least the
  same list. Empty (the default): runs are bitwise unchanged.

Changes:
- `smc(...; bridge_sampling = true)` / `smc_bridge_sampling` now use the real-line t
  proposal on the free slots' value bounds (it was a normal in model space, whose mass outside
  the bounds wasted draws), split the cloud by duplicate clusters, and report the
  cluster-robust SE; `log_mdd_estimates` gains `bridge_sampling_nse_batch`,
  `bridge_sampling_is` and `bridge_sampling_is_max_share`. Seeded `bridge_sampling` numbers
  change; everything else in a run is bitwise unchanged.
- `smc_log_mdd`'s docstring warns that the incremental-weight estimate is biased low when the
  mutation lags the target.
- Resuming a checkpoint now zeroes the drift EWMA direction (`g`, `pc`) outside the run's
  `drift_params`. A run resumed with fewer `drift_params` than the checkpoint's kept the old
  weight of the dropped parameters in the direction for good (the EWMA updates only the
  gated entries). Resumes with unchanged `drift_params` are bitwise unchanged.

Bug Fixes:
- Adaptive bridge tempering now handles particles with `-Inf` new-data likelihood without
  stalling the ESS solver; their weight becomes zero at the first positive tempering step.
- A bridge with `0 < tempered_update_prior_weight < 1` now requires `log_prob_old_data`.
  At zero prior share, omitting it keeps the saved MDD as an increment; supplying it
  makes the saved MDD the full-data level. Do not add the old MDD again in that case.
- The mutation step's diagonal proposal component is now scaled by `c` times the
  parameter sd (it was scaled by `c` times the variance), and the proposal density used in
  the MH ratio matches the draws. Acceptance rates are now per MH step (they were summed
  over the `n_mh_steps` steps), so `c` adapts to the target acceptance rate as intended.
  **Both change estimation results**: seeded runs are not reproducible across this change.
  On An–Schorfheide, posterior means move by up to 0.08 posterior sd, sds by about 3%, the
  log MDD gap to bridge sampling shrinks (−0.46 to −0.03 at N = 3,000) and run time
  rises about 30%.
- When a bridge splits one old cloud into particle groups, each part's weights are
  rescaled to its size and its last ESS is computed from its own weights.

# SMC.jl 0.1.15 Release Notes
New Features:
- Marginal data density estimators (`src/mdd_estimators.jl`, docs page "Marginal Data
  Density"): `bridge_sampling` (Meng–Wong on the real line with a multivariate t proposal;
  one-shot with any `map`/`pmap`, or `bridge_draws` → evaluate `proposal_parameters` →
  `bridge_combine` for SGE arrays), with the Frühwirth-Schnatter SE (cluster-robust over
  duplicate particles or Eves, or the earlier i.i.d.-ESS form), a batch-means SE and the IS
  estimate from the same draws; `is_lower_bound`; `effective_prior_lognorm` (SMC's effective
  prior: in-bounds masses from the CDFs, RootInverseGamma via the InverseGamma CDF of θ², and
  P(finite likelihood)); `bounds_transform` and friends; `parameter_slots`.
- `modified_harmonic_mean` returns per-p estimates with a cluster-bootstrap (or batch) SE,
  the largest term's share and the number of particles inside each ellipsoid, and takes
  `lognorm`, `real_line = true` (with `bounds`) and `support_correction`. Its `log_mdd`
  (and `smc`'s `log_mdd_estimates["mhm"]`) is unchanged; `smc` also saves `mhm_p`,
  `mhm_by_p`, `mhm_se` and `mhm_max_share`.

Changes:
- `smc(...; bridge_sampling = true)` / `smc_bridge_sampling` now use the real-line t
  proposal on the free slots' value bounds (it was a normal in model space, whose mass outside
  the bounds wasted draws), split the cloud by duplicate clusters, and report the
  cluster-robust SE; `log_mdd_estimates` gains `bridge_sampling_nse_batch`,
  `bridge_sampling_is` and `bridge_sampling_is_max_share`. Seeded `bridge_sampling` numbers
  change; everything else in a run is bitwise unchanged.
- `smc_log_mdd`'s docstring warns that the incremental-weight estimate is biased low when the
  mutation lags the target.

- Option to use different likelihood functions with tempered updates
- Option to make near zero diagonals for proposal densities exactly zero to avoid errors

Bug Fixes:
- Make tempered updates ignore particles with `-Inf` log-likelihoods
- Ensure setting `tempered_update_prior_weight = 1` still works

# SMC.jl 0.1.14 Release Notes
Miscellaneous:
- Implement `add_parameters_to_cloud` to help construct
  a bridge distribution for a new model by using an estimation of a previous
  model, which uses only a subset of the new model's parameters (under some mild assumptions).
- Resolved `logpost` and `logprior` confusion in the source code

# SMC.jl 0.1.13 Release Notes
Miscelleanous:
- Moved `get_fixed_para_inds` and `get_free_para_inds` to ModelConstructors.jl
- Update syntax for HDF5 deprecations

# SMC.jl 0.1.12 Release Notes
New Features:
- Marginal data density estimators (`src/mdd_estimators.jl`, docs page "Marginal Data
  Density"): `bridge_sampling` (Meng–Wong on the real line with a multivariate t proposal;
  one-shot with any `map`/`pmap`, or `bridge_draws` → evaluate `proposal_parameters` →
  `bridge_combine` for SGE arrays), with the Frühwirth-Schnatter SE (cluster-robust over
  duplicate particles or Eves, or the earlier i.i.d.-ESS form), a batch-means SE and the IS
  estimate from the same draws; `is_lower_bound`; `effective_prior_lognorm` (SMC's effective
  prior: in-bounds masses from the CDFs, RootInverseGamma via the InverseGamma CDF of θ², and
  P(finite likelihood)); `bounds_transform` and friends; `parameter_slots`.
- `modified_harmonic_mean` returns per-p estimates with a cluster-bootstrap (or batch) SE,
  the largest term's share and the number of particles inside each ellipsoid, and takes
  `lognorm`, `real_line = true` (with `bounds`) and `support_correction`. Its `log_mdd`
  (and `smc`'s `log_mdd_estimates["mhm"]`) is unchanged; `smc` also saves `mhm_p`,
  `mhm_by_p`, `mhm_se` and `mhm_max_share`.

Changes:
- `smc(...; bridge_sampling = true)` / `smc_bridge_sampling` now use the real-line t
  proposal on the free slots' value bounds (it was a normal in model space, whose mass outside
  the bounds wasted draws), split the cloud by duplicate clusters, and report the
  cluster-robust SE; `log_mdd_estimates` gains `bridge_sampling_nse_batch`,
  `bridge_sampling_is` and `bridge_sampling_is_max_share`. Seeded `bridge_sampling` numbers
  change; everything else in a run is bitwise unchanged.
- `smc_log_mdd`'s docstring warns that the incremental-weight estimate is biased low when the
  mutation lags the target.

- Better print statements during estimation
- Parallel multinomial sampling

Bug Fixes:
- Estimation of regime switching parameters works correctly

# SMC.jl 0.1.11 Release Notes
New Features:
- Marginal data density estimators (`src/mdd_estimators.jl`, docs page "Marginal Data
  Density"): `bridge_sampling` (Meng–Wong on the real line with a multivariate t proposal;
  one-shot with any `map`/`pmap`, or `bridge_draws` → evaluate `proposal_parameters` →
  `bridge_combine` for SGE arrays), with the Frühwirth-Schnatter SE (cluster-robust over
  duplicate particles or Eves, or the earlier i.i.d.-ESS form), a batch-means SE and the IS
  estimate from the same draws; `is_lower_bound`; `effective_prior_lognorm` (SMC's effective
  prior: in-bounds masses from the CDFs, RootInverseGamma via the InverseGamma CDF of θ², and
  P(finite likelihood)); `bounds_transform` and friends; `parameter_slots`.
- `modified_harmonic_mean` returns per-p estimates with a cluster-bootstrap (or batch) SE,
  the largest term's share and the number of particles inside each ellipsoid, and takes
  `lognorm`, `real_line = true` (with `bounds`) and `support_correction`. Its `log_mdd`
  (and `smc`'s `log_mdd_estimates["mhm"]`) is unchanged; `smc` also saves `mhm_p`,
  `mhm_by_p`, `mhm_se` and `mhm_max_share`.

Changes:
- `smc(...; bridge_sampling = true)` / `smc_bridge_sampling` now use the real-line t
  proposal on the free slots' value bounds (it was a normal in model space, whose mass outside
  the bounds wasted draws), split the cloud by duplicate clusters, and report the
  cluster-robust SE; `log_mdd_estimates` gains `bridge_sampling_nse_batch`,
  `bridge_sampling_is` and `bridge_sampling_is_max_share`. Seeded `bridge_sampling` numbers
  change; everything else in a run is bitwise unchanged.
- `smc_log_mdd`'s docstring warns that the incremental-weight estimate is biased low when the
  mutation lags the target.

- Estimate regime switching parameters

# SMC.jl 0.1.10 Release Notes
New Features:
- Marginal data density estimators (`src/mdd_estimators.jl`, docs page "Marginal Data
  Density"): `bridge_sampling` (Meng–Wong on the real line with a multivariate t proposal;
  one-shot with any `map`/`pmap`, or `bridge_draws` → evaluate `proposal_parameters` →
  `bridge_combine` for SGE arrays), with the Frühwirth-Schnatter SE (cluster-robust over
  duplicate particles or Eves, or the earlier i.i.d.-ESS form), a batch-means SE and the IS
  estimate from the same draws; `is_lower_bound`; `effective_prior_lognorm` (SMC's effective
  prior: in-bounds masses from the CDFs, RootInverseGamma via the InverseGamma CDF of θ², and
  P(finite likelihood)); `bounds_transform` and friends; `parameter_slots`.
- `modified_harmonic_mean` returns per-p estimates with a cluster-bootstrap (or batch) SE,
  the largest term's share and the number of particles inside each ellipsoid, and takes
  `lognorm`, `real_line = true` (with `bounds`) and `support_correction`. Its `log_mdd`
  (and `smc`'s `log_mdd_estimates["mhm"]`) is unchanged; `smc` also saves `mhm_p`,
  `mhm_by_p`, `mhm_se` and `mhm_max_share`.

Changes:
- `smc(...; bridge_sampling = true)` / `smc_bridge_sampling` now use the real-line t
  proposal on the free slots' value bounds (it was a normal in model space, whose mass outside
  the bounds wasted draws), split the cloud by duplicate clusters, and report the
  cluster-robust SE; `log_mdd_estimates` gains `bridge_sampling_nse_batch`,
  `bridge_sampling_is` and `bridge_sampling_is_max_share`. Seeded `bridge_sampling` numbers
  change; everything else in a run is bitwise unchanged.
- `smc_log_mdd`'s docstring warns that the incremental-weight estimate is biased low when the
  mutation lags the target.

- Bug fixes from last release (save rejoined cloud ater rejoining)"

# SMC.jl 0.1.9 Release Notes
New Features:
- Marginal data density estimators (`src/mdd_estimators.jl`, docs page "Marginal Data
  Density"): `bridge_sampling` (Meng–Wong on the real line with a multivariate t proposal;
  one-shot with any `map`/`pmap`, or `bridge_draws` → evaluate `proposal_parameters` →
  `bridge_combine` for SGE arrays), with the Frühwirth-Schnatter SE (cluster-robust over
  duplicate particles or Eves, or the earlier i.i.d.-ESS form), a batch-means SE and the IS
  estimate from the same draws; `is_lower_bound`; `effective_prior_lognorm` (SMC's effective
  prior: in-bounds masses from the CDFs, RootInverseGamma via the InverseGamma CDF of θ², and
  P(finite likelihood)); `bounds_transform` and friends; `parameter_slots`.
- `modified_harmonic_mean` returns per-p estimates with a cluster-bootstrap (or batch) SE,
  the largest term's share and the number of particles inside each ellipsoid, and takes
  `lognorm`, `real_line = true` (with `bounds`) and `support_correction`. Its `log_mdd`
  (and `smc`'s `log_mdd_estimates["mhm"]`) is unchanged; `smc` also saves `mhm_p`,
  `mhm_by_p`, `mhm_se` and `mhm_max_share`.

Changes:
- `smc(...; bridge_sampling = true)` / `smc_bridge_sampling` now use the real-line t
  proposal on the free slots' value bounds (it was a normal in model space, whose mass outside
  the bounds wasted draws), split the cloud by duplicate clusters, and report the
  cluster-robust SE; `log_mdd_estimates` gains `bridge_sampling_nse_batch`,
  `bridge_sampling_is` and `bridge_sampling_is_max_share`. Seeded `bridge_sampling` numbers
  change; everything else in a run is bitwise unchanged.
- `smc_log_mdd`'s docstring warns that the incremental-weight estimate is biased low when the
  mutation lags the target.

- New functionality to split and join (after splitting) Clouds (allows users to split a large Cloud into smaller Clouds under the Github size limit, to be rejoined by user).

# SMC.jl 0.1.8 Release Notes
New Features:
- Marginal data density estimators (`src/mdd_estimators.jl`, docs page "Marginal Data
  Density"): `bridge_sampling` (Meng–Wong on the real line with a multivariate t proposal;
  one-shot with any `map`/`pmap`, or `bridge_draws` → evaluate `proposal_parameters` →
  `bridge_combine` for SGE arrays), with the Frühwirth-Schnatter SE (cluster-robust over
  duplicate particles or Eves, or the earlier i.i.d.-ESS form), a batch-means SE and the IS
  estimate from the same draws; `is_lower_bound`; `effective_prior_lognorm` (SMC's effective
  prior: in-bounds masses from the CDFs, RootInverseGamma via the InverseGamma CDF of θ², and
  P(finite likelihood)); `bounds_transform` and friends; `parameter_slots`.
- `modified_harmonic_mean` returns per-p estimates with a cluster-bootstrap (or batch) SE,
  the largest term's share and the number of particles inside each ellipsoid, and takes
  `lognorm`, `real_line = true` (with `bounds`) and `support_correction`. Its `log_mdd`
  (and `smc`'s `log_mdd_estimates["mhm"]`) is unchanged; `smc` also saves `mhm_p`,
  `mhm_by_p`, `mhm_se` and `mhm_max_share`.

Changes:
- `smc(...; bridge_sampling = true)` / `smc_bridge_sampling` now use the real-line t
  proposal on the free slots' value bounds (it was a normal in model space, whose mass outside
  the bounds wasted draws), split the cloud by duplicate clusters, and report the
  cluster-robust SE; `log_mdd_estimates` gains `bridge_sampling_nse_batch`,
  `bridge_sampling_is` and `bridge_sampling_is_max_share`. Seeded `bridge_sampling` numbers
  change; everything else in a run is bitwise unchanged.
- `smc_log_mdd`'s docstring warns that the incremental-weight estimate is biased low when the
  mutation lags the target.

- Bug fixes and cleanup:

# SMC.jl 0.1.7 Release Notes
New Features:
- Marginal data density estimators (`src/mdd_estimators.jl`, docs page "Marginal Data
  Density"): `bridge_sampling` (Meng–Wong on the real line with a multivariate t proposal;
  one-shot with any `map`/`pmap`, or `bridge_draws` → evaluate `proposal_parameters` →
  `bridge_combine` for SGE arrays), with the Frühwirth-Schnatter SE (cluster-robust over
  duplicate particles or Eves, or the earlier i.i.d.-ESS form), a batch-means SE and the IS
  estimate from the same draws; `is_lower_bound`; `effective_prior_lognorm` (SMC's effective
  prior: in-bounds masses from the CDFs, RootInverseGamma via the InverseGamma CDF of θ², and
  P(finite likelihood)); `bounds_transform` and friends; `parameter_slots`.
- `modified_harmonic_mean` returns per-p estimates with a cluster-bootstrap (or batch) SE,
  the largest term's share and the number of particles inside each ellipsoid, and takes
  `lognorm`, `real_line = true` (with `bounds`) and `support_correction`. Its `log_mdd`
  (and `smc`'s `log_mdd_estimates["mhm"]`) is unchanged; `smc` also saves `mhm_p`,
  `mhm_by_p`, `mhm_se` and `mhm_max_share`.

Changes:
- `smc(...; bridge_sampling = true)` / `smc_bridge_sampling` now use the real-line t
  proposal on the free slots' value bounds (it was a normal in model space, whose mass outside
  the bounds wasted draws), split the cloud by duplicate clusters, and report the
  cluster-robust SE; `log_mdd_estimates` gains `bridge_sampling_nse_batch`,
  `bridge_sampling_is` and `bridge_sampling_is_max_share`. Seeded `bridge_sampling` numbers
  change; everything else in a run is bitwise unchanged.
- `smc_log_mdd`'s docstring warns that the incremental-weight estimate is biased low when the
  mutation lags the target.

- Permit bridging between clouds with differing numbers of particles

Bug fixes and cleanup:
- Catching domain errors

# SMC.jl 0.1.6 Release Notes
Bug fixes and cleanup:
- Due to erroneous tagging situation, domain error catching included in this tag.

# SMC.jl 0.1.5 Release Notes
Bug fixes and cleanup; most notably, catching domain errors in mutation.

# SMC.jl 0.1.4 Release Notes
Bug fixes and cleanup, including:
- Turn off precompilation (causes issues on some heterogeneous clusters)
- Fix capitalization bug on Mac and Windows
- Fully unit-tested.

# SMC.jl 0.1.3 Release Notes
Bug fixes and cleanup

# SMC.jl 0.1.2 Release Notes
Bug fixes and cleanup

# SMC.jl 0.1.1 Release Notes
Bug fixes and cleanup
