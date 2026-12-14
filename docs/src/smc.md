## SMC Main Function

You can use SMC to estimate any Bayesian model. This requires (1) parameters and their associated prior distributions (2) data (3) a log-likelihood function. These three ingredients are the only inputs into the smc driver.

`smc(loglikelihood::Function, parameters::ParameterVector, data::Matrix)` function.

Let's look at an example. First, we'll make a model. We need the [ModelConstructors](https://frbny-dsge.github.io/ModelConstructors.jl) package to do that.

```@example
using ModelConstructors
ols_model = GenericModel()
```

Next, assign our intercept and coefficient parameters to the model.
```@example
reg <= parameter(:α1, 0., (-1e5, 1e5), (-1e5, 1e5), Untransformed(), Normal(0, 10), fixed = false)
reg <= parameter(:β1, 0., (-1e5, 1e5), (-1e5, 1e5), Untransformed(), Normal(0, 10), fixed = false)
```
The first argument is the name of the parameter, the second is its initial value, the third and fourther are bounds on the parameter (they should always be the same). If the sampler draws a value outside of these bounds, it'll try again. The fifth argument is whether you would like to perform a transformation on the parameter when using it (ignore this for now--it's for more advanced users). The sixth argument is the prior, ``N(0, 10)``, and last argument says the parameters aren't fixed parameters (i.e. we're trying to estimate them!)

We'll make some artifical data to test our model
```@example
X = rand(100) #hide
β = 1.
α = 1.
y = β*X + α
```

We need a log-likelihood function! Note that it's important you define a log-likelihood function rather than a likelihood function.
```@example
function likelihood_fnct(p, d)
    α = p[1]
    β = p[2]
    Σ = 1
    det_Σ = det(Σ)
    inv_Σ = inv(Σ)
    term1 = -N / 2 * log(2 * π) - 1 /2 * log(det_Σ)
    logprob = 0.
    errors = d[:, 1] .- α .- β .* d[:, 2]
    for t in 1:size(d,1)
        logprob += term1 - 1/2 * dot(errors, inv_Σ * errors)
    end
    return logprob
end
```
And that's it! Now let's run SMC.

```@example
smc(likelihood_fnct, reg.parameters, data, n_parts = 10, use_fixed_schedule = false, tempering_target = 0.97)
```


```@docs
smc(loglikelihood::Function, parameters::ParameterVector{U}, data::Matrix{S};
         kwargs...) where {S<:AbstractFloat, U<:Number}
```

### Freezing parameters (`frozen_params`)

`frozen_params` lists free parameters (by name or by index into the full parameter vector, as
in `param_blocks`) that no Metropolis–Hastings block proposes, so every particle keeps its value
for the rest of the run. They stay free in the model: each particle's value still reaches the
prior and the likelihood. Use it for parameters that the likelihood does not depend on, e.g. a
dummy parameter kept in both models of a bridge. Their marginal then stays what it was when they
were frozen, and the weights do not depend on them.

This holds only in expectation. Frozen values are never rejuvenated, so resampling erodes their
diversity (e.g. 11 distinct values out of 500 particles after about 300 stages). MDD estimates on
the final cloud (modified harmonic mean, bridge sampling) should therefore leave the frozen
dimensions out: where the likelihood does not depend on them, they integrate out against their
prior.

- They leave the last block group (with `param_blocks`) or the random blocks (without).
- They are left out of the drift diagnostic (`drift_params`): their entries of the direction
  (`drift_dir`) and of its EWMA are zero, and `drift_rms` is over the other parameters.
- The acceptance rate divides by the free parameters that move.
- `frozen_params` is saved in checkpoints and in the output.
- The health flags and the stage health CSV leave them out of the "particles are not moving"
  correlation check and the largest-correlation and smallest-jump columns.
- A checkpoint written before the freeze resumes. With `param_blocks`, its last block group must
  be this run's last group plus the frozen parameters; its block scales are kept. The drift
  state is kept, with the frozen entries of its direction zeroed and the alarm history restarted.
- Each entry must be a free parameter listed once and not in `param_blocks`. At least one free
  parameter must still move, and `ridge_mode` must be `:off`. An empty list (the default) changes
  nothing. A checkpoint written with `frozen_params` must be resumed with at least the same list.

```julia
smc(loglikelihood, parameters, data; param_blocks = [[:r]], blockwise_c = true,
    frozen_params = [:σ_dummy, :ρ_dummy])
```
