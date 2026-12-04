"""
```
`function solve_adaptive_ϕ(cloud::Cloud, proposed_fixed_schedule::Vector{Float64},
                           i::Int64, j::Int64, ϕ_prop::Float64, ϕ_n1::Float64,
                           tempering_target::Float64, resampled_last_period::Bool)`
```
Solves for next Φ. Returns ϕ_n, resampled_last_period, j, ϕ_prop.
"""
function solve_adaptive_ϕ(cloud::Cloud, proposed_fixed_schedule::Vector{Float64},
                          i::Int64, j::Int64, ϕ_prop::Float64, ϕ_n1::Float64,
                          tempering_target::Float64, resampled_last_period::Bool;
                          tempered_update_prior_weight::Float64 = 0.0,
                          log_prob_old_data::Float64 = 0.0)
    n_Φ = length(proposed_fixed_schedule)

    if resampled_last_period
        # The ESS_bar is reset to target an evenly weighted particle population
        ESS_bar = tempering_target * length(cloud)
        println("Resampled!")
        println("ESS_bar = $(ESS_bar)")
        println("tempering target = $(tempering_target)")
        resampled_last_period = false
    else
        ESS_bar = tempering_target*cloud.ESS[i-1]
        println("Not resampled!")
        println("ESS_bar = $(ESS_bar)")
        println("tempering target = $(tempering_target)")

    end

    loglh = get_loglh(cloud)
    all(x -> x == -Inf, loglh) &&
        throw(ArgumentError("all particles have -Inf new-data likelihood"))

    # Setting up the optimal ϕ solving function for endogenizing the tempering schedule
    optimal_ϕ_function(ϕ) = compute_ESS(get_loglh(cloud), get_weights(cloud), ϕ, ϕ_n1,
                                        old_loglh = get_old_loglh(cloud),
                                        tempered_update_prior_weight = tempered_update_prior_weight,
                                        log_prob_old_data = log_prob_old_data) - ESS_bar

    #println("tempering target: $(tempering_target)")
    # Find ϕ_prop s.t. optimal ϕ_n lies between ϕ_n1 and ϕ_prop --
    # do so by iterating through proposed_fixed_schedule and finding the first
    # ϕ_prop s.t. the ESS falls by more than the targeted amount, ESS_bar

    while optimal_ϕ_function(ϕ_prop) >= 0 && j <= n_Φ
        ϕ_prop = proposed_fixed_schedule[j]
        j += 1
    end

    # At the first positive step, particles with -Inf new-data likelihood lose
    # all weight at once. If that jump alone crosses the ESS target, there is no
    # root between ϕ_n1 and ϕ_prop. Take the proposed positive step so selection
    # can resample the surviving particles and tempering can continue.
    weights = get_weights(cloud)
    dead = loglh .== -Inf
    if any(dead .& (weights .> 0))
        survivor_weights = weights[.!dead]
        survivor_sum = sum(survivor_weights)
        survivor_sum > 0 ||
            throw(ArgumentError("no positive-weight particles have finite new-data likelihood"))
        survivor_ESS = survivor_sum^2 / sum(abs2, survivor_weights)
        if survivor_ESS <= ESS_bar
            ϕ_prop > ϕ_n1 || throw(ArgumentError("adaptive tempering has no positive step"))
            push!(cloud.tempering_schedule, ϕ_prop)
            return ϕ_prop, resampled_last_period, j, ϕ_prop
        end
    end

    # NaN fix:
    if isnan(optimal_ϕ_function(ϕ_prop))
        try
            # Find suitable proposed phi
            ϕ_prop = get_least_upper_bound(get_loglh(cloud), get_weights(cloud), ϕ_n1, ϕ_prop, ESS_bar,
                      old_loglh = get_old_loglh(cloud),
                      tempered_update_prior_weight = tempered_update_prior_weight,
                      log_prob_old_data = log_prob_old_data)

            # Adjust fixed schedule index for continuity
            j_ind = findfirst(x -> x > ϕ_prop, proposed_fixed_schedule)
            j = j_ind
        catch
            println("Finding ϕ_prop requires machine precision < 1e-310. get_least_upper_bound() not sufficient.")
        end
    end

    # Note: optimal_ϕ_function(ϕ_n1) > 0, since ESS_{t-1} always positive.
    # When ϕ_prop != 1.0, there are still ϕ increments strictly below 1 that
    # give the optimal ϕ step, ϕ_n.

    # When ϕ_prop == 1.0 but optimal_ϕ_function(ϕ_prop) < 0, there still exists
    # an optimal ϕ step, ϕ_n, that does not equal 1.
    # Thus the interval [optimal_ϕ_function(ϕ_n1), optimal_ϕ_function(ϕ_prop)] always
    # contains a 0 by construction.

    # Modification makes it such that ϕ_n is the minimum of ϕ_prop (the fixed schedule)
    # at a given stage or the root-solved ϕ such that the ESS drops by the target amount.
    # Thus the adaptive ϕ_schedule is strictly bounded above by the fixed schedule
    # i.e. the adaptive ϕ schedule should not outpace the fixed schedule at the end
    # (when the fixed schedule tends to drop by less than 5% per iteration)
    if ϕ_prop != 1. || optimal_ϕ_function(ϕ_prop) < 0
        try
            ϕ_n = fzero(optimal_ϕ_function, [ϕ_n1, ϕ_prop], xtol = 0.)
        catch
            println("HERE IS THE ERROR x-interval: ", [ϕ_n1, ϕ_prop])
            println("HERE IS THE ERROR y-interval", [optimal_ϕ_function(ϕ_n1), optimal_ϕ_function(ϕ_prop)])
        end
        ϕ_n = fzero(optimal_ϕ_function, [ϕ_n1, ϕ_prop], xtol = 0.)

        push!(cloud.tempering_schedule, ϕ_n)
    else
        ϕ_n = 1.
        push!(cloud.tempering_schedule, ϕ_n)
    end
    return ϕ_n, resampled_last_period, j, ϕ_prop
end

"""
```
`mvnormal_mixture_draw(θ_old::Vector{T}, d_prop::Distribution;
                       c::T = 1.0, α::T = 1.0, rng::AbstractRNG = Random.default_rng()) where T<:AbstractFloat`
```

Create a `DegenerateMvNormal` distribution object, `d`, from a parameter vector, `p`, and a
standard deviation matrix (obtained from SVD), `σ`.

Generate a draw from the mixture distribution of:
1. A `DegenerateMvNormal` centered at θ_old with the standard deviation matrix `σ`, scaled by `cc^2` and with mixture proportion `α`.
2. A `DegenerateMvNormal` centered at the same mean, but with a standard deviation matrix of the diagonal entries of `σ` scaled by `cc^2` with mixture proportion `(1 - α)/2`.
3. A `DegenerateMvNormal`  with the same standard deviation matrix `σ` but centered at the new proposed mean, `θ_prop`, scaled by `cc^2`, and with mixture proportion `(1 - α)/2`.

If no `θ_prop` is given, but an `α` is specified, then the mixture will consist of `α` of
the standard distribution and `(1 - α)` of the diagonalized distribution.

### Arguments
- `θ_old::Vector{T}`: The mean of the desired distribution
- `σ::Matrix{T}`: The standard deviation matrix of the desired distribution

### Keyword Arguments
- `cc::T`: The standard deviation matrix scaling factor
- `α::T`: The mixing proportion
- `θ_prop::Vector{T}`: The proposed parameter vector to be used as part of the mixture distribution, set by default to be the weighted mean of the particles, prior to mutation.
- `rng::AbstractRNG`: The random number generator to draw from (default: the global RNG)

### Outputs
- `θ_new::Vector{T}`: The draw from the mixture distribution to be used as the MH proposed step
"""
function mvnormal_mixture_draw(θ_old::Vector{T}, d_prop::Distribution;
                               c::T = 1.0, α::T = 1.0,
                               rng::AbstractRNG = Random.default_rng()) where T<:AbstractFloat
    @assert 0 <= α <= 1
    # Use get_cov (defined below) rather than the raw `.Σ` field: for a DegenerateMvNormal the
    # covariance lives in `.σ` (and its 4-arg constructor leaves `.Σ` unset), so `.Σ` here is
    # dimension-inconsistent with `.μ` (this is what broke DSGE's MH). get_cov handles both:
    # MvNormal → Σ.mat, DegenerateMvNormal → σ.
    Σ = get_cov(d_prop)
    # PD guard: MvNormal's PDMat does a strict Cholesky, but a DegenerateMvNormal proposal
    # (DSGE's MH feeds the hessian-inverse) can be only PSD / marginally non-PD on 1.12's
    # stricter LAPACK. Floor the eigenvalues once. isposdef → no-op for the SMC path (Σ from
    # the already-floored R_fr), so this is behavior-preserving there. Mirrors the R_fr fix.
    if !isposdef(Σ)
        F      = eigen(Symmetric(Σ))
        λfloor = max(maximum(F.values) * 1e-10, eps(eltype(Σ)))
        Σ      = F.vectors * Diagonal(max.(F.values, λfloor)) * F.vectors'
        Σ      = (Σ + Σ') / 2.
    end
    d_bar = MvNormal(d_prop.μ, c^2 * Σ)

    # Create mixture distribution conditional on the previous parameter value, θ_old
    d_old      = MvNormal(θ_old, c^2 * Σ)
    d_diag_old = MvNormal(θ_old, Diagonal(diag(c^2 * Σ)))
    d_mix_old  = MixtureModel(MvNormal[d_old, d_diag_old, d_bar], [α, (1 - α)/2, (1 - α)/2])

    θ_new = rand(rng, d_mix_old)

    return θ_new
end

get_cov(d::MvNormal)::Matrix = d.Σ.mat
get_cov(d::DegenerateMvNormal)::Matrix = d.σ

"""
```
compute_proposal_densities(para_draw::Vector{T}, para_subset::Vector{T},
                           d_subset::Distribution;
                           α::T = 1.0, c::T = 1.0, catch_near_zeros::Bool = false) where {T<:AbstractFloat}
```
Called in Metropolis-Hastings mutation step. After you have generated proposal draw
ϑ_b from the mixture distrubtion, computes the density of the proposal distribution
for computation of acceptance probability.

### Inputs
- `para_draw::Vector{T}`: ϑ_b
- `para_subset::Vector{T}`: θ^i_{n,b,m-1}
- `d_subset::Distribution`: MvNormal(θ*_b, Σ*_b)

### Optional Inputs
- `α::T`
- `c::T`

### Outputs
- `q0::T`: q(ϑ_b | θ^i_{n,b,m-1}, θ^i_{n,-b,m}, θ*_b, Σ*_b)
- `q1::T`: q(θ^i_{n,b,m-1} | ϑ_b, θ^i_{n,b,m-1}, θ^i_{n,-b,m}, θ*_b, Σ*_b)
"""
function compute_proposal_densities(para_draw::Vector{T}, para_subset::Vector{T},
                                    d_subset::Distribution;
                                    α::T = 1.0, c::T = 1.0,
                                    catch_near_zeros::Bool = false,
                                    tol::Float64 = 1e-6) where {T<:AbstractFloat}
    d_Σ = get_cov(d_subset)

    #Notes for myself:
    #Inner most call: Degenerate (Cov might not be full rank) MVN dist with mean para_draw.
    #Then, calc log-likelihood of the draw para_subset from this dist
    #q0(1) is α (1, in our case) * exp(log likelihood of drawing para_subset (para_draw) from this DMVN dist)
    q0 = α * exp(logpdf(DegenerateMvNormal(para_draw,   c^2 * d_Σ, stdev = false), para_subset))
    q1 = α * exp(logpdf(DegenerateMvNormal(para_subset, c^2 * d_Σ, stdev = false), para_draw))

    ind_pdf = 1.0

    if catch_near_zeros
        # If approximately near zero and negative, assume that the entries are actually supposed to be zero
        near_zero_inds = findall(-tol .<= d_Σ .< 0.)
        d_Σ[near_zero_inds] .= 0.
    end
    for i = 1:length(para_subset)
        Σ_ii    = c * sqrt(d_Σ[i,i])  # the diagonal component's sd, as drawn in mutation
        zstat   = (para_subset[i] - para_draw[i]) / Σ_ii
        ind_pdf = ind_pdf / (Σ_ii * sqrt(2.0 * π)) * exp(-0.5 * zstat^2)
    end

    q0 += (1.0-α)/2.0 * ind_pdf
    q1 += (1.0-α)/2.0 * ind_pdf

    q0 += (1.0-α)/2.0 * exp(logpdf(DegenerateMvNormal(d_subset.μ, c^2 * d_Σ, stdev = false), para_subset))
    q1 += (1.0-α)/2.0 * exp(logpdf(DegenerateMvNormal(d_subset.μ, c^2 * d_Σ, stdev = false), para_draw))

    q0 = log(q0)
    q1 = log(q1)


    if (q0 == Inf && q1 == Inf)
        q0 = 0.0
    end
    return q0, q1
end

"""
```
function `compute_ESS(loglh::Vector{T}, current_weights::Vector{T}, ϕ_n::T, ϕ_n1::T;
                     old_loglh::Vector{T} = zeros(length(loglh))) where {T<:AbstractFloat}`
```
Compute ESS given log likelihood, current weights, ϕ_n, ϕ_{n-1}, and old log likelihood.
"""
function bridge_log_factor(old_loglh::T, prior_weight::T, log_prob_old_data::T) where T<:AbstractFloat
    0.0 <= prior_weight <= 1.0 || throw(ArgumentError("prior_weight must be in [0, 1]"))
    log_prior = prior_weight == 0.0 ? -Inf : log(prior_weight)
    log_posterior = prior_weight == 1.0 ? -Inf :
        log1p(-prior_weight) + old_loglh - log_prob_old_data
    return _bridge_logaddexp(log_prior, log_posterior)
end

function _bridge_logaddexp(a::T, b::T) where T<:AbstractFloat
    a == -Inf && return b
    b == -Inf && return a
    (a == Inf || b == Inf) && return Inf
    m = max(a, b)
    return m + log(exp(a - m) + exp(b - m))
end

function bridge_log_factor(old_loglh::Vector{T}, prior_weight::T,
                            log_prob_old_data::T) where T<:AbstractFloat
    return bridge_log_factor.(old_loglh, prior_weight, log_prob_old_data)
end

function bridge_incremental_weights(loglh::Vector{T}, old_loglh::Vector{T},
                                    ϕ_n::T, ϕ_n1::T, prior_weight::T,
                                    log_prob_old_data::T) where T<:AbstractFloat
    old_bridge = bridge_log_factor(old_loglh, prior_weight, log_prob_old_data)
    Δϕ = ϕ_n - ϕ_n1
    # At the left endpoint the incremental factor is one, including for particles
    # whose new-data likelihood is -Inf. For a positive step those particles have
    # zero weight. In particular, never evaluate 0 * -Inf in the ESS root solver.
    Δϕ == zero(T) && return ones(T, length(loglh))
    inc_weights = exp.((ϕ_n1 - ϕ_n) .* old_bridge + Δϕ .* loglh)
    if Δϕ > zero(T)
        inc_weights[loglh .== -Inf] .= zero(T)
    end
    return inc_weights
end

function compute_ESS(loglh::Vector{T}, current_weights::Vector{T}, ϕ_n::T, ϕ_n1::T;
                     old_loglh::Vector{T} = zeros(length(loglh)),
                     tempered_update_prior_weight::T = zero(T),
                     log_prob_old_data::T = zero(T)) where T<:AbstractFloat
    N            = length(loglh)
    inc_weights  = bridge_incremental_weights(loglh, old_loglh, ϕ_n, ϕ_n1,
                                              tempered_update_prior_weight, log_prob_old_data)
    new_weights  = current_weights .* inc_weights
    norm_weights = N * new_weights / sum(new_weights) # Normalize to N
    ESS          = N^2 / sum(norm_weights .^ 2)       # Transform back for ESS

    if isnan(ESS)
        old_bridge = bridge_log_factor(old_loglh, tempered_update_prior_weight,
                                       log_prob_old_data)
        println("NAN Information:")
        println("N: $(N)")
        println("ϕ diffs: $(ϕ_n1 - ϕ_n)")
        println("ϕ diffs loglh min: $(minimum((ϕ_n1 - ϕ_n) .* old_bridge + (ϕ_n - ϕ_n1) .* loglh))")
        println("ϕ diffs loglh max: $(maximum((ϕ_n1 - ϕ_n) .* old_bridge + (ϕ_n - ϕ_n1) .* loglh))")
        println("max loglh: $(maximum(loglh))")
        println("min loglh: $(minimum(loglh))")
        println("new weights sum: $(sum(new_weights))")
        println("norm weights sum: $(sum(norm_weights))")
    end

    return ESS
end

function generate_param_blocks(n_params::Int64, n_blocks::Int64;
                               rng::AbstractRNG = Random.default_rng())
    n_params >= 0 || throw(ArgumentError("n_params must be nonnegative"))
    n_blocks > 0 || throw(ArgumentError("n_blocks must be positive"))
    n_params == 0 && return Vector{Vector{Int64}}()
    n_blocks = min(n_blocks, n_params)
    if n_blocks == 1
        return [collect(1:n_params)]
    end

    rand_inds = shuffle(rng, 1:n_params)

    subset_length     = cld(n_params, n_blocks) # ceiling division
    last_block_length = n_params - subset_length*(n_blocks - 1)

    blocks_free = Vector{Vector{Int64}}(undef, n_blocks)
    if last_block_length <= 0
        # When the requested number of blocks is large, the ceil-sized prefix
        # blocks would consume all indices before the final block. Spread the
        # remainder across the first blocks instead.
        block_size, remainder = divrem(n_params, n_blocks)
        start_ind = 1
        for i in 1:n_blocks
            block_length = block_size + (i <= remainder ? 1 : 0)
            blocks_free[i] = rand_inds[start_ind:(start_ind + block_length - 1)]
            start_ind += block_length
        end
    else
        for i in 1:n_blocks
            if i < n_blocks
                blocks_free[i] = rand_inds[((i-1)*subset_length + 1):(i*subset_length)]
            else
                # To account for the fact that the last block may be smaller than the others
                blocks_free[i] = rand_inds[end-last_block_length+1:end]
            end
        end
    end
    blocks_free = [sort(p_block) for p_block in blocks_free]
    return blocks_free
end

"""
```
`generate_free_blocks(n_free_para::Int64, n_blocks::Int64)`
```

Return a Vector{Vector{Int64}} where each internal Vector{Int64} contains a subset of the range
1:n_free_para of randomly permuted indices. This is used to index out random blocks of free
parameters from the covariance matrix for the mutation step.
"""
function generate_free_blocks(n_free_para::Int64, n_blocks::Int64;
                              rng::AbstractRNG = Random.default_rng())
    n_free_para >= 0 || throw(ArgumentError("n_free_para must be nonnegative"))
    n_blocks > 0 || throw(ArgumentError("n_blocks must be positive"))
    n_free_para == 0 && return Vector{Vector{Int64}}()

    # More blocks than parameters cannot form nonempty blocks. Capping the
    # count produces a valid partition into singleton blocks.
    n_blocks = min(n_blocks, n_free_para)
    rand_inds = shuffle(rng, 1:n_free_para)

    subset_length     = cld(n_free_para, n_blocks) # ceiling division
    last_block_length = n_free_para - subset_length*(n_blocks - 1)

    blocks_free = Vector{Vector{Int64}}(undef, n_blocks)
    if last_block_length <= 0
        block_size, remainder = divrem(n_free_para, n_blocks)
        start_ind = 1
        for i in 1:n_blocks
            block_length = block_size + (i <= remainder ? 1 : 0)
            blocks_free[i] = rand_inds[start_ind:(start_ind + block_length - 1)]
            start_ind += block_length
        end
    else
        for i in 1:n_blocks
            if i < n_blocks
                blocks_free[i] = rand_inds[((i-1)*subset_length + 1):(i*subset_length)]
            else
                # To account for the fact that the last block may be smaller than the others
                blocks_free[i] = rand_inds[end-last_block_length+1:end]
            end
        end
    end
    return blocks_free
end

"""
```
resolve_param_blocks(param_blocks, para_symbols, free_para_inds)
```
Turn user-specified parameter blocks (`smc`'s `param_blocks`) into blocks of free-parameter
indices (∈ `1:n_free_para`, the ordering of `blocks_free`). Each block lists parameters by
name (`Symbol` or `String`, as in `para_symbols`, so an extra regime is `Symbol(key, "_reg2")`)
or by index into the full parameter vector (`1:n_para`, the columns of `cloud.particles`).
Every listed parameter must be free and listed at most once. Returns `(fixed, rest)`: the
blocks, each sorted, and the sorted free indices that no block lists.
"""
function resolve_param_blocks(param_blocks::AbstractVector, para_symbols::AbstractVector{Symbol},
                              free_para_inds::Vector{Int64})
    free_pos = Dict(ind => k for (k, ind) in enumerate(free_para_inds))
    listed   = Set{Int64}()
    fixed    = Vector{Vector{Int64}}()
    for (b, block) in enumerate(param_blocks)
        isempty(block) && throw(ArgumentError("param_blocks[$b] is empty"))
        free_block = Int64[]
        for p in block
            ind = if p isa Symbol || p isa AbstractString
                k = findfirst(==(Symbol(p)), para_symbols)
                k === nothing && throw(ArgumentError("param_blocks: unknown parameter $p"))
                k
            elseif p isa Integer
                1 <= p <= length(para_symbols) ||
                    throw(ArgumentError("param_blocks: index $p is outside 1:$(length(para_symbols))"))
                Int64(p)
            else
                throw(ArgumentError("param_blocks entries must be parameter names or indices, got $(repr(p))"))
            end
            haskey(free_pos, ind) ||
                throw(ArgumentError("param_blocks: parameter $(para_symbols[ind]) is fixed"))
            free_pos[ind] in listed &&
                throw(ArgumentError("param_blocks: parameter $(para_symbols[ind]) is listed more than once"))
            push!(listed, free_pos[ind])
            push!(free_block, free_pos[ind])
        end
        push!(fixed, sort(free_block))
    end
    rest = [k for k in 1:length(free_para_inds) if !(k in listed)]
    return fixed, rest
end

"""
```
resolve_initial_c_blocks(initial_c_blocks, block_labels, blockwise_c)
```
The starting scale of each block group (`smc`'s `initial_c_blocks`), in the order of
`block_labels`. `initial_c_blocks` is a `Dict` from block label (`String` or `Symbol`) to scale
with exactly one entry per group, or a vector with one scale per group in group order. Requires
`blockwise_c`; every scale must be finite and positive.
"""
function resolve_initial_c_blocks(initial_c_blocks::Union{AbstractVector{<:Real}, AbstractDict},
                                  block_labels::Vector{String}, blockwise_c::Bool)
    blockwise_c || throw(ArgumentError("initial_c_blocks needs blockwise_c = true"))
    n_groups = length(block_labels)
    scales = if initial_c_blocks isa AbstractDict
        given = Dict{String, Any}()
        for (k, v) in initial_c_blocks
            (k isa Symbol || k isa AbstractString) ||
                throw(ArgumentError("initial_c_blocks keys must be block labels, got $(repr(k))"))
            string(k) in block_labels ||
                throw(ArgumentError("initial_c_blocks: unknown block label $(repr(string(k))); " *
                                    "the block groups are $block_labels"))
            haskey(given, string(k)) &&
                throw(ArgumentError("initial_c_blocks gives block $(repr(string(k))) twice"))
            given[string(k)] = v
        end
        missing_labels = setdiff(block_labels, keys(given))
        isempty(missing_labels) ||
            throw(ArgumentError("initial_c_blocks has no scale for block group(s) $missing_labels"))
        [given[l] for l in block_labels]
    else
        length(initial_c_blocks) == n_groups ||
            throw(ArgumentError("initial_c_blocks has $(length(initial_c_blocks)) scales for " *
                                "$n_groups block groups $block_labels"))
        collect(initial_c_blocks)
    end
    all(x -> x isa Real && isfinite(x) && x > 0, scales) ||
        throw(ArgumentError("initial_c_blocks must be finite and positive: $initial_c_blocks"))
    return Vector{Float64}(scales)
end

"""
```
generate_stage_blocks(fixed_blocks, rest, n_free_para, n_blocks; rng)
```
The mutation blocks of one stage (free-parameter indices) and, per block, its group: the
user-specified `fixed_blocks` are groups `1:K`, in the order given, and come first; the
remaining free parameters `rest` are split at random into `n_blocks` (sorted) blocks by
`generate_free_blocks` (redrawn every stage), which all belong to group `K + 1`.

With no fixed blocks and `rest == 1:n_free_para` this is
`generate_free_blocks(n_free_para, n_blocks; rng = rng)`, a single group, and draws the same
blocks from `rng`. With no fixed blocks and a shorter `rest` (`smc`'s `frozen_params` left out)
only `rest` is split, still as one group.
"""
function generate_stage_blocks(fixed_blocks::Vector{Vector{Int64}}, rest::Vector{Int64},
                               n_free_para::Int64, n_blocks::Int64;
                               rng::AbstractRNG = Random.default_rng())
    if isempty(fixed_blocks) && rest == 1:n_free_para
        blocks_free = generate_free_blocks(n_free_para, n_blocks; rng = rng)
        return blocks_free, ones(Int64, length(blocks_free))
    end
    #= Old (acdadae): without fixed blocks `rest` was ignored, so frozen_params without
       param_blocks still had every free parameter proposed
    if isempty(fixed_blocks)
        blocks_free = generate_free_blocks(n_free_para, n_blocks; rng = rng)
        return blocks_free, ones(Int64, length(blocks_free))
    end
    =#
    rest_blocks = [sort(rest[b]) for b in generate_free_blocks(length(rest), n_blocks; rng = rng)]
    K = length(fixed_blocks)
    return vcat(fixed_blocks, rest_blocks), vcat(collect(1:K), fill(K + 1, length(rest_blocks)))
end

"""
```
group_acceptance(n_accepted, blocks_free, block_group, n_groups, n_trials)
```
Acceptance rate per block group: the accepted proposals of the group's blocks, each weighted
by its number of parameters as in the particle's overall rate, divided by the `n_trials`
(particles × MH steps) proposals per block.
"""
function group_acceptance(n_accepted::AbstractVector, blocks_free::Vector{Vector{Int64}},
                          block_group::Vector{Int64}, n_groups::Int, n_trials::Int)
    accepted = zeros(n_groups)
    n_in     = zeros(n_groups)
    for (b, g) in enumerate(block_group)
        accepted[g] += length(blocks_free[b]) * n_accepted[b]
        n_in[g]     += length(blocks_free[b])
    end
    return accepted ./ (n_trials .* n_in)
end

"""
```
update_c(c, accept, target)
```
Adaptive mutation scale (Herbst and Schorfheide 2014): `c` times a factor between 0.95 and 1.05
that rises with the acceptance rate's gap to `target` (and is 1 at `accept == target`).
"""
update_c(c::T, accept::Real, target::Real) where {T<:AbstractFloat} =
    c * (0.95 + 0.10 * exp(16.0 * (accept - target)) / (1.0 + exp(16.0 * (accept - target))))

"""
```
`generate_all_blocks(blocks_free::Vector{Vector{Int64}}, free_para_inds::Vector{Int64})`
```

Return a Vector{Vector{Int64}} where each internal Vector{Int64} contains indices
corresponding to those in `blocks_free` but mapping to `1:n_para` (as opposed to
`1:n_free_para`). These blocks are used to reconstruct the particle vector by
inserting the mutated free parameters into the size `n_para,` particle vector,
which also contains fixed parameters.
"""
function generate_all_blocks(blocks_free::Vector{Vector{Int64}}, free_para_inds::Vector{Int64})
    n_free_para = length(free_para_inds)
    ind_mappings = Dict{Int64, Int64}()

    for (k, v) in zip(1:n_free_para, free_para_inds)
        ind_mappings[k] = v
    end

    blocks_all = similar(blocks_free)
    for (i, block) in enumerate(blocks_free)
        blocks_all[i] = similar(block)
        for (j, b) in enumerate(block)
            blocks_all[i][j] = ind_mappings[b]
        end
    end
    return blocks_all
end

"""
```
check_nan_ess(cloud::Cloud, stage::Int64, incremental_weights::Vector{T},
              normalized_weights::Vector{T}, savepath::String, debug_assertion::Bool) where {T <: AbstractFloat}
```
checks whether the calculated ESS is a `NaN` and determines what error output we should give in the
assertion error.
"""
function check_nan_ess(cloud::Cloud, stage::Int64, incremental_weights::Vector{T},
                       normalized_weights::Vector{T}, savepath::String, debug_assertion::Bool) where {T <: AbstractFloat}
    if isnan(cloud.ESS[stage])
        inf_loglh = any(x -> isinf(x), incremental_weights)
        nan_loglh = any(x -> isnan(x), incremental_weights)
        zero_norm_wts = sum(normalized_weights .^2) <= eps()
        nan_norm_wts = isnan(sum(normalized_weights .^2))
        assert_str = "No particles have non-zero weight."
        if inf_loglh
            assert_str *= " Some particles have approximately infinite log-likelihoods."
        end
        if nan_loglh
            assert_str *= " Some particles have approximately NaN log-likelihoods."
        end
        if zero_norm_wts
            assert_str *= " The squared sum of the normalized weights is at machine-error."
        end
        if nan_norm_wts
            assert_str *= " The squared sum of the normalized weights is returning a NaN."
            if nan_norm_wts && any(x -> isnan(x), normalized_weights)
                assert_str *= " Part of the reason is that one of the normalized weights is a NaN"
            end
        end
        if debug_assertion
            jldopen(replace(savepath, ".jld2" => "_debug_assertion.jld2"), true, true, true, IOStream) do file
                write(file, "incremental_weights", incremental_weights)
                write(file, "normalized_weights", normalized_weights)
                write(file, "cloud", cloud)
            end
        end

        @assert false assert_str
    end

    nothing
end


function get_least_upper_bound(loglh::Vector{T}, W::Vector{T}, ϕ_init::T, ϕ_init_prop::T, ESS_bar;
                               old_loglh::Vector{T} = zeros(length(loglh)),
                               tempered_update_prior_weight::T = zero(T),
                               log_prob_old_data::T = zero(T),
                               Φ_lb = ϕ_init,
                               Φ_ub = ϕ_init_prop,
                               ESS = NaN,
                               ESS_prev = 0,
                               Φ_target = 0,
                               tol = 1e-10) where {T<:AbstractFloat}

    # Find valid and negative upper bound til tolerance
    if !isnan(ESS) && ESS_prev - ESS < tol && ESS - ESS_bar < 0
        return Φ_target
    end

    # Get mid-point
    new_ϕ_prop = (Φ_lb + Φ_ub) / 2

    # Evaluate midpoint
    ESS_new = compute_ESS(loglh, W, new_ϕ_prop, ϕ_init, old_loglh = old_loglh,
                          tempered_update_prior_weight = tempered_update_prior_weight,
                          log_prob_old_data = log_prob_old_data)

    # Recursively define mid-point as either lower bound (not NaN) or upper bound (NaN) of search space
    if isnan(ESS_new)
        upper_bound = get_least_upper_bound(loglh, W, ϕ_init, ϕ_init_prop, ESS_bar,
        old_loglh = old_loglh, tempered_update_prior_weight = tempered_update_prior_weight,
        log_prob_old_data = log_prob_old_data, Φ_lb = Φ_lb, Φ_ub = new_ϕ_prop,
        ESS = ESS_new, ESS_prev = ESS, Φ_target = new_ϕ_prop)
    else
        upper_bound = get_least_upper_bound(loglh, W, ϕ_init, ϕ_init_prop, ESS_bar,
        old_loglh = old_loglh, tempered_update_prior_weight = tempered_update_prior_weight,
        log_prob_old_data = log_prob_old_data, Φ_lb = new_ϕ_prop, Φ_ub = Φ_ub,
        ESS = ESS_new, ESS_prev = ESS, Φ_target = new_ϕ_prop)
    end
end
