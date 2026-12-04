function mutation_block_proposal(μ::Vector{S}, Σ::Matrix{S}, block::Vector{Int},
                                 c::S, α::S) where {S<:AbstractFloat}
    @assert 0 <= α <= 1
    # The covariance and its factorizations remain fixed across MH steps.
    subset = MvNormal(μ[block], Σ[block, block])
    scaled_draw = c^2 * subset.Σ
    bar = MvNormal(subset.μ, scaled_draw)
    diagonal = MvNormal(subset.μ, Diagonal(diag(scaled_draw)))

    # Match compute_proposal_densities, which passes a covariance matrix
    # to DegenerateMvNormal with stdev = false.
    density_cov = c^2 * get_cov(subset)
    singular_values = svd(density_cov).S
    positive = findall(x -> x > 0.0, singular_values)
    normalizer = length(positive) * Distributions.log2π +
                 sum(log.(singular_values[positive]))
    inverse = inv(density_cov[positive, positive])

    return (full_cov = bar.Σ, diagonal_cov = diagonal.Σ, bar = bar,
            weights = [α, (1 - α) / 2, (1 - α) / 2],
            # The diagonal component is drawn with covariance c²·diag(Σ), so its density uses c·√Σᵢᵢ
            diagonal_stdev = c .* sqrt.(diag(get_cov(subset))),
            density_indices = positive, density_normalizer = normalizer,
            density_inverse = inverse)
end

function draw_mutation_proposal(θ_old::Vector{S}, proposal) where {S<:AbstractFloat}
    full_old = MvNormal(θ_old, proposal.full_cov)
    diagonal_old = MvNormal(θ_old, proposal.diagonal_cov)
    mixture = MixtureModel(MvNormal[full_old, diagonal_old, proposal.bar], proposal.weights)
    return rand(mixture)
end

function mutation_normal_logpdf(x::Vector{S}, μ::Vector{S}, proposal) where {S<:AbstractFloat}
    positive = proposal.density_indices
    difference = x[positive] .- μ[positive]
    return -(proposal.density_normalizer +
             (difference' * proposal.density_inverse * difference)) / 2.0
end

function mutation_proposal_densities(θ_new::Vector{S}, θ_old::Vector{S},
                                     proposal, α::S) where {S<:AbstractFloat}
    q0 = α * exp(mutation_normal_logpdf(θ_old, θ_new, proposal))
    q1 = α * exp(mutation_normal_logpdf(θ_new, θ_old, proposal))
    diagonal = one(S)
    for i in eachindex(θ_old)
        σ = proposal.diagonal_stdev[i]
        z = (θ_old[i] - θ_new[i]) / σ
        diagonal = diagonal / (σ * sqrt(2.0 * π)) * exp(-0.5 * z^2)
    end
    q0 += (1.0 - α) / 2.0 * diagonal
    q1 += (1.0 - α) / 2.0 * diagonal
    q0 += (1.0 - α) / 2.0 * exp(mutation_normal_logpdf(θ_old, proposal.bar.μ, proposal))
    q1 += (1.0 - α) / 2.0 * exp(mutation_normal_logpdf(θ_new, proposal.bar.μ, proposal))
    q0, q1 = log(q0), log(q1)
    if q0 == Inf && q1 == Inf
        q0 = zero(S)
    end
    return q0, q1
end
# Log likelihood, log prior and old-data log likelihood of a proposed parameter vector (all
# -Inf if it is out of bounds or the likelihood cannot be evaluated). Shared by the block
# proposals and the ridge move.
function evaluate_mh_proposal(loglikelihood::Function, parameters::ParameterVector{U},
                              data::Matrix{S}, para_new::Vector{S},
                              old_data::AbstractMatrix{S}, old_loglikelihood::Function,
                              tempered_update_prior_weight::S,
                              toggle::Bool) where {S<:AbstractFloat, U<:Number}
    prior_new = like_new = like_old_data = -Inf
    try
        update!(parameters, para_new)
        prior_new = prior(parameters)
        like_new  = loglikelihood(parameters, data)
        if toggle
            toggle_regime!(parameters, 1)
        end
        if like_new == -Inf
            prior_new = like_old_data = -Inf
        end


        if isempty(old_data) || tempered_update_prior_weight == 1.0
            like_old_data = 0.
        elseif old_loglikelihood === loglikelihood
            like_old_data = old_loglikelihood(parameters, old_data)
        else
            like_old_data = old_loglikelihood(parameters, old_data; new_model_params = true)
        end
        if toggle && isempty(old_data)
            toggle_regime!(parameters, 1)
        end

    catch err
        if isa(err, ParamBoundsError) || isa(err, LinearAlgebra.LAPACKException) ||
           isa(err, PosDefException)  || isa(err, SingularException)             ||
           isa(err, DomainError)
            prior_new = like_new = like_old_data = -Inf
        else
            throw(err)
        end
    end
    return prior_new, like_new, like_old_data
end

# The MH acceptance probability (before min(1, ⋅)) of moving from (like_init, prior_init,
# like_prev) to the proposal, with q0 - q1 the log proposal density ratio (0 for a symmetric
# proposal such as the ridge move).
function mh_acceptance_ratio(ϕ_n::S, like_new::S, like_init::S, prior_new::S, prior_init::S,
                             like_old_data::S, like_prev::S, q0::S, q1::S,
                             tempered_update_prior_weight::S,
                             log_prob_old_data::S) where {S<:AbstractFloat}
    bridge_new = bridge_log_factor(like_old_data, tempered_update_prior_weight,
                                   log_prob_old_data)
    bridge_old = bridge_log_factor(like_prev, tempered_update_prior_weight,
                                   log_prob_old_data)
    # B3: at ϕ_n = 1 the target has no old-data term. Skip it, since (1 - ϕ_n) * (bridge_new -
    # bridge_old) is 0 * -Inf = NaN when the proposal's old likelihood is -Inf, and a NaN η
    # always rejects. For ϕ_n < 1 the expression is unchanged.
    bridge_term = ϕ_n == 1.0 ? 0.0 : (1 - ϕ_n) * (bridge_new - bridge_old)
    return exp(ϕ_n * (like_new - like_init) + bridge_term +
               (prior_new - prior_init) + (q0 - q1))
    #= Old: NaN at ϕ_n = 1 when like_old_data = -Inf
    η = exp(ϕ_n * (like_new - like_init) + (1 - ϕ_n) * (bridge_new - bridge_old) +
            (prior_new - prior_init) + (q0 - q1))
    =#
end

"""
```
mutation(loglikelihood::Function, parameters::ParameterVector{U},
         data::Matrix{S}, p::Vector{S}, d_μ::Vector{S}, d_Σ::Matrix{S},
         n_free_para::Int,
         blocks_free::Vector{Vector{Int}}, blocks_all::Vector{Vector{Int}},
         ϕ_n::S; c::Union{S, Vector{S}} = 1., α::S = 1., n_mh_steps::Int = 1,
         old_data::AbstractMatrix{S} = Matrix{S}(undef, size(data, 1), 0),
         old_loglikelihood::Function = loglikelihood,
         tempered_update_prior_weight::S = 0., log_prob_old_data::S = 0.,
         regime_switching::Bool = false, toggle::Bool = true,
         n_failed::Union{Nothing, Base.RefValue{Int}} = nothing,
         n_accepted::Union{Nothing, Vector{Int}} = nothing,
         ridge::Union{Nothing, NamedTuple} = nothing,
         ridge_counts::Union{Nothing, Vector{Int}} = nothing) where {S<:AbstractFloat, U<:Number}
```

Execute one proposed move of the Metropolis-Hastings algorithm for a given parameter

### Arguments:
- `loglikelihood::Function`: Likelihood function of model being estimated.
- `parameters::ParameterVector{U}`: Model parameter vector, which stores parameter
    values, prior dists, and bounds
- `data::Matrix{Float64}`: Matrix of data
- `p::Vector{Float64}`: Initial particle value
- `d_μ::Vector{Float64}`: The weighted mean of the particles (the proposal mean)
- `d_Σ::Matrix{Float64}`: The weighted variance/covariance matrix of the particles
    (the proposal covariance)
- `n_free_para::Int`: Number of free (non-fixed) parameters the blocks move: the acceptance
    rate divides by it (smc passes the free parameters less its `frozen_params`)
- `blocks_free::Vector{Vector{Int64}}`: A vector of index blocks, where the indices
    in each block corresponds to the ordering of free parameters only (e.g. all the
    indices will be ∈ 1:n_free_parameters)
- `blocks_all::Vector{Vector{Int64}}`: A vector of index blocks, where the indices in
    each block corresponds to the ordering of all parameters (e.g. all the indices will
    be in ∈ 1:n_para, free and fixed)
- `ϕ_n::Float64`: The current tempering factor

### Keyword Arguments:
- `c::Union{Float64, Vector{Float64}}`: The scaling parameter for the proposed covariance matrix.
    A vector gives one scale per block (`c[b]` for `blocks_free[b]`), as used by `smc`'s
    `blockwise_c`.
- `α::Float64`: The mixing proportion
- `n_mh_steps::Int`: Number of Metropolis Hastings steps to attempt
- `old_data::Matrix{Float64}`: The matrix of old data to be used in calculating the
    old_loglh, old_logprior in time tempering
- `tempered_update_prior_weight::Float64`: Prior share in the old posterior/prior bridge.
- `log_prob_old_data::Float64`: Log marginal likelihood used to normalize the old posterior.
- `old_loglikelihood::Function = loglikelihood`: the old log-likelihood function when running
    a time tempered estimation. This function should be able to evaluate the log-likelihood
    of `old_data` given the current `parameters`, which may be nontrivial if the current
    `parameters` include additional parameters relative to the old estimation.
    By default, we assume the log-likelihood function has not changed
    and therefore coincides with the current one, so that the log-likelihood of `old_data`
    can be computed as `loglikelihood(parameters, old_data)`
- `regime_switching::Bool`: Set to true if there are regime-switching parameters.
    Otherwise, not all the values of the regimes will be used or saved.
- `toggle::Bool = true`: Flag for resetting the fields of parameter values to regime 1 anytime
    the loglikelihood is computed. The regime-switching version of SMC assumes at various points
    that this resetting occurs. If speed is important, then ensure that the fields of parameters
    take their regime 1 values at the end of the loglikelihood computation and set `toggle = false`.
- `n_failed::Union{Nothing, Base.RefValue{Int}} = nothing`: if given, incremented once for every
    proposal whose log-likelihood is -Inf or cannot be evaluated.
- `n_accepted::Union{Nothing, Vector{Int}} = nothing`: if given (one entry per block),
    `n_accepted[b]` is incremented once for every accepted proposal of block `b`.
- `ridge::Union{Nothing, NamedTuple} = nothing`: opt-in ridge move, a NamedTuple
    `(direction, step, prob)`. After each MH step's block sweep, with probability `prob` the
    particle proposes θ* = θ + `step` ⋅ ξ ⋅ `direction`, ξ ~ N(0, 1), over the full parameter
    vector (`direction` has one entry per parameter, zero for fixed ones), and accepts it with
    π_ϕ(θ*)/π_ϕ(θ): the proposal is symmetric because `direction` and `step` are the same for
    every particle and state within the stage. `nothing` (the default) draws no extra random
    numbers, so the mutation is then exactly the block sampler.
- `ridge_counts::Union{Nothing, Vector{Int}} = nothing`: if given, `[tried, accepted]` ridge moves.

### Outputs:
- `p::Vector{Float64}`: An updated particle containing updated parameter values,
    log-likelihood, prior, and acceptance indicator.

"""
function mutation(loglikelihood::Function, parameters::ParameterVector{U},
                  data::Matrix{S}, p::Vector{S}, d_μ::Vector{S}, d_Σ::Matrix{S},
                  n_free_para::Int,
                  blocks_free::Vector{Vector{Int}}, blocks_all::Vector{Vector{Int}},
                  ϕ_n::S; c::Union{S, Vector{S}} = 1., α::S = 1., n_mh_steps::Int = 1,
                  old_data::AbstractMatrix{S} = Matrix{S}(undef, size(data, 1), 0),
                  old_loglikelihood::Function = loglikelihood,
                  tempered_update_prior_weight::S = 0., log_prob_old_data::S = 0.,
                  regime_switching::Bool = false,
                  toggle::Bool = true,
                  n_failed::Union{Nothing, Base.RefValue{Int}} = nothing,
                  n_accepted::Union{Nothing, Vector{Int}} = nothing,
                  ridge::Union{Nothing, NamedTuple} = nothing,
                  ridge_counts::Union{Nothing, Vector{Int}} = nothing) where {S<:AbstractFloat, U<:Number}

    0.0 <= tempered_update_prior_weight <= 1.0 ||
        throw(ArgumentError("tempered_update_prior_weight must be in [0, 1]"))
    c isa Vector && length(c) != length(blocks_free) &&
        throw(ArgumentError("c has $(length(c)) entries but there are $(length(blocks_free)) blocks"))
    n_accepted === nothing || length(n_accepted) == length(blocks_free) ||
        throw(ArgumentError("n_accepted needs one entry per block"))
    if ridge !== nothing
        0.0 <= ridge.prob <= 1.0 || throw(ArgumentError("ridge.prob must be in [0, 1]"))
        (ridge.step > 0 && isfinite(ridge.step)) || throw(ArgumentError("ridge.step must be finite and positive"))
        ridge_counts === nothing || length(ridge_counts) == 2 ||
            throw(ArgumentError("ridge_counts needs two entries (tried, accepted)"))
    end

    step_prob   = rand() # Draw initial step probability

    N         = length(p)
    para      = p[1:ind_para_end(N)]
    like      = p[ind_loglh(N)]
    logprior  = p[ind_logprior(N)]
    like_prev = p[ind_old_loglh(N)] # Likelihood evaluated at the old data (for time tempering)
    accept    = 0.0

    if ridge !== nothing
        length(ridge.direction) == length(para) ||
            throw(ArgumentError("ridge.direction has $(length(ridge.direction)) entries for $(length(para)) parameters"))
    end

    if n_mh_steps <= 0
        update_mutation!(p, para, like, logprior, like_prev, 0.0)
        return p
    end
    # A scalar c is shared by every block; a vector gives block b the scale c[b]
    block_proposals = [mutation_block_proposal(d_μ, d_Σ, block, c isa Vector ? c[b] : c, α)
                       for (b, (block, _)) in enumerate(zip(blocks_free, blocks_all))]

    for step in 1:n_mh_steps
        for (b, (block_a, proposal)) in enumerate(zip(blocks_all, block_proposals))

            # Only the proposal center changes between MH steps.
            para_subset = para[block_a]
            para_draw = draw_mutation_proposal(para_subset, proposal)
            q0, q1 = mutation_proposal_densities(para_draw, para_subset,
                                                 proposal, α)

            para_new          = deepcopy(para)
            para_new[block_a] = para_draw
            like_init, prior_init = like, logprior
            prior_new, like_new, like_old_data =
                evaluate_mh_proposal(loglikelihood, parameters, data, para_new, old_data,
                                     old_loglikelihood, tempered_update_prior_weight, toggle)

            if like_new == -Inf && n_failed !== nothing
                n_failed[] += 1
            end

            η = mh_acceptance_ratio(ϕ_n, like_new, like_init, prior_new, prior_init,
                                    like_old_data, like_prev, q0, q1,
                                    tempered_update_prior_weight, log_prob_old_data)

            if step_prob < η
                para      = para_new
                like      = like_new
                logprior  = prior_new
                like_prev = like_old_data
                accept   += length(block_a)
                if n_accepted !== nothing
                    n_accepted[b] += 1
                end
            end
            step_prob = rand() # Draw again for next step
        end

        # Ridge move (opt-in): with probability ridge.prob, a 1-D symmetric random walk along
        # the fixed direction e = ridge.direction, θ* = θ + ridge.step ⋅ ξ ⋅ e with ξ ~ N(0, 1).
        # e and the step are the same for every particle within the stage, so the proposal
        # density is symmetric and cancels: accept with π_ϕ(θ*)/π_ϕ(θ). No random numbers are
        # drawn without a ridge, so the block moves' stream is then unchanged.
        if ridge !== nothing && rand() < ridge.prob
            ξ = randn()
            para_new  = para .+ (ridge.step * ξ) .* ridge.direction
            like_init, prior_init = like, logprior
            prior_new, like_new, like_old_data =
                evaluate_mh_proposal(loglikelihood, parameters, data, para_new, old_data,
                                     old_loglikelihood, tempered_update_prior_weight, toggle)
            if like_new == -Inf && n_failed !== nothing
                n_failed[] += 1
            end
            η = mh_acceptance_ratio(ϕ_n, like_new, like_init, prior_new, prior_init,
                                    like_old_data, like_prev, zero(S), zero(S),
                                    tempered_update_prior_weight, log_prob_old_data)
            ridge_counts === nothing || (ridge_counts[1] += 1)
            if step_prob < η
                para      = para_new
                like      = like_new
                logprior  = prior_new
                like_prev = like_old_data
                ridge_counts === nothing || (ridge_counts[2] += 1)
            end
            step_prob = rand()
        end
    end

    # Acceptance per MH step, so the adaptation of c targets the same rate for any n_mh_steps
    # (the block proposals only: the ridge move has its own rate, ridge_counts)
    update_mutation!(p, para, like, logprior, like_prev, accept / (n_free_para * n_mh_steps))
    return p
end

# Backwards-compatible positional form. The previous tempering exponent does
# not affect the MH target; the current exponent fully determines it.
function mutation(loglikelihood::Function, parameters::ParameterVector{U},
                  data::Matrix{S}, p::Vector{S}, d_μ::Vector{S}, d_Σ::Matrix{S},
                  n_free_para::Int, blocks_free::Vector{Vector{Int}},
                  blocks_all::Vector{Vector{Int}}, ϕ_n::S, ::S; kwargs...) where {S<:AbstractFloat, U<:Number}
    return mutation(loglikelihood, parameters, data, p, d_μ, d_Σ, n_free_para,
                    blocks_free, blocks_all, ϕ_n; kwargs...)
end
