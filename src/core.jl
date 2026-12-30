# --- Core Framework Definitions ---

abstract type AbstractComponent end

"""
    EvaluationCache()

Holds shared intermediates for coupled-model residual evaluations across two
lifetimes:

- a *transient* scope, cleared before every `global_dynamics!` evaluation, for
  intermediates shared between components within one residual sweep, and
- a *persistent* scope, which survives across evaluations for the life of the
  owning cache, for allocation-heavy work that is invariant while the parameters
  are held fixed (e.g. geometry, mesh, and preallocated buffers reused across the
  iterations of one steady-state solve).

The `primal` flag records whether the current evaluation runs on real (`Float64`)
numbers. Persistent entries are only stored and reused while `primal` is true;
dual-number evaluations bypass the persistent scope so that a buffer allocated for
real numbers never receives a dual value (which would sever the derivative).
"""
mutable struct EvaluationCache
    values::Dict{Any, Any}
    persistent::Dict{Any, Any}
    primal::Bool
    signature::Any
end

EvaluationCache() = EvaluationCache(Dict{Any, Any}(), Dict{Any, Any}(), true, nothing)

"""
    reset!(cache::EvaluationCache; primal=true, signature=nothing)

Clear the transient scope and record whether the upcoming evaluation is primal.
The persistent scope is left intact unless `signature` differs from the one
recorded at its last primal population, in which case it is cleared first so that
entries invariant only at the previous parameters are recomputed. A `nothing`
signature never invalidates (single-design lifetimes rely on the owning cache
being short-lived instead).
"""
function reset!(cache::EvaluationCache; primal::Bool = true, signature = nothing)
    empty!(cache.values)
    cache.primal = primal
    if primal && signature !== nothing && !isequal(signature, cache.signature)
        empty!(cache.persistent)
        cache.signature = signature
    end
    return cache
end

"""
    reset_persistent!(cache::EvaluationCache)

Clear the persistent scope, forcing the next requests to recompute. Use when the
parameters the persistent entries depend on may have changed.
"""
reset_persistent!(cache::EvaluationCache) = empty!(cache.persistent)

"""
    get_or_compute!(f, cache, key)

Return the transient value stored at `key` for the current residual evaluation,
computing and storing it with `f()` on its first request. Cached components
receive the same `EvaluationCache` instance during one `global_dynamics!` call.
"""
get_or_compute!(f, cache::EvaluationCache, key) = get!(f, cache.values, key)

"""
    get_or_compute_persistent!(f, cache, key)

Return the persistent value stored at `key`, computing and storing it with `f()`
on its first request and reusing it across residual evaluations. When the current
evaluation is not primal (dual numbers), `f()` is recomputed and its result is
neither stored nor read from the cache, keeping real-valued buffers free of dual
contamination.
"""
function get_or_compute_persistent!(f, cache::EvaluationCache, key)
    cache.primal || return f()
    return get!(f, cache.persistent, key)
end

"""
    MonolithicModel
The central registry for components, managing the global state vector
via ComponentArrays and handling the coupling logic.
"""
mutable struct MonolithicModel{T}
    components::Dict{Symbol, Any}
    state::Union{ComponentVector, Nothing}
    params::Union{ComponentVector, Nothing}
    mass_diag::Vector{Float64}        # Tracks differential (1.0) vs algebraic (0.0) states
    var_names::Dict{Symbol, Vector{String}}   # comp => [state name, ...]
    param_names::Dict{Symbol, Vector{String}} # comp => [param name, ...]

    function MonolithicModel{T}() where T
        new{T}(Dict{Symbol, Any}(), nothing, nothing, Float64[],
               Dict{Symbol, Vector{String}}(), Dict{Symbol, Vector{String}}())
    end
end

function MonolithicModel()
    return MonolithicModel{Float64}()
end

function convert_model(model::MonolithicModel, T::Type)
    new_model = MonolithicModel{T}()
    new_model.components  = model.components
    new_model.mass_diag   = model.mass_diag
    new_model.var_names   = model.var_names
    new_model.param_names = model.param_names
    if model.state !== nothing
        new_model.state = T.(model.state)
    end
    if model.params !== nothing
        new_model.params = T.(model.params)
    end
    return new_model
end

"""
    add_component!(model, name, x0, p0, logic_fn; is_algebraic=false,
                   uses_cache=false,
                   state_names=nothing, param_names=nothing)

Adds a sub-component to the model.

`logic_fn` signature is `(x_local, p_local, x_global, t) -> residual_vector`.
Set `uses_cache=true` for the extended signature
`(x_local, p_local, x_global, t, cache) -> residual_vector`; `cache` is an
[`EvaluationCache`](@ref) that is valid only for that residual evaluation.

`x0` and `p0` are the initial state and parameter values.  Passing
`ComponentVector`s (e.g. `ComponentVector(v=100.0, gamma=0.0)`) is the
recommended form — the field names are automatically used as the variable
and parameter names for XDSM/N2 diagrams, and the logic function can
access them by name (`x.v`, `p.mass`, etc.).

Plain `Vector`s are also accepted; in that case `state_names` /
`param_names` keyword vectors can supply names, otherwise they default to
`"<compname>_1"`, `"<compname>_2"`, etc.
"""
function add_component!(model::MonolithicModel{T}, name::Symbol, x0, p0, logic_fn;
                        state_names=nothing, param_names=nothing,
                        is_algebraic=false, uses_cache=false) where T
    # ── resolve symbolic variable names ───────────────────────────────────────
    function _resolve_names(vec, provided, fallback_prefix)
        provided !== nothing && return string.(provided)
        # ComponentVector carries named axes — keys() returns a Tuple, collect to Vector
        vec isa ComponentVector && return collect(string.(keys(vec)))
        # Plain vector: "<compname>_1", "<compname>_2", …
        return ["$(fallback_prefix)_$i" for i in 1:length(vec)]
    end

    snames = _resolve_names(x0, state_names, name)
    pnames = _resolve_names(p0, param_names, "$(name)_p")

    model.var_names[name]   = snames
    model.param_names[name] = pnames

    # ── build global state / param vectors ────────────────────────────────────
    # Wrap as a named sub-component of the global vector, converting to type T.
    function _to_comp(vec, comp_name)
        val = T.(vec)
        # Create a new ComponentVector with nested structure
        # (comp_name => val)
        return ComponentVector(; Symbol(comp_name) => val)
    end
    new_x = _to_comp(x0, name)
    new_p = _to_comp(p0, name)

    mass_vals = is_algebraic ? zeros(length(x0)) : ones(length(x0))
    append!(model.mass_diag, mass_vals)

    if model.state === nothing
        model.state  = new_x
        model.params = new_p
    else
        model.state  = vcat(model.state,  new_x)
        model.params = vcat(model.params, new_p)
    end
    model.components[name] = (logic=logic_fn, vars=keys(x0), uses_cache=uses_cache)
end

"""
    CompiledModel{C, T, S, P}

An immutable, optimized representation of the MonolithicModel for heavy computational loops.
The components are stored in a type-stable NamedTuple.
"""
struct CompiledModel{C, T, S, P}
    components::C
    state::S
    params::P
    mass_diag::Vector{Float64}
    cache::EvaluationCache
end

function compile_model(model::MonolithicModel{T}) where T
    # Convert components Dict to a type-stable NamedTuple
    # Sort keys to ensure consistent type signature (avoid recompilation)
    ks = Tuple(sort(collect(keys(model.components))))
    vs = Tuple(model.components[k] for k in ks)
    comps = NamedTuple{ks}(vs)
    
    return CompiledModel{typeof(comps), T, typeof(model.state), typeof(model.params)}(
        comps, model.state, model.params, model.mass_diag, EvaluationCache())
end

"""
    global_dynamics!(dx, x, p, t, model::CompiledModel)
Optimized version of global_dynamics! that dispatches on CompiledModel.
"""
function global_dynamics!(dx, x, p, t, model::CompiledModel)
    # Using a generated function or recursion over the NamedTuple is best,
    # but a simple iteration over the NamedTuple values often unrolls for small tuples.
    # To be absolutely sure of type stability and unrolling, we use recursion.
    # Persistent cache entries are valid only while both the state and the
    # parameters are real-valued and the parameters are unchanged; the signature
    # (a copy of the primal parameters) drives that invalidation.
    primal = eltype(x) === Float64 && eltype(p) === Float64
    reset!(model.cache; primal = primal,
           signature = primal ? collect(Float64, p) : nothing)
    _recursive_dynamics!(dx, x, p, t, model.components, Val(keys(model.components)), model.cache)
end

@inline function _recursive_dynamics!(dx, x, p, t, comps, ::Val{names}, cache) where names
    if isempty(names)
        return nothing
    end
    
    name = first(names)
    remaining = Base.tail(names)
    
    # Process current component
    comp = getproperty(comps, name)
    
    # Access via property (compile-time constant name)
    x_local = getproperty(x, name)
    p_local = getproperty(p, name)
    
    # Call logic
    res = comp.uses_cache ? comp.logic(x_local, p_local, x, t, cache) :
        comp.logic(x_local, p_local, x, t)
    
    # Assign result
    dx_local = getproperty(dx, name)
    _check_residual_length(res, dx_local, name)
    dx_local .= res
    
    # Recurse
    _recursive_dynamics!(dx, x, p, t, comps, Val(remaining), cache)
end

# A shorter residual would otherwise broadcast silently over the component's states.
@inline function _check_residual_length(res, x_local, name)
    length(res) == length(x_local) || throw(DimensionMismatch(
        "Component :$name returned $(length(res)) residual(s) for $(length(x_local)) state(s)."))
    return nothing
end

"""
    global_dynamics!(dx, x, p, t, model)
The unified ODE function that maps global state to global derivatives.
"""
function global_dynamics!(dx, x, p, t, model::MonolithicModel)
    cache = EvaluationCache()
    for (name, comp) in model.components
        # Extract local views (zero-cost slicing with ComponentArrays)
        x_local = x[name]
        p_local = p[name]

        # Compute local derivative based on local state AND global coupling
        res = comp.uses_cache ? comp.logic(x_local, p_local, x, t, cache) :
            comp.logic(x_local, p_local, x, t)
        _check_residual_length(res, x_local, name)
        dx[name] .= res
    end
end

# --- Coupling / sparsity helpers ---

"""
    active_state_indices(J::AbstractMatrix; atol=0.0) -> Vector{Int}

Column indices of the Jacobian whose column has at least one entry with
`abs > atol`. These are the states that actually couple into some residual
(pure-integrator states, e.g. altitude with no feedback, have an all-zero
column and are excluded). Single source of truth for the "active" sub-system
used by the steady-state and optimization solvers.

The default `atol=0.0` is deliberate: this is *structural* detection. ForwardDiff
emits exact zeros for variables that never enter a residual, so any nonzero
partial — however small — is a genuine coupling that must stay in the solve.
(Contrast [`couples`](@ref), which uses a small positive tolerance to filter
numerical noise for display purposes.) Non-finite entries count as couplings, so a
NaN Jacobian keeps its states in the solve and fails there, rather than leaving an
empty sub-system.
"""
active_state_indices(J::AbstractMatrix; atol=0.0) =
    findall(i -> any(j -> !(abs(J[j, i]) <= atol), axes(J, 1)), axes(J, 2))

"""
    active_state_indices(model; t=0.0, atol=0.0)
    active_state_indices(cmodel::CompiledModel; t=0.0, atol=0.0)

Convenience overloads that compute the Jacobian first.
"""
active_state_indices(model::MonolithicModel; t=0.0, atol=0.0) =
    active_state_indices(get_jacobian(model, t); atol=atol)
active_state_indices(cmodel::CompiledModel; t=0.0, atol=0.0) =
    active_state_indices(get_jacobian(cmodel, t); atol=atol)

"""
    couples(J, tgt_idx, src_idx; atol=1e-10) -> Bool

`true` iff the Jacobian block `J[tgt_idx, src_idx]` has any entry with
`abs > atol`, i.e. the target residuals depend on the source states. Used to
derive the coupling topology for XDSM/N2 visualization.

The default `atol=1e-10` differs from [`active_state_indices`](@ref)'s `0.0` on
purpose: this is a *display* decision, where a small positive tolerance suppresses
negligible numerical couplings that would otherwise clutter the diagram. It is not
used to decide which states are solved for.
"""
couples(J::AbstractMatrix, tgt_idx, src_idx; atol=1e-10) =
    any(x -> abs(x) > atol, @view J[tgt_idx, src_idx])

# --- Differentiation & Sensitivity ---

function get_jacobian(model::MonolithicModel, t=0.0)
    cmodel = compile_model(model)
    get_jacobian(cmodel, t)
end

function get_jacobian(cmodel::CompiledModel, t=0.0)
    backend = AutoForwardDiff()

    # Define a mutating wrapper for DifferentiationInterface
    f! = (dx, x) -> global_dynamics!(dx, x, cmodel.params, t, cmodel)

    # Preallocate derivative vector
    dx = similar(cmodel.state)

    # Compute Jacobian automatically
    return DifferentiationInterface.jacobian(f!, dx, backend, cmodel.state)
end
