# --- Optimization ---

"""
    default_optimizer()

Returns the optional default optimizer. Load an optimizer adapter or pass
`opt_alg` explicitly when calling an optimization routine.
"""
function default_optimizer()
    Base.get_extension(@__MODULE__, :CoupledModelsOptimizationIpoptExt) === nothing &&
        throw(ArgumentError(
            "No default optimizer is available. Pass `opt_alg` explicitly or load OptimizationIpopt."))
    return _default_optimizer()
end

function _default_optimizer end

"""
    replicate_parameters!(p_full, p_opt)

Copy one design-parameter block into every component parameter block of
`p_full`. Use this when components intentionally share the same design vector.
"""
function replicate_parameters!(p_full, p_opt)
    for name in keys(p_full)
        getproperty(p_full, name) .= p_opt
    end
    return nothing
end

"""
    SANDResult(sol, active_idx, opt_axes, state_axes)

Result of [`solve_optimization_sand`](@ref). Bundles the optimizer solution with
the metadata needed to interpret the combined variable vector `z = [p_opt; x_active]`:

- `sol`        : the `Optimization.jl` solution object (`sol.u` is `z`, `sol.retcode`, …).
- `active_idx` : indices of the active states within the full state vector.
- `opt_axes`   : axes of the design-variable `ComponentVector` (rebuild with
                 `ComponentArray(sol.u[1:n_dv], opt_axes...)`).
- `state_axes` : axes of the full state `ComponentVector`.

Supports positional destructuring for backward compatibility:
`sol, active_idx, opt_axes, state_axes = result`.
"""
struct SANDResult{S, A, O, X}
    sol::S
    active_idx::A
    opt_axes::O
    state_axes::X
end

# Positional destructuring: `sol, active_idx, opt_axes, state_axes = result`.
Base.iterate(r::SANDResult, state::Int = 1) =
    state > nfields(r) ? nothing : (getfield(r, state), state + 1)
Base.length(::SANDResult) = 4

"""
    solve_optimization(model, obj_fn, p_opt_init;
        lb, ub, cons_fn, lcons, ucons, p_const, update_params!,
        outer_backend, cond_backend, ad_backend,
        linear_solver, representation, nlalg, inner_kwargs, opt_alg, solve_kwargs...)

Solves a steady-state design optimization problem for the coupled model (MDF /
"multidisciplinary feasible": the equilibrium is fully converged at every design
point).

For each candidate set of design variables the solver:
  1. Copies the full parameter vector and writes the design variables into it
     with `update_params!`.
  2. Finds the equilibrium state `x*` by solving `f(x*, p_full) = 0`.
  3. Evaluates the scalar objective `obj_fn(x*, p_full)`.

Sensitivities of the objective and constraints w.r.t. the design variables are
obtained by wrapping the equilibrium map `p_opt ↦ x*(p_opt)` as an
[`ImplicitFunction`](https://github.com/JuliaDecisionFocusedLearning/ImplicitDifferentiation.jl):
derivatives flow through the implicit function theorem applied to the residual
`f`, never through the nonlinear solver iterations. The IFT linear system is
solved matrix-free (`OperatorRepresentation` + `IterativeLinearSolver`) by
default, so the cost is independent of the equilibrium iteration count and scales
to large coupled states. The objective gradient and constraint Jacobian then fall
out of differentiating `obj_fn(x*(p_opt), p_opt)` / `cons_fn(...)` with
`outer_backend`; the implicit rule supplies the `dx*/dp_opt` sensitivity.

# Arguments
- `model`          : `MonolithicModel{T}` — used as the forward analysis model.
- `obj_fn`         : `(x::ComponentVector, p::ComponentVector) -> Real`
- `p_opt_init`     : `ComponentVector` of initial design-variable values.
- `lb`/`ub`        : Vectors of lower/upper bounds for the design variables.
- `cons_fn`        : Optional `(x, p) -> Vector` constraint function (residuals).
- `lcons`/`ucons`  : Bounds on the constraint residuals.
- `p_const`        : Full parameter `ComponentVector` (same axes as `model.params`)
                     that the design variables are written into; defaults to
                     `model.params`.
- `update_params!` : `(p_full, p_opt_cv) -> nothing` splicer.
- `outer_backend`  : Backend differentiating `obj_fn`/`cons_fn ∘ implicit` w.r.t.
                     the design variables (default `ad_backend`). Forward mode
                     suits few design variables; switch to a reverse-mode backend
                     for large design spaces.
- `cond_backend`   : Backend used inside the implicit rule to differentiate the
                     residual conditions (default `ad_backend`).
- `ad_backend`     : Default for both `outer_backend` and `cond_backend`
                     (default `AutoForwardDiff()`).
- `linear_solver`  : IFT linear solver (default `IterativeLinearSolver()`,
                     matrix-free KrylovKit). Use `DirectLinearSolver()` together
                     with `representation = MatrixRepresentation()` for small,
                     dense coupled states.
- `representation` : How the IFT Jacobian is represented — `OperatorRepresentation()`
                     (lazy, matrix-free; default) or `MatrixRepresentation()`.
- `nlalg`          : Inner nonlinear solver algorithm (default `NewtonRaphson()`).
- `inner_kwargs`   : NamedTuple forwarded to the inner steady-state solve.
- `opt_alg`        : `Optimization.jl` algorithm (default `IpoptOptimizer()`).
- `solve_kwargs`   : Extra keyword arguments forwarded to `Optimization.solve`.
"""
function solve_optimization(model::MonolithicModel{T}, obj_fn, p_opt_init::ComponentVector;
                            lb          = nothing,
                            ub          = nothing,
                            cons_fn     = nothing,
                            lcons       = nothing,
                            ucons       = nothing,
                            p_const     = nothing,
                            update_params! = nothing,
                            ad_backend    = AutoForwardDiff(),
                            outer_backend = ad_backend,
                            cond_backend  = ad_backend,
                            linear_solver  = IterativeLinearSolver(),
                            representation = OperatorRepresentation(),
                            nlalg       = NewtonRaphson(),
                            inner_kwargs = (reltol=1e-12, abstol=1e-12),
                            opt_alg     = default_optimizer(),
                            solve_kwargs...) where T

    if update_params! === nothing
        error("solve_optimization requires an `update_params!(p_full, p_opt_cv)` function that writes design variables into the full parameter vector.")
    end

    opt_axes   = getaxes(p_opt_init)
    state_axes = getaxes(model.state)

    # Pre-compile the model structure to avoid dynamic dispatch in AD
    cmodel = compile_model(model)

    # Identify active state indices once (same for all p_opt since model topology is fixed).
    # Inactive states never enter a residual, so they are held at this snapshot.
    active_idx    = active_state_indices(cmodel)
    x0_full_base  = Vector{T}(model.state)

    # Rebuild the full state / parameter ComponentVectors from the reduced (active)
    # state and the design variables. Promotes to a common element type so it stays
    # differentiable through both the implicit conditions and the outer AD sweep.
    function reconstruct(x_active::AbstractVector, p_opt_vec::AbstractVector)
        S = promote_type(eltype(x_active), eltype(p_opt_vec))
        x_full = S.(x0_full_base)
        x_full[active_idx] .= x_active
        x_cv   = ComponentArray(x_full, state_axes...)
        p_full = p_const === nothing ? S.(model.params) : S.(p_const)
        update_params!(p_full, ComponentArray(S.(p_opt_vec), opt_axes...))
        return x_cv, p_full
    end

    # Forward analysis: converge the equilibrium for a plain Vector of design vars
    # and return (x_active*, x_ss::ComponentVector, p_full::ComponentVector, retcode).
    function forward_pass(p_opt_vec::AbstractVector{S}) where S
        m        = convert_model(model, S)
        p_full   = p_const === nothing ? m.params : S.(p_const)
        update_params!(p_full, ComponentArray(p_opt_vec, opt_axes...))
        m.params = p_full

        sol      = solve_steady_state_monolithic(m; alg=nlalg, inner_kwargs...)
        x_ss     = copy(m.state)
        x_active = Vector(x_ss)[active_idx]
        return x_active, x_ss, p_full, sol.retcode
    end

    # ── Implicit equilibrium map  p_opt ↦ x_active*(p_opt) ─────────────────────
    # `solver` converges the equilibrium (retcode returned as the ImplicitFunction
    # byproduct); `conditions` is the reduced residual whose root defines x_active*.
    implicit_solver = (p_opt_vec, args...) -> begin
        x_active, _, _, retcode = forward_pass(p_opt_vec)
        return x_active, retcode
    end
    implicit_conditions = (p_opt_vec, x_active, _z, args...) -> begin
        x_cv, p_full = reconstruct(x_active, p_opt_vec)
        dx_cv = similar(x_cv)
        global_dynamics!(dx_cv, x_cv, p_full, 0.0, cmodel)
        return Vector(dx_cv)[active_idx]
    end
    implicit = ImplicitFunction(implicit_solver, implicit_conditions;
                                linear_solver  = linear_solver,
                                representation = representation,
                                backends       = (; x = cond_backend, y = cond_backend))

    # Objective / constraints as functions of the design variables alone, with the
    # equilibrium solved implicitly. `outer_backend` differentiates these.
    objective   = p_opt_vec -> ((x_active, _) = implicit(p_opt_vec); obj_fn(reconstruct(x_active, p_opt_vec)...))
    constraints = p_opt_vec -> ((x_active, _) = implicit(p_opt_vec); cons_fn(reconstruct(x_active, p_opt_vec)...))

    # ── Objective (scalar) ────────────────────────────────────────────────────
    function opt_obj(p_opt_vec, _params)
        _, x_ss, p_full, retcode = forward_pass(p_opt_vec)
        # NaN marks a failed inner solve as an evaluation error for the optimizer.
        SciMLBase.successful_retcode(retcode) || return T(NaN)
        return obj_fn(x_ss, p_full)
    end

    # ── Objective gradient via the implicit adjoint ───────────────────────────
    function opt_grad!(grad, p_opt_vec, _params)
        retcode = forward_pass(p_opt_vec)[4]
        if !SciMLBase.successful_retcode(retcode)
            fill!(grad, T(NaN)); return
        end
        grad .= DifferentiationInterface.gradient(objective, outer_backend, p_opt_vec)
        return
    end

    # ── Constraints ───────────────────────────────────────────────────────────
    opt_cons! = if cons_fn !== nothing
        (res, p_opt_vec, _params) -> begin
            _, x_ss, p_full, retcode = forward_pass(p_opt_vec)
            SciMLBase.successful_retcode(retcode) ? (res .= cons_fn(x_ss, p_full)) : fill!(res, T(NaN))
        end
    else
        nothing
    end

    # Constraint Jacobian: differentiate `cons_fn ∘ implicit` w.r.t. the design vars.
    opt_cons_j! = if cons_fn !== nothing
        (J, p_opt_vec, _params) -> begin
            retcode = forward_pass(p_opt_vec)[4]
            if !SciMLBase.successful_retcode(retcode)
                fill!(J, T(NaN)); return
            end
            J .= DifferentiationInterface.jacobian(constraints, outer_backend, p_opt_vec)
            return
        end
    else
        nothing
    end

    # ── Build and solve OptimizationProblem ──────────────────────────────────
    p_opt_vec_init = Vector{T}(getdata(p_opt_init))

    optfun = OptimizationFunction(opt_obj;
                                  grad   = opt_grad!,
                                  cons   = opt_cons!,
                                  cons_j = opt_cons_j!)

    prob = OptimizationProblem(optfun, p_opt_vec_init;
                               lb    = lb,
                               ub    = ub,
                               lcons = lcons,
                               ucons = ucons)

    return solve(prob, opt_alg; solve_kwargs...)
end

"""
    solve_optimization_sand(model, obj_fn, p_opt_init, x_state_init;
        lb, ub, lb_x, ub_x,
        cons_fn, lcons, ucons,
        p_const, update_params!,
        residual_scale, ad_backend, opt_alg, solve_kwargs...)

Solves the coupled steady-state design problem using the **Simultaneous Analysis
and Design (SAND)** architecture (also called the "all-at-once" approach).

Unlike MDF (`solve_optimization`), SAND treats both the design parameters *and*
the coupled state variables as optimizer degrees of freedom. The multidisciplinary
residuals `R(x, p) = 0` are enforced as **explicit equality constraints**.

The optimizer's combined variable vector is:

  z = [ p_opt (n_dv) ; x_active (n_active) ]

Constraints:
  1. Residual equalities : `R_active(x, p) = 0`  (scaled by `residual_scale`)
  2. User inequalities   : `lcons ≤ cons_fn(x, p) ≤ ucons`

# Arguments
- `model`           : `MonolithicModel{T}`.
- `obj_fn`          : `(x::ComponentVector, p::ComponentVector) -> Real`
- `p_opt_init`      : `ComponentVector` of initial design-variable values.
- `x_state_init`    : `ComponentVector` of initial state values (full).
- `lb` / `ub`       : Bounds on design variables (length `n_dv`).
- `lb_x` / `ub_x`   : Bounds on active state variables (length `n_active`).
- `cons_fn`         : Optional `(x, p) -> Vector` for additional constraints.
- `lcons` / `ucons` : Bounds on those constraints; at least one is required with `cons_fn`.
- `p_const`         : Full parameter `ComponentVector` (same axes as `model.params`).
- `update_params!`  : `(p_full, p_opt_cv) -> nothing` splicer.
- `residual_scale`  : Scalar to scale residual equality constraints (default `1.0`).
- `ad_backend`      : Differentiation backend (default `AutoForwardDiff()`).
- `opt_alg`         : `Optimization.jl` algorithm (default `IpoptOptimizer()`).

# Returns
A [`SANDResult`](@ref) bundling `sol`, `active_idx`, `opt_axes`, and `state_axes`.
Also supports positional destructuring: `sol, active_idx, opt_axes, state_axes = result`.
"""
function solve_optimization_sand(model::MonolithicModel{T},
                                 obj_fn,
                                 p_opt_init::ComponentVector,
                                 x_state_init::ComponentVector;
                                 lb            = nothing,
                                 ub            = nothing,
                                 lb_x          = nothing,
                                 ub_x          = nothing,
                                 cons_fn       = nothing,
                                 lcons         = nothing,
                                 ucons         = nothing,
                                 p_const       = nothing,
                                 update_params!,
                                 residual_scale = 1.0,
                                 ad_backend    = AutoForwardDiff(),
                                 opt_alg       = default_optimizer(),
                                 solve_kwargs...) where T

    # Pre-compile the model structure to avoid dynamic dispatch in residuals
    cmodel = compile_model(model)

    # ── Identify active states ────────────────────────────────────────────────
    active_idx  = active_state_indices(cmodel)
    n_active    = length(active_idx)
    n_dv        = length(p_opt_init)
    n_z         = n_dv + n_active

    opt_axes    = getaxes(p_opt_init)
    state_axes  = getaxes(x_state_init)

    x0_full_base  = Vector{Float64}(x_state_init)

    # ── Unpack / pack helpers ─────────────────────────────────────────────────
    function unpack(z::AbstractVector{S}) where S
        p_opt_cv = ComponentArray(z[1:n_dv], opt_axes...)
        x_active = z[n_dv+1:end]
        x_full = S.(x0_full_base)
        x_full[active_idx] .= x_active
        x_cv = ComponentArray(x_full, state_axes...)
        p_full = p_const === nothing ? S.(model.params) : S.(p_const)
        update_params!(p_full, p_opt_cv)
        return x_cv, p_full
    end

    # ── Objective ─────────────────────────────────────────────────────────────
    function sand_obj(z, _)
        x_cv, p_full = unpack(z)
        return obj_fn(x_cv, p_full)
    end

    function sand_grad!(grad, z, _)
        grad .= DifferentiationInterface.gradient(zz -> sand_obj(zz, nothing), ad_backend, z)
    end

    # ── Constraints ───────────────────────────────────────────────────────────
    cons_fn !== nothing && lcons === nothing && ucons === nothing && throw(ArgumentError(
        "`cons_fn` needs `lcons` or `ucons`; their length sets the number of constraints."))
    n_user = cons_fn !== nothing ? length(lcons !== nothing ? lcons : ucons) : 0
    n_cons = n_active + n_user

    function sand_cons!(res, z, _)
        x_cv, p_full = unpack(z)
        S = eltype(z)
        dx_cv = similar(x_cv, S)
        global_dynamics!(dx_cv, x_cv, p_full, 0.0, cmodel)
        res[1:n_active] .= Vector(dx_cv)[active_idx] .* residual_scale
        if cons_fn !== nothing
            res[n_active+1:end] .= cons_fn(x_cv, p_full)
        end
    end

    function sand_cons_nonmutating(z)
        res = zeros(eltype(z), n_cons)
        sand_cons!(res, z, nothing)
        return res
    end

    function sand_cons_j!(Jac, z, _)
        Jac .= DifferentiationInterface.jacobian(sand_cons_nonmutating, ad_backend, z)
    end

    # ── Build combined bounds ─────────────────────────────────────────────────
    lb_z = vcat(
        lb !== nothing ? Vector{Float64}(lb) : fill(-Inf, n_dv),
        lb_x !== nothing ? Vector{Float64}(lb_x) : fill(-Inf, n_active)
    )
    ub_z = vcat(
        ub !== nothing ? Vector{Float64}(ub) : fill(Inf, n_dv),
        ub_x !== nothing ? Vector{Float64}(ub_x) : fill(Inf, n_active)
    )

    lcons_full = vcat(zeros(T, n_active),
                      lcons !== nothing ? T.(lcons) : fill(T(-Inf), n_user))
    ucons_full = vcat(zeros(T, n_active),
                      ucons !== nothing ? T.(ucons) : fill(T(Inf),  n_user))

    z0 = Vector{T}(vcat(getdata(p_opt_init), x0_full_base[active_idx]))

    # ── Build and solve OptimizationProblem ──────────────────────────────────
    optfun = OptimizationFunction(sand_obj;
                                  grad   = sand_grad!,
                                  cons   = sand_cons!,
                                  cons_j = sand_cons_j!)

    prob = OptimizationProblem(optfun, z0;
                               lb    = lb_z,
                               ub    = ub_z,
                               lcons = lcons_full,
                               ucons = ucons_full)

    return SANDResult(solve(prob, opt_alg; solve_kwargs...), active_idx, opt_axes, state_axes)
end
