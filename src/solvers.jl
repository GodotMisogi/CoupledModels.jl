# --- Differential Equations Integration ---

"""
    solve_system(model, tspan; kwargs...)

Solve the coupled ODE/DAE system over `tspan` using DifferentialEquations.jl,
with the monolithic dynamics, an AD-generated Jacobian for implicit/stiff
solvers, and the mass matrix injected for DAE support. `kwargs` are forwarded to
`solve` (e.g. the integrator algorithm and tolerances). Inconsistent initial
algebraic states are solved for by default; pass `initializealg` to override.

This transient path is provided by the package extension
`CoupledModelsDifferentialEquationsExt`; calling it without DifferentialEquations
loaded raises a `MethodError`. The steady-state and optimization solvers do not
depend on DifferentialEquations and are always available.
"""
function solve_system end

# --- Steady State / Nonlinear Solvers ---

"""
    solve_steady_state_monolithic(model; alg=NewtonRaphson(), kwargs...)
Finds the steady state (dx/dt = 0) of the coupled system simultaneously
using a monolithic nonlinear solver.

Pure-integrator states — those whose value never appears in any residual
(zero Jacobian column) — are held fixed; only the remaining states are
solved for. This prevents a singular Jacobian when, e.g., altitude h has
no feedback into the dynamics.
"""
function solve_steady_state_monolithic(model::MonolithicModel{T}; alg=NewtonRaphson(), kwargs...) where T
    cmodel = compile_model(model)

    # Identify which state indices are "active" (appear in at least one residual).
    # A state is active iff its Jacobian column is not identically zero.
    active_idx = active_state_indices(cmodel)

    x0_full = Vector{T}(model.state)  # plain vector snapshot

    # Residual only over the active sub-system.
    # Must be type-generic so ForwardDiff can propagate Dual numbers through it.
    function f_reduced!(resid, x_active, p)
        S = eltype(x_active)
        x_full = S.(x0_full)                        # promote snapshot to S
        x_full[active_idx] .= x_active
        x_cv = ComponentArray(x_full, getaxes(model.state)...)
        dx_cv = similar(x_cv)
        global_dynamics!(dx_cv, x_cv, p, 0.0, cmodel)
        resid .= Vector(dx_cv)[active_idx]
    end

    x0_active = x0_full[active_idx]
    prob = NonlinearProblem{true}(f_reduced!, x0_active, model.params)
    sol  = solve(prob, alg; kwargs...)

    # Write solution back into the full state (inactive states remain unchanged)
    x0_full[active_idx] .= T.(sol.u)
    model.state .= ComponentArray(x0_full, getaxes(model.state)...)

    return sol
end

"""
    solve_steady_state_nlbgs(model; maxiter=100, tol=1e-6, relax=1.0)
Finds the steady state using a Nonlinear Block Gauss-Seidel (NLBGS) partitioned
approach. It iteratively solves each component locally while holding others constant.
Prints iteration logs tracking the residual error.

`relax` ∈ (0, 1] is the under-relaxation factor applied to each block update:
`x ← (1-relax)·x + relax·x_solved`. The default `1.0` recovers the plain
Gauss-Seidel update; a smaller value damps the sweep and is often required for a
convergent (rather than diverging) iteration on stiff two-way couplings whose
loop gain approaches or exceeds one (e.g. viscous-inviscid interaction).

Pure-integrator states (those with an all-zero Jacobian column) are held at their
current value and their residuals are ignored, matching
[`solve_steady_state_monolithic`](@ref).

Returns `(; u, retcode, iterations, residual)`: the final state (also written to
`model.state`), `ReturnCode.Success` or `ReturnCode.MaxIters`, the number of sweeps
and the Inf-norm of the residual over the solved states.
"""
function solve_steady_state_nlbgs(model::MonolithicModel; maxiter=100, tol=1e-6, relax=1.0)
    (0 < relax <= 1) || throw(ArgumentError("relax must be in (0, 1]; got $relax."))
    x_current = copy(model.state)
    p = model.params
    cache = EvaluationCache()

    # Each block solves only its active states; a pure integrator has a zero
    # Jacobian column, which would make the local Newton system singular.
    active_idx = active_state_indices(model)
    global_index = ComponentArray(collect(1:length(x_current)), getaxes(x_current)...)
    blocks = map(collect(keys(model.components))) do name
        comp_idx = vec(collect(global_index[name]))
        local_active = findall(in(active_idx), comp_idx)
        (; name, local_active, global_active = comp_idx[local_active])
    end

    resid_norm = Inf
    println("\n========== NLBGS Solver Started ==========")
    for iter in 1:maxiter
        x_prev = copy(x_current)

        # Gauss-Seidel sweep over components
        for (; name, local_active, global_active) in blocks
            isempty(local_active) && continue
            comp = model.components[name]

            # Define a localized residual function for NonlinearSolve
            local_resid = (x_active, _p) -> begin
                # Promote temp_global to the type of x_active to support ForwardDiff Duals
                S = eltype(x_active)
                temp_global = similar(x_current, S)
                temp_global .= x_current
                getdata(temp_global)[global_active] .= x_active
                local_x = temp_global[name]
                # Persistent entries must not be stored from a Dual evaluation.
                reset!(cache; primal = S === Float64 && eltype(p) === Float64)
                res = comp.uses_cache ?
                    comp.logic(local_x, p[name], temp_global, 0.0, cache) :
                    comp.logic(local_x, p[name], temp_global, 0.0)
                _check_residual_length(res, local_x, name)
                return res[local_active]
            end

            # Solve the isolated local system
            local_prob = NonlinearProblem(local_resid, getdata(x_current)[global_active])
            local_sol = solve(local_prob, NewtonRaphson(), abstol=tol)

            # Immediately update the global state (Gauss-Seidel step), with
            # optional under-relaxation to damp stiff couplings.
            x_block = view(getdata(x_current), global_active)
            if relax == 1
                x_block .= local_sol.u
            else
                @. x_block = (1 - relax) * x_block + relax * local_sol.u
            end
        end

        # --- Calculate Global Residual & State Changes ---
        global_resid = similar(x_current)
        global_dynamics!(global_resid, x_current, p, 0.0, model)

        # Taking the Inf-norm (maximum absolute error) over the solved states
        resid_norm = norm(view(getdata(global_resid), active_idx), Inf)
        state_change = norm(x_current .- x_prev, Inf)

        # OpenMDAO-style iteration print
        @printf("  NLBGS Iter %3d | Global Residual: %9.3e | State Change: %9.3e\n", iter, resid_norm, state_change)

        # Check overall convergence against tolerance
        if resid_norm < tol && state_change < tol
            println("========== NLBGS Converged successfully! ==========\n")
            model.state .= x_current
            return (; u = x_current, retcode = ReturnCode.Success, iterations = iter, residual = resid_norm)
        end
    end

    @warn "NLBGS did not converge after $maxiter iterations (residual $resid_norm, tol $tol)."
    model.state .= x_current
    return (; u = x_current, retcode = ReturnCode.MaxIters, iterations = maxiter, residual = resid_norm)
end

"""
    solve_steady_state_schur(model, inner_components;
        alg=NewtonRaphson(), inner_alg=NewtonRaphson(), inner_kwargs=(;),
        linear_solver=IterativeLinearSolver(), representation=OperatorRepresentation(),
        cond_backend=AutoForwardDiff(), kwargs...)

Finds the steady state (dx/dt = 0) of the coupled system using a **nonlinear Schur
complement** (reduced-space Newton) partition. The active states are split into an
*inner* block — the states owned by `inner_components` — and an *outer* block (the
remaining active states). The inner block is eliminated by solving its residuals to
convergence as a function of the outer states, `x_inner*(x_outer)`; the outer Newton
then drives only the reduced residual

    R̂_outer(x_outer) = R_outer(x_inner*(x_outer), x_outer) = 0.

The inner map is wrapped as an
[`ImplicitFunction`](https://github.com/JuliaDecisionFocusedLearning/ImplicitDifferentiation.jl),
so the outer Jacobian — the nonlinear Schur complement `S = D - C A⁻¹ B` assembled
around the converged inner block — is obtained by differentiating through the implicit
function theorem applied to the inner residual, never through the inner solver's
iterations. This sits between the fully monolithic solve
([`solve_steady_state_monolithic`](@ref), one Newton over all states) and the fully
partitioned sweep ([`solve_steady_state_nlbgs`](@ref), no cross-block Jacobian): it
shrinks the outer Newton system while keeping quadratic convergence on the retained
block. It is attractive when the inner block is tightly coupled and cheap to converge
exactly, while the rest couples more loosely.

Pure-integrator states (those with an all-zero Jacobian column) are held at their
current value and excluded from both blocks, matching
[`solve_steady_state_monolithic`](@ref). On return `model.state` holds the fully
consistent equilibrium (both blocks written back); the outer solver's solution object
is returned so `retcode` can be inspected.

# Arguments
- `inner_components` : a `Symbol` or collection of `Symbol`s naming the components
                       whose states form the eliminated (inner) block.
- `alg`             : outer nonlinear solver algorithm (default `NewtonRaphson()`).
- `inner_alg`       : inner block nonlinear solver algorithm (default `NewtonRaphson()`).
- `inner_kwargs`    : NamedTuple of keyword arguments forwarded to the inner solve.
- `linear_solver`   : IFT linear solver for the Schur system (default
                      `IterativeLinearSolver()`, matrix-free).
- `representation`  : IFT Jacobian representation (default `OperatorRepresentation()`).
- `cond_backend`    : AD backend used inside the implicit rule (default `AutoForwardDiff()`).
- `kwargs`          : forwarded to the outer `solve`.
"""
function solve_steady_state_schur(model::MonolithicModel{T}, inner_components;
                                  alg            = NewtonRaphson(),
                                  inner_alg      = NewtonRaphson(),
                                  inner_kwargs   = (;),
                                  linear_solver  = IterativeLinearSolver(),
                                  representation = OperatorRepresentation(),
                                  cond_backend   = AutoForwardDiff(),
                                  kwargs...) where T
    cmodel     = compile_model(model)
    state_axes = getaxes(model.state)
    ax         = state_axes[1]
    x0_full    = Vector{T}(model.state)

    # ── Partition the active set into inner (eliminated) and outer (retained) ──
    inner_syms = inner_components isa Symbol ? (inner_components,) : Tuple(inner_components)
    for c in inner_syms
        haskey(model.components, c) ||
            throw(ArgumentError("Unknown component :$c in inner_components; valid components are $(collect(keys(model.components)))."))
    end

    active_idx  = active_state_indices(cmodel)
    inner_set   = Set(reduce(vcat, [collect(ax[c].idx) for c in inner_syms]))
    # Keep both blocks as ordered subsequences of active_idx so that a residual
    # slice `v[inner_active]` lines up with the states it is solved against.
    inner_active = [i for i in active_idx if i in inner_set]
    outer_active = [i for i in active_idx if !(i in inner_set)]

    isempty(inner_active) &&
        throw(ArgumentError("inner_components $(collect(inner_syms)) contribute no active states; nothing to eliminate."))
    isempty(outer_active) &&
        throw(ArgumentError("inner_components $(collect(inner_syms)) cover every active state; no outer block remains for the Schur solve."))

    # Reconstruct the full state from the two blocks (inactive states held at the
    # snapshot). Promotes to a common element type so it stays differentiable
    # through both the implicit conditions and the outer Newton AD sweep.
    function reconstruct(x_inner, x_outer)
        S = promote_type(eltype(x_inner), eltype(x_outer))
        x_full = S.(x0_full)
        x_full[inner_active] .= x_inner
        x_full[outer_active] .= x_outer
        return ComponentArray(x_full, state_axes...)
    end

    # Evaluate the coupled residual and split it into (inner, outer) blocks.
    function residual_blocks(x_inner, x_outer)
        x_cv  = reconstruct(x_inner, x_outer)
        dx_cv = similar(x_cv)
        global_dynamics!(dx_cv, x_cv, model.params, 0.0, cmodel)
        v = Vector(dx_cv)
        return v[inner_active], v[outer_active]
    end

    # ── Inner block: solve R_inner(x_inner, x_outer) = 0 for x_inner ──────────
    # Warm-started from the previous converged inner solution. Only ever called on
    # primal x_outer (ImplicitDifferentiation hands the solver primal values), so
    # the stored guess never receives dual contamination.
    inner_guess = Ref(Vector{T}(x0_full[inner_active]))
    function inner_solve(x_outer_val)
        f! = (resid, x_in, _p) -> (resid .= residual_blocks(x_in, x_outer_val)[1]; nothing)
        prob = NonlinearProblem{true}(f!, copy(inner_guess[]), model.params)
        sol  = solve(prob, inner_alg; inner_kwargs...)
        inner_guess[] = Vector{T}(sol.u)
        return sol.u, sol.retcode
    end

    # Eliminate the inner block via the implicit function theorem: the outer
    # Jacobian of R̂_outer then IS the nonlinear Schur complement.
    inner_implicit = ImplicitFunction(
        (x_outer, args...) -> inner_solve(x_outer),
        (x_outer, x_inner, _b, args...) -> residual_blocks(x_inner, x_outer)[1];
        linear_solver  = linear_solver,
        representation = representation,
        backends       = (; x = cond_backend, y = cond_backend))

    # ── Outer Newton on the reduced residual ──────────────────────────────────
    function outer_residual!(resid, x_outer, _p)
        x_inner, _ = inner_implicit(x_outer)
        resid .= residual_blocks(x_inner, x_outer)[2]
        return nothing
    end

    x0_outer   = Vector{T}(x0_full[outer_active])
    outer_prob = NonlinearProblem{true}(outer_residual!, x0_outer, model.params)
    outer_sol  = solve(outer_prob, alg; kwargs...)

    # Final consistent inner solve at the converged outer states, then write both
    # blocks back into the full state (inactive states remain unchanged).
    x_inner_star, _ = inner_solve(Vector{T}(outer_sol.u))
    x_full = Vector{T}(x0_full)
    x_full[inner_active] .= x_inner_star
    x_full[outer_active] .= T.(outer_sol.u)
    model.state .= ComponentArray(x_full, state_axes...)

    return outer_sol
end
