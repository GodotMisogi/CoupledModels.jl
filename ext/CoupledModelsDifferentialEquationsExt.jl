module CoupledModelsDifferentialEquationsExt

using CoupledModels
using DiffEqBase: BrownFullBasicInit
using DifferentialEquations
using LinearAlgebra: Diagonal

# Transient ODE/DAE integration of a coupled `MonolithicModel`. Kept in an
# extension so the DifferentialEquations.jl (SciML) stack is only resolved and
# loaded when the user opts into it; the steady-state and optimization solvers
# in the core package need only NonlinearSolve / Optimization.
function CoupledModels.solve_system(model::MonolithicModel, tspan; kwargs...)
    # Construct an ODEFunction from the monolithic dynamics, with the mass
    # matrix injected for DAE support. No `jac` is supplied: implicit solvers
    # differentiate the dynamics at the integrator's current state themselves.
    cmodel = CoupledModels.compile_model(model)
    ode_func = ODEFunction(
        (dx, x, p, t) -> global_dynamics!(dx, x, p, t, cmodel),
        mass_matrix = Diagonal(model.mass_diag),
    )

    prob = ODEProblem(ode_func, model.state, tspan, model.params)
    # SciML's default only checks algebraic states and errors if they are
    # inconsistent; Brown's method solves for them, holding differential states.
    return solve(prob; initializealg = BrownFullBasicInit(), kwargs...)
end

end
