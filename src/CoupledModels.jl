module CoupledModels

using ComponentArrays
using DifferentiationInterface
using NonlinearSolve
using ForwardDiff
using LinearAlgebra
using Printf
using Optimization
using ImplicitDifferentiation

# ── Sub-modules ───────────────────────────────────────────────────────────────
include("core.jl")
include("solvers.jl")
include("optimization.jl")
include("visualization.jl")

# ── Exports ───────────────────────────────────────────────────────────────────

# Core
export MonolithicModel, convert_model, EvaluationCache, get_or_compute!, get_or_compute_persistent!
export add_component!
export global_dynamics!, get_jacobian

# Solvers
export solve_system
export solve_steady_state_monolithic, solve_steady_state_nlbgs, solve_steady_state_schur

# Optimization
export solve_optimization, solve_optimization_sand, SANDResult, replicate_parameters!
export IterativeLinearSolver, DirectLinearSolver, IterativeLeastSquaresSolver
export OperatorRepresentation, MatrixRepresentation

# Visualization
# `generate_n2` needs Python with OpenMDAO, so it is public but not exported.
export generate_xdsm

end
