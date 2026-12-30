# CoupledModels

[![Build Status](https://github.com/GodotMisogi/CoupledModels.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/GodotMisogi/CoupledModels.jl/actions/workflows/CI.yml?query=branch%3Amain)

CoupledModels.jl builds a coupled multidisciplinary model out of components and solves it as one system. Each component owns a block of states and parameters and returns the residuals (or time derivatives) of its own states; it can read every other component's states. The package then provides steady-state solvers, transient integration, and design optimization with implicit derivatives.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/GodotMisogi/CoupledModels.jl")
```

Requires Julia 1.10 or later.

## Quickstart

```julia
using CoupledModels, ComponentArrays

model = MonolithicModel()

# A component's function returns the residuals of its own states.
# `x` and `p` are its states and parameters; `xg` is the global state.
add_component!(model, :compA, ComponentVector(a = 0.0), ComponentVector(p_des = 1.0, k1 = 0.5),
    (x, p, xg, t) -> [-x.a + p.p_des + p.k1 * xg.compB.b])
add_component!(model, :compB, ComponentVector(b = 0.0), ComponentVector(k2 = 0.4),
    (x, p, xg, t) -> [-x.b + p.k2 * xg.compA.a])

generate_xdsm(model)                         # print which component feeds which

sol = solve_steady_state_monolithic(model)   # Newton over all coupled states
sol.retcode                                  # ReturnCode.Success
model.state.compA.a                          # 1.25
model.state.compB.b                          # 0.5
```

### Transient integration

`solve_system` treats the residuals as time derivatives (the states of a component added with `is_algebraic=true` are algebraic constraints). It needs DifferentialEquations.jl to be loaded.

```julia
using DifferentialEquations

model.state .= 0.0
sol = solve_system(model, (0.0, 20.0))
sol.u[end].compA.a                           # approaches 1.25
```

### Design optimization

`solve_optimization` converges the steady state at every design point (MDF) and differentiates through it with the implicit function theorem. Loading OptimizationIpopt.jl provides the default optimizer; pass `opt_alg` to use another.

```julia
using OptimizationIpopt

# Write the design variables into the full parameter vector.
update! = (p_full, p_opt) -> (p_full.compA.p_des = p_opt.p_des)

opt = solve_optimization(model, (x, p) -> (x.compA.a - 2.5)^2, ComponentVector(p_des = 1.0);
    lb = [0.0], ub = [10.0], update_params! = update!)
opt.u                                        # [2.0]
```

`solve_optimization_sand` solves the same kind of problem all-at-once (SAND), with the states as extra optimization variables and the residuals as equality constraints.

## Solvers

| Function | Purpose |
| --- | --- |
| `solve_steady_state_monolithic` | Newton solve over all coupled states |
| `solve_steady_state_nlbgs` | Nonlinear block Gauss-Seidel sweep, one component at a time |
| `solve_steady_state_schur` | Reduced-space Newton with an inner block eliminated |
| `solve_system` | ODE/DAE integration (needs DifferentialEquations.jl) |
| `solve_optimization` | MDF design optimization |
| `solve_optimization_sand` | SAND design optimization |

States that enter no residual (pure integrators, such as an altitude with no feedback) are held fixed by the steady-state solvers.

## Examples

`scripts/` holds larger examples with their own environment:

```
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts scripts/aircraft_design_opt.jl
```
