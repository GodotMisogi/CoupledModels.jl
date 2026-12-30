using CoupledModels
using DifferentialEquations
using Optimization
using OptimizationIpopt
using Test
using ComponentArrays
using LinearAlgebra
using FiniteDiff
using ForwardDiff
using DifferentiationInterface
using ImplicitDifferentiation

# ─────────────────────────────────────────────────────────────────────────────
# Helpers: build a canonical 4-component aero-propulsive-structures model
# ─────────────────────────────────────────────────────────────────────────────
function build_test_model()
    model = MonolithicModel()

    add_component!(model, :aircraft,
        ComponentVector(v=100.0, gamma=0.0, h=1000.0),
        ComponentVector(mass=15600.0, S_wing=50.0, rho=1.225, CL0=0.5, CD0=0.02,
                        kD=0.05, k_twist=0.001, thrust_coeff=0.41, g=9.81),
        (x, p, x_global, t) -> begin
            rpm   = x_global.propulsion.rpm
            delta = x_global.structures.delta
            CL = p.CL0 - p.k_twist * delta
            CD = p.CD0 + p.kD * CL^2
            q  = 0.5 * p.rho * x.v^2
            L  = q * p.S_wing * CL
            D  = q * p.S_wing * CD
            thrust = p.thrust_coeff * rpm^2
            dv     = (thrust - D) / p.mass - p.g * sin(x.gamma)
            dgamma = (L - p.mass * p.g * cos(x.gamma)) / (p.mass * max(x.v, 0.1))
            dh     = x.v * sin(x.gamma)
            return [dv, dgamma, dh]
        end)

    add_component!(model, :structures,
        ComponentVector(delta=0.0),
        ComponentVector(k_flex=1e-6, rho=1.225, S_wing=50.0, CL0=0.5),
        (x, p, x_global, t) -> begin
            v = x_global.aircraft.v
            L_rigid = 0.5 * p.rho * v^2 * p.S_wing * p.CL0
            return [p.k_flex * L_rigid - x.delta]
        end;
        is_algebraic=true)

    add_component!(model, :propulsion,
        ComponentVector(rpm=300.0),
        ComponentVector(inertia=5.0, throttle=1.0, max_torque=2000.0,
                        aero_load_coeff=0.05, temp_penalty=0.005),
        (x, p, x_global, t) -> begin
            v    = x_global.aircraft.v
            temp = x_global.thermal.temp
            temp_factor  = max(0.0, 1.0 - p.temp_penalty * max(0.0, temp - 320.0))
            motor_torque = p.max_torque * p.throttle * temp_factor
            aero_torque  = p.aero_load_coeff * (x.rpm^2 + v * x.rpm)
            drpm = (motor_torque - aero_torque) / p.inertia
            return [drpm]
        end)

    add_component!(model, :thermal,
        ComponentVector(temp=300.0),
        ComponentVector(thermal_mass=100.0, heat_gen_coeff=0.05,
                        cooling_coeff=1.0, ambient_temp=280.0),
        (x, p, x_global, t) -> begin
            v   = x_global.aircraft.v
            rpm = x_global.propulsion.rpm
            heat_in  = p.heat_gen_coeff * rpm^2
            heat_out = p.cooling_coeff * v * (x.temp - p.ambient_temp)
            dtemp = (heat_in - heat_out) / p.thermal_mass
            return [dtemp]
        end)

    return model
end

# ─────────────────────────────────────────────────────────────────────────────
# 1. Core: MonolithicModel construction
# ─────────────────────────────────────────────────────────────────────────────
@testset "Core: MonolithicModel construction" begin
    model = build_test_model()

    @test model.state !== nothing
    @test model.params !== nothing
    @test length(model.components) == 4
    @test haskey(model.components, :aircraft)
    @test haskey(model.components, :structures)
    @test haskey(model.components, :propulsion)
    @test haskey(model.components, :thermal)
end

# ─────────────────────────────────────────────────────────────────────────────
# 2. Core: state vector shape & mass matrix
# ─────────────────────────────────────────────────────────────────────────────
@testset "Core: state vector shape and mass matrix" begin
    model = build_test_model()

    # aircraft(3) + structures(1) + propulsion(1) + thermal(1) = 6 states
    @test length(model.state) == 6
    @test length(model.mass_diag) == 6

    # structures is algebraic → mass_diag entry = 0
    ax = getaxes(model.state)[1]
    struct_idx = ax[:structures].idx
    @test all(model.mass_diag[struct_idx] .== 0.0)

    # aircraft states are differential → mass_diag = 1
    aircraft_idx = ax[:aircraft].idx
    @test all(model.mass_diag[aircraft_idx] .== 1.0)
end

# ─────────────────────────────────────────────────────────────────────────────
# 3. Core: ComponentVector name registration
# ─────────────────────────────────────────────────────────────────────────────
@testset "Core: variable name registration" begin
    model = build_test_model()

    @test model.var_names[:aircraft]   == ["v", "gamma", "h"]
    @test model.var_names[:structures] == ["delta"]
    @test model.var_names[:propulsion] == ["rpm"]
    @test model.var_names[:thermal]    == ["temp"]
end

# ─────────────────────────────────────────────────────────────────────────────
# 4. Core: global_dynamics! evaluation
# ─────────────────────────────────────────────────────────────────────────────
@testset "Core: global_dynamics! evaluation" begin
    model = build_test_model()
    dx = similar(model.state)
    global_dynamics!(dx, model.state, model.params, 0.0, model)

    # Should produce finite, non-NaN residuals
    @test all(isfinite, dx)
    @test !any(isnan, dx)
end

@testset "Core: evaluation-scoped cache" begin
    model = MonolithicModel()
    calls = Ref(0)
    cached_logic = (x, p, x_global, t, cache) -> begin
        shared = get_or_compute!(cache, :shared_value) do
            calls[] += 1
            x_global.first.x + x_global.second.x
        end
        [shared]
    end
    add_component!(model, :first, ComponentVector(x=1.0), ComponentVector(),
        cached_logic; uses_cache=true)
    add_component!(model, :second, ComponentVector(x=2.0), ComponentVector(),
        cached_logic; uses_cache=true)

    dx = similar(model.state)
    cmodel = CoupledModels.compile_model(model)
    global_dynamics!(dx, model.state, model.params, 0.0, cmodel)
    @test calls[] == 1
    @test dx.first.x == 3.0
    @test dx.second.x == 3.0

    global_dynamics!(dx, model.state, model.params, 0.0, cmodel)
    @test calls[] == 2
end

@testset "Core: persistent cache scope" begin
    model = MonolithicModel()
    calls = Ref(0)
    # Persistent entry depends on a parameter only (like design-dependent geometry).
    logic = (x, p, x_global, t, cache) -> begin
        v = get_or_compute_persistent!(cache, :geom) do
            calls[] += 1
            p.scale * 10.0
        end
        [x.x - v]
    end
    add_component!(model, :c, ComponentVector(x=0.0), ComponentVector(scale=1.0),
        logic; uses_cache=true)
    cmodel = CoupledModels.compile_model(model)
    dx = similar(model.state)

    # Reused across repeated primal evaluations at fixed parameters.
    global_dynamics!(dx, model.state, model.params, 0.0, cmodel)
    global_dynamics!(dx, model.state, model.params, 0.0, cmodel)
    @test calls[] == 1
    @test dx.c.x == -10.0

    # A parameter change invalidates the persistent entry.
    p2 = ComponentArray(c = ComponentVector(scale = 2.0))
    global_dynamics!(dx, model.state, p2, 0.0, cmodel)
    @test calls[] == 2
    @test dx.c.x == -20.0

    # Dual (non-primal) evaluations bypass the persistent scope, so a design-parameter
    # derivative still flows through the recomputed value instead of a stale stored one.
    dresid_dscale = ForwardDiff.derivative(3.0) do s
        ps = ComponentArray(c = ComponentVector(scale = s))
        xd = ComponentArray(eltype(s).(Vector(model.state)), getaxes(model.state)...)
        d  = similar(xd)
        global_dynamics!(d, xd, ps, 0.0, cmodel)
        d.c.x
    end
    @test dresid_dscale ≈ -10.0
end

# ─────────────────────────────────────────────────────────────────────────────
# 5. Core: get_jacobian (ForwardDiff)
# ─────────────────────────────────────────────────────────────────────────────
@testset "Core: get_jacobian vs FiniteDiff" begin
    model = build_test_model()
    J_ad = get_jacobian(model)

    f! = (dx, x) -> begin
        x_cv = ComponentArray(x, getaxes(model.state)...)
        dx_cv = similar(x_cv)
        global_dynamics!(dx_cv, x_cv, model.params, 0.0, model)
        dx .= Vector(dx_cv)
        nothing
    end
    J_fd = FiniteDiff.finite_difference_jacobian(
        x -> (dx = similar(x); f!(dx, x); dx),
        Vector(model.state))

    @test norm(J_ad .- J_fd, Inf) < 1e-4
end

# ─────────────────────────────────────────────────────────────────────────────
# 6. Core: convert_model
# ─────────────────────────────────────────────────────────────────────────────
@testset "Core: convert_model" begin
    model = build_test_model()
    m32 = convert_model(model, Float32)

    @test eltype(m32.state)  == Float32
    @test eltype(m32.params) == Float32
    # Components and topology are shared (same Dict reference)
    @test m32.components === model.components
    @test length(m32.state) == length(model.state)
end

# ─────────────────────────────────────────────────────────────────────────────
# 6b. Core: coupling / sparsity helpers
# ─────────────────────────────────────────────────────────────────────────────
@testset "Core: active_state_indices & couples" begin
    model = build_test_model()
    J  = get_jacobian(model)
    n  = length(model.state)
    ax = getaxes(model.state)[1]

    # Matrix overload matches the previous inline computation.
    expected = findall([any(j -> abs(J[j, i]) > 0.0, 1:n) for i in 1:n])
    @test CoupledModels.active_state_indices(J) == expected

    # A NaN entry keeps its state active, so the solve fails visibly.
    @test CoupledModels.active_state_indices([NaN 0.0; 0.0 0.0]) == [1]

    # Model overload agrees with the matrix overload.
    @test CoupledModels.active_state_indices(model) == expected

    # Altitude h (aircraft state 3) is a pure integrator: no feedback into any
    # residual, so it must be excluded from the active set.
    h_idx = ax[:aircraft].idx[3]
    @test !(h_idx in CoupledModels.active_state_indices(J))

    # couples: structures.delta feeds the aircraft residuals (CL depends on delta).
    @test CoupledModels.couples(J, ax[:aircraft].idx, ax[:structures].idx)
    # thermal does not feed back into structures (structures depends only on v).
    @test !CoupledModels.couples(J, ax[:structures].idx, ax[:thermal].idx)
end

# ─────────────────────────────────────────────────────────────────────────────
# 7. Solvers: solve_steady_state_monolithic
# ─────────────────────────────────────────────────────────────────────────────
@testset "Solvers: solve_steady_state_monolithic" begin
    model = build_test_model()
    sol = solve_steady_state_monolithic(model)

    # Solver must report success
    @test sol.retcode == Optimization.ReturnCode.Success

    # Active residuals (excluding pure-integrator h) should be near zero
    J_full = get_jacobian(model)
    n = length(model.state)
    active_idx = findall([any(j -> abs(J_full[j,i]) > 0.0, 1:n) for i in 1:n])

    dx = similar(model.state)
    global_dynamics!(dx, model.state, model.params, 0.0, model)
    @test norm(Vector(dx)[active_idx], Inf) < 1e-6
end

# ─────────────────────────────────────────────────────────────────────────────
# 8. Solvers: solve_steady_state_nlbgs
# ─────────────────────────────────────────────────────────────────────────────
@testset "Solvers: solve_steady_state_nlbgs" begin
    model = build_test_model()
    # Start from a slightly perturbed initial state
    model.state.aircraft.v     = 105.0
    model.state.propulsion.rpm = 310.0
    sol = solve_steady_state_nlbgs(model; maxiter=200, tol=1e-5)

    @test all(isfinite, sol.u)
    @test sol.u == model.state
    # The retcode must agree with the residual actually reached.
    @test (sol.retcode == ReturnCode.Success) == (sol.residual < 1e-5)
end

# ─────────────────────────────────────────────────────────────────────────────
# 8b. Solvers: solve_steady_state_schur (nonlinear Schur complement)
# ─────────────────────────────────────────────────────────────────────────────
@testset "Solvers: solve_steady_state_schur" begin
    # Reference equilibrium from the monolithic solve.
    model_mono = build_test_model()
    solve_steady_state_monolithic(model_mono)

    # Eliminate the tightly-coupled propulsion+thermal block as the inner system;
    # aircraft (v, gamma) and structures (delta) form the retained outer block.
    model = build_test_model()
    outer_sol = solve_steady_state_schur(model, (:propulsion, :thermal))

    @test outer_sol.retcode == ReturnCode.Success

    # Full active residuals at the returned state must be near zero.
    active_idx = CoupledModels.active_state_indices(model)
    dx = similar(model.state)
    global_dynamics!(dx, model.state, model.params, 0.0, model)
    @test norm(Vector(dx)[active_idx], Inf) < 1e-6

    # Must reach the same equilibrium as the monolithic solve.
    @test isapprox(Vector(model.state), Vector(model_mono.state); rtol = 1e-5)

    # A single-component inner block works and agrees too.
    model2 = build_test_model()
    solve_steady_state_schur(model2, :structures)
    @test isapprox(Vector(model2.state), Vector(model_mono.state); rtol = 1e-5)

    # Partition validation.
    @test_throws ArgumentError solve_steady_state_schur(build_test_model(), :nonexistent)
    # Covering every active state leaves no outer block.
    @test_throws ArgumentError solve_steady_state_schur(
        build_test_model(), (:aircraft, :structures, :propulsion, :thermal))
end

# ─────────────────────────────────────────────────────────────────────────────
# 8c. Analytical solutions: small coupled models with known closed-form answers
# ─────────────────────────────────────────────────────────────────────────────
# The canonical aircraft model above has no closed form, so the solver tests can
# only check residuals and cross-agreement. Here each solver is instead checked
# against an exact, hand-derived solution on a minimal 2-component coupled model.

# Linear coupled steady state:
#   da/dt = -a + c1 + k1*b ,  db/dt = -b + c2 + k2*a
# Root:  a* = (c1 + k1*c2)/(1 - k1*k2) ,  b* = (c2 + k2*c1)/(1 - k1*k2).
# With c1=1, c2=2, k1=0.5, k2=0.4 (k1*k2=0.2<1 ⇒ Gauss-Seidel contracts):
#   a* = 2.5 , b* = 3.0.
function build_linear_coupled_model()
    m = MonolithicModel()
    add_component!(m, :compA, ComponentVector(a=0.0), ComponentVector(c1=1.0, k1=0.5),
        (x, p, xg, t) -> [-x.a + p.c1 + p.k1 * xg.compB.b])
    add_component!(m, :compB, ComponentVector(b=0.0), ComponentVector(c2=2.0, k2=0.4),
        (x, p, xg, t) -> [-x.b + p.c2 + p.k2 * xg.compA.a])
    return m
end

# Nonlinear coupled steady state:
#   R_a = a^2 - b - 1 = 0 ,  R_b = a*b - 6 = 0  ⇒  unique root (a*, b*) = (2, 3).
function build_nonlinear_coupled_model()
    m = MonolithicModel()
    add_component!(m, :compA, ComponentVector(a=1.0), ComponentVector(),
        (x, p, xg, t) -> [x.a^2 - xg.compB.b - 1.0])
    add_component!(m, :compB, ComponentVector(b=1.0), ComponentVector(),
        (x, p, xg, t) -> [xg.compA.a * x.b - 6.0])
    return m
end

@testset "Analytical: linear coupled steady state" begin
    a_star, b_star = 2.5, 3.0

    m = build_linear_coupled_model()
    solve_steady_state_monolithic(m)
    @test isapprox(m.state.compA.a, a_star; atol=1e-6)
    @test isapprox(m.state.compB.b, b_star; atol=1e-6)

    m = build_linear_coupled_model()
    solve_steady_state_nlbgs(m; maxiter=200, tol=1e-8)
    @test isapprox(m.state.compA.a, a_star; atol=1e-6)
    @test isapprox(m.state.compB.b, b_star; atol=1e-6)

    m = build_linear_coupled_model()
    solve_steady_state_schur(m, :compA)   # eliminate a; solve reduced system in b
    @test isapprox(m.state.compA.a, a_star; atol=1e-6)
    @test isapprox(m.state.compB.b, b_star; atol=1e-6)
end

@testset "Analytical: nonlinear coupled steady state" begin
    a_star, b_star = 2.0, 3.0

    m = build_nonlinear_coupled_model()
    solve_steady_state_monolithic(m)
    @test isapprox(m.state.compA.a, a_star; atol=1e-6)
    @test isapprox(m.state.compB.b, b_star; atol=1e-6)

    m = build_nonlinear_coupled_model()
    solve_steady_state_nlbgs(m; maxiter=500, tol=1e-9)
    @test isapprox(m.state.compA.a, a_star; atol=1e-6)
    @test isapprox(m.state.compB.b, b_star; atol=1e-6)

    # Schur eliminates the nonlinear a-block: inner solve a = sqrt(b+1), outer
    # Newton drives the reduced residual b*sqrt(b+1) - 6 = 0 to b* = 3.
    m = build_nonlinear_coupled_model()
    solve_steady_state_schur(m, :compA)
    @test isapprox(m.state.compA.a, a_star; atol=1e-6)
    @test isapprox(m.state.compB.b, b_star; atol=1e-6)
end

@testset "Solvers: NLBGS retcode" begin
    m = build_linear_coupled_model()
    sol = solve_steady_state_nlbgs(m; maxiter=200, tol=1e-8)
    @test sol.retcode == ReturnCode.Success
    @test sol.residual < 1e-8
    @test sol.iterations < 200

    m = build_linear_coupled_model()
    sol = @test_logs (:warn, r"did not converge") solve_steady_state_nlbgs(m; maxiter=1, tol=1e-12)
    @test sol.retcode == ReturnCode.MaxIters
    @test sol.iterations == 1
end

@testset "Solvers: NLBGS holds pure integrators" begin
    # dh/dt = v is a pure integrator: h enters no residual, so it must not move
    # and its nonzero rate must not block convergence.
    m = MonolithicModel()
    add_component!(m, :body, ComponentVector(h=7.0, v=1.0), ComponentVector(),
        (x, p, xg, t) -> [x.v, xg.ctrl.u - x.v])
    add_component!(m, :ctrl, ComponentVector(u=0.0), ComponentVector(),
        (x, p, xg, t) -> [3.0 - x.u])
    sol = solve_steady_state_nlbgs(m; maxiter=50, tol=1e-10)
    @test sol.retcode == ReturnCode.Success
    @test m.state.body.h == 7.0
    @test isapprox(m.state.body.v, 3.0; atol=1e-8)
end

@testset "Solvers: NLBGS with the persistent cache" begin
    m = MonolithicModel()
    # A persistent work buffer: a Dual pass must get its own, not the real-valued one.
    add_component!(m, :compA, ComponentVector(a=1.0), ComponentVector(k=2.0),
        (x, p, xg, t, cache) -> begin
            buf = get_or_compute_persistent!(() -> zeros(eltype(x), 1), cache, :buf)
            buf[1] = p.k^2 - x.a * xg.compB.b
            [buf[1]]
        end; uses_cache=true)
    add_component!(m, :compB, ComponentVector(b=1.0), ComponentVector(),
        (x, p, xg, t) -> [2.0 - x.b])
    sol = solve_steady_state_nlbgs(m; maxiter=50, tol=1e-10)
    @test sol.retcode == ReturnCode.Success
    @test isapprox(m.state.compA.a, 2.0; atol=1e-8)
end

@testset "Core: residual length is checked" begin
    m = MonolithicModel()
    add_component!(m, :comp, ComponentVector(a=1.0, b=2.0, c=3.0), ComponentVector(),
        (x, p, xg, t) -> [-x.a])
    dx = similar(m.state)
    @test_throws DimensionMismatch global_dynamics!(dx, m.state, m.params, 0.0, m)
    @test_throws DimensionMismatch get_jacobian(m)
end

@testset "Analytical: coupled linear ODE (solve_system)" begin
    # da/dt = -2a + b , db/dt = a - 2b  (eigenvalues -1, -3).
    # With a(0)=2, b(0)=0:  a(t) = e^{-t} + e^{-3t} , b(t) = e^{-t} - e^{-3t}.
    m = MonolithicModel()
    add_component!(m, :compA, ComponentVector(a=2.0), ComponentVector(),
        (x, p, xg, t) -> [-2.0 * x.a + xg.compB.b])
    add_component!(m, :compB, ComponentVector(b=0.0), ComponentVector(),
        (x, p, xg, t) -> [xg.compA.a - 2.0 * x.b])

    tf  = 1.0
    sol = solve_system(m, (0.0, tf); reltol=1e-10, abstol=1e-10)
    @test sol.retcode == ReturnCode.Success

    a_exact = exp(-tf) + exp(-3tf)
    b_exact = exp(-tf) - exp(-3tf)
    uend = sol.u[end]
    @test isapprox(uend.compA.a, a_exact; atol=1e-6)
    @test isapprox(uend.compB.b, b_exact; atol=1e-6)
end

# ─────────────────────────────────────────────────────────────────────────────
# 9. Solvers: solve_system (transient ODE)
# ─────────────────────────────────────────────────────────────────────────────
@testset "Solvers: solve_system (transient)" begin
    model = build_test_model()
    solve_steady_state_monolithic(model)

    # Apply a small perturbation and integrate forward
    model.state.aircraft.v     += 3.0
    model.state.aircraft.gamma += 0.05

    sol = solve_system(model, (0.0, 10.0); reltol=1e-4, abstol=1e-4)

    @test sol.retcode == ReturnCode.Success
    @test length(sol.t) > 1
    # Solution should remain finite over the whole interval
    @test all(all(isfinite, u) for u in sol.u)
end

@testset "Solvers: solve_system uses the current-state Jacobian" begin
    # Stiff van der Pol: a Jacobian frozen at the initial state costs a
    # Rosenbrock method an order of magnitude more steps.
    mu = 100.0
    m = MonolithicModel()
    add_component!(m, :osc, ComponentVector(y=2.0, w=0.0), ComponentVector(),
        (x, p, xg, t) -> [x.w, mu * ((1 - x.y^2) * x.w - x.y)])
    sol = solve_system(m, (0.0, 100.0); alg=Rodas5P(), reltol=1e-6, abstol=1e-6)

    vdp!(du, u, p, t) = (du[1] = u[2]; du[2] = mu * ((1 - u[1]^2) * u[2] - u[1]); nothing)
    ref = solve(ODEProblem(vdp!, [2.0, 0.0], (0.0, 100.0)), Rodas5P(); reltol=1e-6, abstol=1e-6)

    @test sol.retcode == ReturnCode.Success
    @test sol.stats.naccept <= 2 * ref.stats.naccept
    @test isapprox(sol.u[end].osc.y, ref.u[end][1]; rtol=1e-3)
end

# ─────────────────────────────────────────────────────────────────────────────
# 10. Optimization: solve_optimization (MDF + adjoint)
# ─────────────────────────────────────────────────────────────────────────────
@testset "Optimization: solve_optimization (MDF)" begin
    model = build_test_model()
    solve_steady_state_monolithic(model)

    obj_fn  = (x, p) -> x.structures.delta
    cons_fn = (x, p) -> [x.aircraft.v - 80.0]

    p_opt_init   = ComponentVector(k_flex = model.params.structures.k_flex)
    p_const_opt  = copy(model.params)
    upd! = (p_full, p_cv) -> (p_full.structures.k_flex = p_cv.k_flex)

    opt_sol = solve_optimization(
        model, obj_fn, p_opt_init;
        lb             = [1e-8],
        ub             = [1e-4],
        cons_fn        = cons_fn,
        lcons          = [0.0],
        ucons          = [Inf],
        p_const        = p_const_opt,
        update_params! = upd!,
    )

    @test opt_sol.retcode == ReturnCode.Success
    k_opt = opt_sol.u[1]
    # Optimizer drives k_flex toward the lower bound (minimizing deflection);
    # allow a small numerical tolerance below the declared lb.
    @test k_opt > 0.0
    @test k_opt <= 1e-4 + 1e-6
    # Minimum k_flex → minimum deflection, so optimal should be well below initial
    @test k_opt < model.params.structures.k_flex * 10
end

# ─────────────────────────────────────────────────────────────────────────────
# 11. Optimization: solve_optimization_sand
# ─────────────────────────────────────────────────────────────────────────────
@testset "Optimization: solve_optimization_sand" begin
    model = build_test_model()
    solve_steady_state_monolithic(model)

    x_trim = copy(model.state)
    p_const_sand = copy(model.params)

    p_opt_init = ComponentVector(k_flex  = model.params.structures.k_flex,
                                 throttle = model.params.propulsion.throttle)
    upd! = (p_full, p_cv) -> begin
        p_full.structures.k_flex    = p_cv.k_flex
        p_full.propulsion.throttle  = p_cv.throttle
    end

    obj_fn = (x, p) -> x.structures.delta + (x.aircraft.v - 100.0)^2

    sand_result = solve_optimization_sand(
        model, obj_fn, p_opt_init, x_trim;
        lb             = [1e-8, 0.5],
        ub             = [1e-4, 1.5],
        p_const        = p_const_sand,
        update_params! = upd!,
    )

    # Named-field access on the SANDResult struct.
    @test sand_result isa SANDResult
    @test sand_result.sol.retcode == ReturnCode.Success
    @test length(sand_result.sol.u) == length(p_opt_init) + length(sand_result.active_idx)

    # Positional destructuring remains supported for backward compatibility.
    sol_sand, active_idx, opt_axes, state_axes = sand_result
    @test sol_sand === sand_result.sol
    @test active_idx == sand_result.active_idx
    @test opt_axes === sand_result.opt_axes
    @test state_axes === sand_result.state_axes
end

# ─────────────────────────────────────────────────────────────────────────────
# 11b. Optimization: implicit-adjoint sensitivity vs finite difference
# ─────────────────────────────────────────────────────────────────────────────
# Independent correctness check of the equilibrium sensitivity dx*/dp that the
# MDF adjoint relies on: build the same ImplicitFunction `solve_optimization`
# uses and compare its Jacobian (AD through the implicit-function theorem) to a
# finite difference of the fully-converged forward solve.
@testset "Optimization: implicit sensitivity vs finite difference" begin
    model = build_test_model()
    solve_steady_state_monolithic(model)

    state_axes   = getaxes(model.state)
    p_opt_init   = ComponentVector(k_flex = model.params.structures.k_flex)
    opt_axes     = getaxes(p_opt_init)
    cmodel       = CoupledModels.compile_model(model)
    active_idx   = CoupledModels.active_state_indices(cmodel)
    x0_full_base = Vector(model.state)
    p_const      = copy(model.params)
    upd!         = (p_full, p_cv) -> (p_full.structures.k_flex = p_cv.k_flex)

    # Converge the equilibrium and return the active-state solution.
    function forward_active(p_opt_vec)
        m = convert_model(model, eltype(p_opt_vec))
        p_full = eltype(p_opt_vec).(p_const)
        upd!(p_full, ComponentArray(p_opt_vec, opt_axes...))
        m.params = p_full
        solve_steady_state_monolithic(m; reltol=1e-12, abstol=1e-12)
        return Vector(m.state)[active_idx]
    end

    solver     = (p_opt_vec, args...) -> (forward_active(p_opt_vec), nothing)
    conditions = (p_opt_vec, x_active, _z, args...) -> begin
        S = promote_type(eltype(x_active), eltype(p_opt_vec))
        x_full = S.(x0_full_base); x_full[active_idx] .= x_active
        x_cv   = ComponentArray(x_full, state_axes...)
        p_full = S.(p_const)
        upd!(p_full, ComponentArray(S.(p_opt_vec), opt_axes...))
        dx_cv  = similar(x_cv)
        global_dynamics!(dx_cv, x_cv, p_full, 0.0, cmodel)
        return Vector(dx_cv)[active_idx]
    end
    implicit = ImplicitFunction(solver, conditions;
                                linear_solver  = IterativeLinearSolver(),
                                representation = OperatorRepresentation(),
                                backends       = (; x = AutoForwardDiff(), y = AutoForwardDiff()))

    p0   = [5e-7]
    J_ad = DifferentiationInterface.jacobian(p -> implicit(p)[1], AutoForwardDiff(), p0)
    J_fd = FiniteDiff.finite_difference_jacobian(forward_active, p0, Val{:central})

    @test size(J_ad) == size(J_fd)
    @test isapprox(J_ad, J_fd; rtol = 1e-4)
end

# ─────────────────────────────────────────────────────────────────────────────
# 11c. Optimization: matrix-free and direct IFT linear solvers agree
# ─────────────────────────────────────────────────────────────────────────────
# The default adjoint solves the implicit-function-theorem system matrix-free
# (OperatorRepresentation + IterativeLinearSolver). A dense DirectLinearSolver on
# a MatrixRepresentation must reach the same optimum.
@testset "Optimization: MDF matrix-free and direct solvers agree" begin
    obj_fn  = (x, p) -> x.structures.delta
    cons_fn = (x, p) -> [x.aircraft.v - 80.0]

    function run_mdf(; kwargs...)
        model = build_test_model()
        solve_steady_state_monolithic(model)
        upd! = (p_full, p_cv) -> (p_full.structures.k_flex = p_cv.k_flex)
        solve_optimization(
            model, obj_fn, ComponentVector(k_flex = model.params.structures.k_flex);
            lb             = [1e-8],
            ub             = [1e-4],
            cons_fn        = cons_fn,
            lcons          = [0.0],
            ucons          = [Inf],
            p_const        = copy(model.params),
            update_params! = upd!,
            kwargs...,
        )
    end

    sol_iter = run_mdf()                                              # default: matrix-free
    sol_dir  = run_mdf(; representation = MatrixRepresentation(),
                          linear_solver  = DirectLinearSolver())      # dense direct solve

    @test sol_iter.retcode == ReturnCode.Success
    @test sol_dir.retcode  == ReturnCode.Success
    @test isapprox(sol_iter.u[1], sol_dir.u[1]; rtol = 1e-6)
end

# ─────────────────────────────────────────────────────────────────────────────
# 11d. Analytical solutions: optimization with a closed-form optimum
# ─────────────────────────────────────────────────────────────────────────────
# Minimal coupled model whose equilibrium is a closed-form function of the single
# design variable `p_des`:
#   a = p_des + k1*b ,  b = k2*a  ⇒  a*(p) = p/(1 - k1 k2) = 1.25 p , b*(p) = 0.5 p
# (k1=0.5, k2=0.4). This makes the design optimum exact and hand-checkable, unlike
# the aircraft model above where only convergence/agreement can be asserted.
function build_opt_analytical_model()
    m = MonolithicModel()
    add_component!(m, :compA, ComponentVector(a=0.0), ComponentVector(p_des=1.0, k1=0.5),
        (x, p, xg, t) -> [-x.a + p.p_des + p.k1 * xg.compB.b])
    add_component!(m, :compB, ComponentVector(b=0.0), ComponentVector(k2=0.4),
        (x, p, xg, t) -> [-x.b + p.k2 * xg.compA.a])
    return m
end

@testset "Analytical: MDF optimization (unconstrained)" begin
    # min (a* - 2.5)^2 with a*(p) = 1.25 p  ⇒  p* = 2.0 , obj* = 0.
    model = build_opt_analytical_model()
    solve_steady_state_monolithic(model)
    upd! = (p_full, p_cv) -> (p_full.compA.p_des = p_cv.p_des)

    sol = solve_optimization(
        model, (x, p) -> (x.compA.a - 2.5)^2, ComponentVector(p_des = 1.0);
        lb             = [0.0],
        ub             = [10.0],
        p_const        = copy(model.params),
        update_params! = upd!,
    )

    @test sol.retcode == ReturnCode.Success
    @test isapprox(sol.u[1], 2.0; atol = 1e-4)   # p* = 2
    @test isapprox(sol.objective, 0.0; atol = 1e-6)
end

@testset "Analytical: MDF optimization (active constraint)" begin
    # min a* = 1.25 p  s.t.  b* = 0.5 p ≥ 1  ⇒  p* = 2.0 (constraint binding),
    # a* = 2.5 = obj*.
    model = build_opt_analytical_model()
    solve_steady_state_monolithic(model)
    upd! = (p_full, p_cv) -> (p_full.compA.p_des = p_cv.p_des)

    sol = solve_optimization(
        model, (x, p) -> x.compA.a, ComponentVector(p_des = 1.0);
        lb             = [0.0],
        ub             = [10.0],
        cons_fn        = (x, p) -> [x.compB.b],
        lcons          = [1.0],
        ucons          = [Inf],
        p_const        = copy(model.params),
        update_params! = upd!,
    )

    @test sol.retcode == ReturnCode.Success
    @test isapprox(sol.u[1], 2.0; atol = 1e-4)      # p* pushed to the constraint
    @test isapprox(sol.objective, 2.5; atol = 1e-4) # a* = 1.25 p* = 2.5
end

@testset "Analytical: SAND optimization" begin
    # Same objective as the unconstrained MDF case, but with the residuals enforced
    # as equality constraints and x treated as optimizer variables. The optimum is
    # the full analytical equilibrium: p* = 2.0 , a* = 2.5 , b* = 1.0.
    model = build_opt_analytical_model()
    solve_steady_state_monolithic(model)
    upd! = (p_full, p_cv) -> (p_full.compA.p_des = p_cv.p_des)

    result = solve_optimization_sand(
        model, (x, p) -> (x.compA.a - 2.5)^2,
        ComponentVector(p_des = 1.0), copy(model.state);
        lb             = [0.0],
        ub             = [10.0],
        p_const        = copy(model.params),
        update_params! = upd!,
    )

    @test result.sol.retcode == ReturnCode.Success
    # z = [p_des ; x_active], with active states ordered [a, b].
    @test result.active_idx == [1, 2]
    @test isapprox(result.sol.u[1], 2.0; atol = 1e-4)   # p*
    @test isapprox(result.sol.u[2], 2.5; atol = 1e-4)   # a*
    @test isapprox(result.sol.u[3], 1.0; atol = 1e-4)   # b*
end

@testset "SAND: cons_fn requires constraint bounds" begin
    model = build_opt_analytical_model()
    solve_steady_state_monolithic(model)
    @test_throws ArgumentError solve_optimization_sand(
        model, (x, p) -> x.compA.a,
        ComponentVector(p_des = 1.0), copy(model.state);
        cons_fn        = (x, p) -> [x.compB.b - 1.0],
        update_params! = (p_full, p_cv) -> (p_full.compA.p_des = p_cv.p_des),
    )
end

# ─────────────────────────────────────────────────────────────────────────────
# 12. Visualization: generate_xdsm (smoke test — runs without error)
# ─────────────────────────────────────────────────────────────────────────────
@testset "Visualization: generate_xdsm" begin
    model = build_test_model()

    # Capture stdout with a full Pipe (Julia 1.12 compatible)
    pipe = Pipe()
    Base.link_pipe!(pipe; reader_supports_async=true, writer_supports_async=true)

    redirect_stdout(pipe.in) do
        generate_xdsm(model)
    end
    close(pipe.in)
    output = read(pipe.out, String)
    close(pipe.out)

    @test occursin("XDSM", output)
    @test occursin("aircraft", output)
    @test occursin("thermal",  output)
end
