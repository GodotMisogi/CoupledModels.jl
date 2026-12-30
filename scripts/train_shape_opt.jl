# Maximum simple script to demonstrate CoupledModels.jl for a train shape optimization

using Pkg
Pkg.activate(@__DIR__) # Activate the scripts environment

using CoupledModels
using ComponentArrays
using LinearAlgebra
using Printf
using Optimization
using OptimizationIpopt
using ForwardDiff

# =============================================================================
# 1. Define Component Logic (Residual Functions)
# =============================================================================

# -- Geometry Component --
# Parameters: L (Length), W (Width), lnose (Nose Length)
# States: Volume, Area
function geometry_residuals(x, p, x_global, t)
    # Extract parameters
    L     = p.L
    W     = p.W
    lnose = p.lnose
    
    # Volume: Main body (box) + Nose (pyramid/cone approx)
    # Assumes square cross-section WxW
    vol_calc = (L - lnose) * W^2 + (1.0/3.0) * lnose * W^2
    
    # Cross-sectional Area
    area_calc = W^2
    
    # Residuals: calculated_value - state_variable = 0
    # or state_variable - calculated_value = 0 (convention: R(x) = 0)
    return [
        x.Volume - vol_calc,
        x.Area - area_calc
    ]
end

# -- Aerodynamics Component --
# Parameters: rho, V, L, W, lnose
# States: Cd, Drag
# Inputs (coupled): Area (from geometry)
function aero_residuals(x, p, x_global, t)
    # Constants
    rho = p.rho
    V   = p.V
    
    # Shape parameters (duplicated from geometry for simplicity)
    L     = p.L
    W     = p.W
    lnose = p.lnose
    
    # Coupling: Get Area from Geometry component
    area = x_global.geometry.Area
    
    # Empirical Drag Model (Toy)
    # Base Cd
    cd0 = 0.3
    # Fineness ratio L/W reduces drag (friction < pressure benefit in this regime)
    fineness = L / W 
    # Nose sharpness lnose/W reduces drag
    noseness = lnose / W
    
    # Simple form: Cd = Cd0 + k1 * (1/fineness) - k2 * noseness
    # Note: This is a purely hypothetical model for demonstration
    cd_calc = cd0 + 1.0/fineness - 0.05 * noseness
    
    # Ensure non-negative Cd roughly
    cd_calc = max(cd_calc, 0.05)
    
    # Drag Force: D = 0.5 * rho * V^2 * A * Cd
    q = 0.5 * rho * V^2
    drag_calc = q * area * cd_calc
    
    return [
        x.Cd - cd_calc,
        x.Drag - drag_calc
    ]
end

# -- Performance Component --
# Parameters: V
# States: Power
# Inputs (coupled): Drag (from aerodynamics)
function perf_residuals(x, p, x_global, t)
    V = p.V
    
    # Coupling
    drag = x_global.aerodynamics.Drag
    
    power_calc = drag * V
    
    return [
        x.Power - power_calc
    ]
end

# =============================================================================
# 2. Build the Monolithic Model
# =============================================================================

function build_train_model()
    model = MonolithicModel()
    
    # Geometry Init
    x0_geom = ComponentVector(Volume=500.0, Area=10.0)
    p0_geom = ComponentVector(L=50.0, W=3.0, lnose=2.0)
    add_component!(model, :geometry, x0_geom, p0_geom, geometry_residuals)
    
    # Aerodynamics Init
    x0_aero = ComponentVector(Cd=0.3, Drag=10000.0)
    p0_aero = ComponentVector(rho=1.225, V=60.0, L=50.0, W=3.0, lnose=2.0)
    add_component!(model, :aerodynamics, x0_aero, p0_aero, aero_residuals)
    
    # Performance Init
    x0_perf = ComponentVector(Power=600000.0)
    p0_perf = ComponentVector(V=60.0)
    add_component!(model, :performance, x0_perf, p0_perf, perf_residuals)
    
    return model
end

# =============================================================================
# 3. Optimization Setup
# =============================================================================

function train_shape_optimization()
    println("Building model...")
    model = build_train_model()
    
    # Visualize connectivity
    generate_xdsm(model)
    
    # Define optimization variables (Design vector)
    p_opt_init = ComponentVector(L=50.0, W=3.0, lnose=2.0)
    
    # Bounds for design variables [L, W, lnose]
    lb = [20.0, 2.5, 0.5]
    ub = [100.0, 4.0, 10.0]
    
    # Objective function: Minimize Power
    # x: converged global state
    # p: full global parameter vector
    function obj_fn(x, p)
        # We want to minimize Power
        # We also might want to normalize it scaling
        return x.performance.Power / 1e5
    end
    
    # Constraints: Volume >= 400 m^3
    function cons_fn(x, p)
        return [
            x.geometry.Volume / 100.0 # Scaled for numerics
        ]
    end
    
    # Constraint bounds (Vol >= 400 -> Vol/100 >= 4)
    lcons = [4.0]
    ucons = [Inf]
    
    # Parameter update function
    # Maps optimizer's design vars (p_opt) to the physics model's parameters (p_full)
    function update_params!(p_full, p_opt)
        # Unpack design vars
        L, W, lnose = p_opt.L, p_opt.W, p_opt.lnose
        
        # Update Geometry params
        p_full.geometry.L = L
        p_full.geometry.W = W
        p_full.geometry.lnose = lnose
        
        # Update Aero params
        p_full.aerodynamics.L = L
        p_full.aerodynamics.W = W
        p_full.aerodynamics.lnose = lnose
        
        # Performance params (V) are constant, untouched
    end
    
    println("\nStarting Optimization (Minimize Power, s.t. Volume >= 400)...")
    
    sol = solve_optimization(
        model, obj_fn, p_opt_init;
        lb = lb, ub = ub,
        cons_fn = cons_fn, lcons = lcons, ucons = ucons,
        update_params! = update_params!,
        opt_alg = IpoptOptimizer(; hessian_approximation = "limited-memory"),
        maxiters = 100
    )
    
    println("\n=== Optimization Results ===")
    p_opt_final = sol.u
    println("Final Design Variables:")
    
    # Re-wrap the solution vector into a ComponentVector
    p_opt_final_cv = ComponentVector(p_opt_final, getaxes(p_opt_init))
    display(p_opt_final_cv)
    
    # Re-run model to get final states
    p_final = deepcopy(model.params)
    update_params!(p_final, p_opt_final_cv)
    
    # Update model parameters
    model.params = p_final
    
    # Solve steady state
    x_final = solve_steady_state_monolithic(model)
    
    println("\nFinal System State:")
    display(x_final)
    
    println("\nConstraints Check:")
    x_final_cv = ComponentVector(x_final.u, getaxes(model.state))
    vol = x_final_cv.geometry.Volume
    pow = x_final_cv.performance.Power
    println("Volume: $vol m^3 (Target >= 400)")
    println("Power:  $(pow/1000) kW")
    
end

# Run
train_shape_optimization()
