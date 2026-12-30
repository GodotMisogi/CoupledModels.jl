## SAND Flight Dynamics Demo — simultaneous [k_flex, throttle] optimization
# Demonstrates the CoupledModels SAND (Simultaneous Analysis and Design) workflow:
#   1. Build the same 4-component model as mdf_flight_demo.jl
#   2. Trim with MDF to get a valid starting point
#   3. Run SAND optimization: minimize (δ + (v − v_tgt)²)  s.t.  v ≥ v_min, rpm ≥ rpm_min
#   4. Cross-check SAND result with an MDF trim
#   5. Save results via DrWatson

using DrWatson
@quickactivate

using CoupledModels
using OptimizationIpopt
using ComponentArrays
using Printf
using Plots

# ─────────────────────────────────────────────────────────────────────────────
# Problem parameters
# ─────────────────────────────────────────────────────────────────────────────
params = (
    k_flex_init    = 1e-6,
    throttle_init  = 1.0,
    v_min          = 80.0,
    rpm_min        = 100.0,
    residual_scale = 1.0,
)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Build model (identical to mdf_flight_demo.jl)
# ─────────────────────────────────────────────────────────────────────────────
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
    ComponentVector(k_flex=params.k_flex_init, rho=1.225, S_wing=50.0, CL0=0.5),
    (x, p, x_global, t) -> begin
        v = x_global.aircraft.v
        L_rigid = 0.5 * p.rho * v^2 * p.S_wing * p.CL0
        return [p.k_flex * L_rigid - x.delta]
    end;
    is_algebraic=true)

add_component!(model, :propulsion,
    ComponentVector(rpm=300.0),
    ComponentVector(inertia=5.0, throttle=params.throttle_init, max_torque=2000.0,
                    aero_load_coeff=0.05, temp_penalty=0.005),
    (x, p, x_global, t) -> begin
        v    = x_global.aircraft.v
        temp = x_global.thermal.temp
        temp_factor  = max(0.0, 1.0 - p.temp_penalty * max(0.0, temp - 320.0))
        motor_torque = p.max_torque * p.throttle * temp_factor
        aero_torque  = p.aero_load_coeff * (x.rpm^2 + v * x.rpm)
        return [(motor_torque - aero_torque) / p.inertia]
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
        return [(heat_in - heat_out) / p.thermal_mass]
    end)

# ─────────────────────────────────────────────────────────────────────────────
# 2. MDF trim (warm start for SAND)
# ─────────────────────────────────────────────────────────────────────────────
println("Trimming aircraft with MDF solver...")
solve_steady_state_monolithic(model)

@printf("MDF Trim — v=%.2f m/s, δ=%.4f m, RPM=%.1f rad/s, T=%.1f K\n",
        model.state.aircraft.v, model.state.structures.delta,
        model.state.propulsion.rpm, model.state.thermal.temp)

x_trim = copy(model.state)

# ─────────────────────────────────────────────────────────────────────────────
# 3. SAND optimization
# ─────────────────────────────────────────────────────────────────────────────
println("\nRunning SAND optimization: minimize (δ + (v − 100)²)  s.t.  v ≥ $(params.v_min), rpm ≥ $(params.rpm_min)")

p_const_sand = copy(model.params)
p_opt_init   = ComponentVector(k_flex   = model.params.structures.k_flex,
                                throttle = model.params.propulsion.throttle)
upd! = (p_full, p_cv) -> begin
    p_full.structures.k_flex   = p_cv.k_flex
    p_full.propulsion.throttle = p_cv.throttle
end

obj_fn    = (x, p) -> x.structures.delta + (x.aircraft.v - 100.0)^2
user_cons = (x, p) -> [x.aircraft.v - params.v_min,
                        x.propulsion.rpm - params.rpm_min]

sand_result = solve_optimization_sand(
    model, obj_fn, p_opt_init, x_trim;
    lb             = [1e-8,  0.5],
    ub             = [1e-4,  1.5],
    cons_fn        = user_cons,
    lcons          = [0.0, 0.0],
    ucons          = [Inf, Inf],
    p_const        = p_const_sand,
    update_params! = upd!,
    residual_scale = params.residual_scale,
    verbose        = true,
)

sol_sand, active_idx, opt_axes, state_axes = sand_result
z_opt = sol_sand.u

k_flex_opt  = ComponentArray(z_opt[1:length(p_opt_init)], opt_axes...).k_flex
throttle_opt = ComponentArray(z_opt[1:length(p_opt_init)], opt_axes...).throttle

@printf("\nSAND result — k_flex=%.4e, throttle=%.4f  (retcode: %s)\n",
        k_flex_opt, throttle_opt, string(sol_sand.retcode))

# ─────────────────────────────────────────────────────────────────────────────
# 4. MDF cross-check at SAND optimum
# ─────────────────────────────────────────────────────────────────────────────
println("\nCross-checking SAND optimum with MDF trim...")
model.params.structures.k_flex   = k_flex_opt
model.params.propulsion.throttle = throttle_opt
model.state .= x_trim
solve_steady_state_monolithic(model)

@printf("MDF cross-check — v=%.2f m/s, δ=%.4f m, RPM=%.1f rad/s\n",
        model.state.aircraft.v, model.state.structures.delta, model.state.propulsion.rpm)

# ─────────────────────────────────────────────────────────────────────────────
# 5. Visualize convergence bar chart
# ─────────────────────────────────────────────────────────────────────────────
labels  = ["k_flex (×10⁻⁶)", "throttle", "v (m/s)", "δ (m)"]
initial = [params.k_flex_init * 1e6, params.throttle_init,
           x_trim.aircraft.v, x_trim.structures.delta]
final   = [k_flex_opt * 1e6, throttle_opt,
           model.state.aircraft.v, model.state.structures.delta]

plt = bar(labels, [initial final], label=["Initial" "Optimized"],
          title="SAND Optimization Summary", ylabel="Value",
          legend=:topright, size=(700, 400))
display(plt)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Save
# ─────────────────────────────────────────────────────────────────────────────
results = merge(Dict(string(k)=>v for (k,v) in pairs(params)), Dict(
    "k_flex_opt"       => k_flex_opt,
    "throttle_opt"     => throttle_opt,
    "v_trim_check"     => model.state.aircraft.v,
    "delta_check"      => model.state.structures.delta,
    "rpm_check"        => model.state.propulsion.rpm,
    "sand_retcode"     => string(sol_sand.retcode),
))

filename = savename("sand_flight", params, "jld2")
@tagsave(datadir("opt", filename), results)
println("\nResults saved to: ", datadir("opt", filename))
