## MDF Flight Dynamics Demo — k_flex optimization with DrWatson
# Demonstrates the CoupledModels MDF (Multidisciplinary Feasible) workflow:
#   1. Build a 4-component aero-propulsive-structures model
#   2. Trim the aircraft (steady-state solve)
#   3. Simulate a gust response (transient ODE)
#   4. Optimize k_flex to minimize wing deflection while satisfying v ≥ 80 m/s
#   5. Save all results via DrWatson's @tagsave

using DrWatson
@quickactivate

using CoupledModels
using DifferentialEquations
using OptimizationIpopt
using ComponentArrays
using Printf
using Plots

# ─────────────────────────────────────────────────────────────────────────────
# Problem parameters (DrWatson-tagged)
# ─────────────────────────────────────────────────────────────────────────────
params = (
    throttle    = 1.0,
    k_flex_init = 1e-6,
    v_min       = 80.0,
    lb_kflex    = 1e-8,
    ub_kflex    = 1e-4,
)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Build model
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
    ComponentVector(inertia=5.0, throttle=params.throttle, max_torque=2000.0,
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
# 2. Print XDSM and trim
# ─────────────────────────────────────────────────────────────────────────────
generate_xdsm(model)

println("\nTrimming aircraft for steady level flight...")
solve_steady_state_monolithic(model)

@printf("  Airspeed:        %.2f m/s\n",   model.state.aircraft.v)
@printf("  Flight path:     %.4f rad\n",   model.state.aircraft.gamma)
@printf("  Wing deflection: %.4f m\n",     model.state.structures.delta)
@printf("  Engine RPM:      %.2f rad/s\n", model.state.propulsion.rpm)
@printf("  Engine Temp:     %.2f K\n",     model.state.thermal.temp)

trim_state = copy(model.state)

# ─────────────────────────────────────────────────────────────────────────────
# 3. Gust simulation
# ─────────────────────────────────────────────────────────────────────────────
println("\nApplying updraft gust (+5 m/s, +0.1 rad)...")
model.state.aircraft.v     += 5.0
model.state.aircraft.gamma += 0.1

println("Solving transient response over 100 s...")
sol = solve_system(model, (0.0, 100.0); reltol=1e-6, abstol=1e-6)

sim_data = Dict(
    "t"     => sol.t,
    "v"     => [u.aircraft.v     for u in sol.u],
    "h"     => [u.aircraft.h     for u in sol.u],
    "delta" => [u.structures.delta for u in sol.u],
    "rpm"   => [u.propulsion.rpm  for u in sol.u],
    "temp"  => [u.thermal.temp    for u in sol.u],
)

p1 = plot(sim_data["t"], sim_data["v"],     title="Airspeed (m/s)",      label=false, lw=2)
p2 = plot(sim_data["t"], sim_data["h"],     title="Altitude (m)",        label=false, lw=2)
p3 = plot(sim_data["t"], sim_data["delta"], title="Wing Deflection (m)", label=false, lw=2)
p4 = plot(sim_data["t"], sim_data["temp"],  title="Engine Temp (K)",     label=false, lw=2)
plt_gust = plot(p1, p2, p3, p4, layout=(2,2), size=(800,600),
                suptitle="Gust Response — CoupledModels")
display(plt_gust)

# ─────────────────────────────────────────────────────────────────────────────
# 4. MDF Optimization: minimize wing deflection subject to v ≥ v_min
# ─────────────────────────────────────────────────────────────────────────────
println("\nRunning MDF optimization: minimize δ  s.t.  v ≥ $(params.v_min) m/s")

# Reset to trim before optimizing
model.state .= trim_state
solve_steady_state_monolithic(model)

obj_fn  = (x, p) -> x.structures.delta
cons_fn = (x, p) -> [x.aircraft.v - params.v_min]

p_opt_init  = ComponentVector(k_flex = model.params.structures.k_flex)
p_const_opt = copy(model.params)
upd! = (p_full, p_cv) -> (p_full.structures.k_flex = p_cv.k_flex)

opt_sol = solve_optimization(
    model, obj_fn, p_opt_init;
    lb             = [params.lb_kflex],
    ub             = [params.ub_kflex],
    cons_fn        = cons_fn,
    lcons          = [0.0],
    ucons          = [Inf],
    p_const        = p_const_opt,
    update_params! = upd!,
    verbose        = true,
)

k_flex_opt = opt_sol.u[1]
@printf("\nOptimal k_flex: %.6e  (initial: %.6e)\n", k_flex_opt, params.k_flex_init)

# Evaluate trim at optimal design
model.params.structures.k_flex = k_flex_opt
solve_steady_state_monolithic(model)
@printf("Final trim — v=%.2f m/s, δ=%.4f m\n",
        model.state.aircraft.v, model.state.structures.delta)

# ─────────────────────────────────────────────────────────────────────────────
# 5. Save results with DrWatson
# ─────────────────────────────────────────────────────────────────────────────
results = merge(Dict(string(k)=>v for (k,v) in pairs(params)), Dict(
    "k_flex_opt"    => k_flex_opt,
    "v_trim_opt"    => model.state.aircraft.v,
    "delta_opt"     => model.state.structures.delta,
    "opt_retcode"   => string(opt_sol.retcode),
    "sim_data"      => sim_data,
))

filename = savename("mdf_flight", params, "jld2")
@tagsave(datadir("opt", filename), results)
println("\nResults saved to: ", datadir("opt", filename))
