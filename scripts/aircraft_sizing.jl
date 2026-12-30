## Aircraft Sizing Study — 5-discipline MDO with MDF and SAND
# A more complete multi-disciplinary sizing problem that exercises:
#   - Aerodynamics  (CL, CD from wing geometry)
#   - Structures    (wing weight from bending constraint)
#   - Propulsion    (thrust required / available, SFC)
#   - Weight        (MTOW = structural + payload + fuel)
#   - Performance   (range via Breguet equation)
#
#   minimize   fuel weight
#   w.r.t.     wing area S_ref, aspect ratio AR, throttle, fuel weight W_fuel
#   subject to Breguet range ≥ R_min,  MTOW ≤ MTOW_max,  cruise CL ≤ CL_max,
#              cruise thrust = drag
#
# Workflow:
#   Step 1: MDF trim (find consistent state for initial design)
#   Step 2: MDF optimization
#   Step 3: SAND optimization — same problem, all-at-once
#   Step 4: Compare MDF vs SAND results and save summary
#
# Units: forces and weights in kN, range in 1000 km, fuel flow in kN/h. Keeping
# every state near order one matters for SAND, where the states are optimizer
# variables: in N and m the range (~10⁷) swamps the design variables and the
# quasi-Newton steps stall.

using DrWatson
@quickactivate

using CoupledModels
using OptimizationIpopt
using ComponentArrays
using Printf
using Plots
using LinearAlgebra

# ─────────────────────────────────────────────────────────────────────────────
# Problem parameters
# ─────────────────────────────────────────────────────────────────────────────
params = (
    W_payload   = 150.0,      # Payload weight [kN]
    W_fixed     = 250.0,      # Fixed weight: fuselage, engines, systems [kN]
    MTOW_max    = 750.0,      # Maximum MTOW [kN]
    S_ref0      = 123.0,      # Initial wing area [m²]
    AR0         = 9.0,        # Initial aspect ratio
    t_c0        = 0.12,       # Wing thickness ratio
    throttle0   = 0.75,       # Initial throttle setting
    W_fuel0     = 180.0,      # Initial fuel weight [kN]
    CL_max      = 0.65,       # Max usable CL (cruise)
    R_design    = 8.0,        # Design range [1000 km]
    R_min       = 7.0,        # Minimum required range [1000 km]
)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Build 5-discipline model
# ─────────────────────────────────────────────────────────────────────────────
model = MonolithicModel()

## 1.1  Aerodynamics: (S_ref, AR) → (CL, CD)
# State: [CL, CD]   Params: [S_ref, AR, t_c, speed, rho, W_cruise]
# Residuals: CL_vlm - CL = 0,  CD_vlm - CD = 0
# Simplified: CL from lift balance, CD = CD0 + k·CL²
add_component!(model, :aero,
    ComponentVector(CL=0.5, CD=0.035),
    ComponentVector(S_ref=params.S_ref0, AR=params.AR0, t_c=params.t_c0,
                    speed=230.0, rho=0.365, W_cruise=600.0),
    (x, p, x_global, t) -> begin
        W  = x_global.weight.MTOW            # Total weight from weight component
        q  = 0.5 * p.rho * p.speed^2
        CL_eq = 1e3 * W / (q * p.S_ref)      # CL to maintain level flight (W in kN)
        e   = 0.85                            # Oswald efficiency
        k   = 1.0 / (π * p.AR * e)
        CD0 = 0.015 + 0.004 * p.t_c / 0.12  # Parasite drag (increases with thickness)
        CD_eq = CD0 + k * CL_eq^2
        return [CL_eq - x.CL, CD_eq - x.CD]
    end;
    is_algebraic=true)

## 1.2  Structures: (S_ref, AR, CL) → wing structural weight W_struct
# Simple bending-based Torenbeek-like formula
# State: [W_struct]   Params: [S_ref, AR, t_c, MTOW]
add_component!(model, :structures,
    ComponentVector(W_struct=85.0),
    ComponentVector(S_ref=params.S_ref0, AR=params.AR0, t_c=params.t_c0,
                    MTOW=660.0),
    (x, p, x_global, t) -> begin
        MTOW = x_global.weight.MTOW
        b    = sqrt(p.AR * p.S_ref)          # span
        # Simplified wing-weight correlation (Raymer-like exponents); the
        # coefficient is fitted for MTOW in N and S_ref in m², giving ~85 kN here.
        W_w  = 0.14e-3 * (1e3 * MTOW * 4.0)^0.557 * p.S_ref^0.649 *
               p.AR^0.5 * (p.t_c)^(-0.4)
        return [W_w - x.W_struct]
    end;
    is_algebraic=true)

## 1.3  Propulsion: (throttle, speed) → thrust and fuel flow
# State: [T_avail, W_fuel_flow]   Params: [throttle, T_max, SFC_base, speed, rho]
add_component!(model, :propulsion,
    ComponentVector(T_avail=38.0, W_fuel_flow=23.0),
    ComponentVector(throttle=params.throttle0, T_max=120.0,
                    SFC_base=0.6, speed=230.0, rho=0.365),
    (x, p, x_global, t) -> begin
        # Thrust model (simplified turbofan with altitude correction)
        sigma  = p.rho / 1.225             # density ratio
        T_avail_eq = p.T_max * p.throttle * sigma^0.7
        # Fuel weight flow = thrust × SFC, with SFC in 1/h  [kN/h]
        W_dot_eq = T_avail_eq * p.SFC_base
        return [T_avail_eq - x.T_avail, W_dot_eq - x.W_fuel_flow]
    end;
    is_algebraic=true)

## 1.4  Weight: (W_struct, W_fuel_init) → MTOW
# State: [MTOW]   Params: [W_payload, W_fixed, W_fuel_init]
add_component!(model, :weight,
    ComponentVector(MTOW=660.0),
    ComponentVector(W_payload=params.W_payload, W_fixed=params.W_fixed,
                    W_fuel_init=params.W_fuel0),
    (x, p, x_global, t) -> begin
        W_struct = x_global.structures.W_struct
        MTOW_eq  = W_struct + p.W_fixed + p.W_payload + p.W_fuel_init
        return [MTOW_eq - x.MTOW]
    end;
    is_algebraic=true)

## 1.5  Performance: Breguet range  R = (V/c_T) × (L/D) × ln(MTOW/W_end)
# State: [Range]   Params: [W_fuel_init]
add_component!(model, :performance,
    ComponentVector(Range=params.R_design),
    ComponentVector(W_fuel_init=params.W_fuel0),
    (x, p, x_global, t) -> begin
        CL       = x_global.aero.CL
        CD       = x_global.aero.CD
        T_avail  = x_global.propulsion.T_avail
        W_dot    = x_global.propulsion.W_fuel_flow
        MTOW     = x_global.weight.MTOW
        speed    = 230.0   # m/s cruise speed (fixed for simplified model)
        c_T      = W_dot / T_avail               # thrust-specific consumption [1/h]
        W_end    = MTOW - p.W_fuel_init          # weight at end of cruise
        # speed·3600/c_T is in m; 1e-6 converts to 1000 km
        R_eq     = 1e-6 * (speed * 3600.0 / c_T) * (CL / CD) * log(MTOW / max(W_end, 1.0))
        return [R_eq - x.Range]
    end;
    is_algebraic=true)

# ─────────────────────────────────────────────────────────────────────────────
# 2. XDSM and MDF trim
# ─────────────────────────────────────────────────────────────────────────────
generate_xdsm(model)

println("\nRunning MDF trim for initial sizing point...")
solve_steady_state_monolithic(model)

@printf("  MTOW:         %.1f kN\n",  model.state.weight.MTOW)
@printf("  Wing Weight:  %.1f kN\n",  model.state.structures.W_struct)
@printf("  CL / CD:      %.4f / %.5f\n", model.state.aero.CL, model.state.aero.CD)
@printf("  L/D:          %.2f\n",     model.state.aero.CL / model.state.aero.CD)
@printf("  Range:        %.0f km\n",  model.state.performance.Range * 1e3)
@printf("  Thrust avail: %.1f kN\n",  model.state.propulsion.T_avail)

trim_state = copy(model.state)

# ─────────────────────────────────────────────────────────────────────────────
# 3. MDF optimization — minimize fuel weight s.t. R ≥ R_min, MTOW ≤ MTOW_max,
#    CL ≤ CL_max, thrust = drag
# ─────────────────────────────────────────────────────────────────────────────
println("\n--- MDF Optimization ---")
println("Minimize fuel weight  s.t.  Range ≥ $(params.R_min*1e3) km, MTOW ≤ $(params.MTOW_max) kN, ",
        "CL ≤ $(params.CL_max), thrust = drag")

p_opt_mdf  = ComponentVector(S_ref=params.S_ref0, AR=params.AR0,
                             throttle=params.throttle0, W_fuel=params.W_fuel0)
p_const_mdf = copy(model.params)
lb_dv = [50.0,  5.0, 0.3,  50.0]
ub_dv = [200.0, 14.0, 1.0, 300.0]

upd_mdf! = (p_full, p_cv) -> begin
    p_full.aero.S_ref           = p_cv.S_ref
    p_full.structures.S_ref     = p_cv.S_ref
    p_full.aero.AR              = p_cv.AR
    p_full.structures.AR        = p_cv.AR
    p_full.propulsion.throttle  = p_cv.throttle
    p_full.weight.W_fuel_init      = p_cv.W_fuel
    p_full.performance.W_fuel_init = p_cv.W_fuel
end

obj_mdf  = (x, p) -> p.weight.W_fuel_init   # minimize initial fuel
cons_mdf = (x, p) -> [
    x.performance.Range - params.R_min,        # Range ≥ R_min
    params.MTOW_max - x.weight.MTOW,           # MTOW ≤ MTOW_max
    params.CL_max - x.aero.CL,                 # CL ≤ CL_max
    # Steady cruise: thrust = drag = MTOW / (L/D). An equality, so the throttle
    # is set by the design instead of being a free variable.
    x.propulsion.T_avail - x.weight.MTOW * x.aero.CD / x.aero.CL,
]
lcons_dv = [0.0, 0.0, 0.0, 0.0]
ucons_dv = [Inf, Inf, Inf, 0.0]

opt_mdf = solve_optimization(
    model, obj_mdf, p_opt_mdf;
    lb             = lb_dv,
    ub             = ub_dv,
    cons_fn        = cons_mdf,
    lcons          = lcons_dv,
    ucons          = ucons_dv,
    p_const        = p_const_mdf,
    update_params! = upd_mdf!,
    verbose        = true,
)

p_mdf_opt = ComponentArray(opt_mdf.u, getaxes(p_opt_mdf)...)
@printf("\nMDF optimal — S_ref=%.1f m², AR=%.2f, throttle=%.3f, W_fuel=%.1f kN  (%s)\n",
        p_mdf_opt.S_ref, p_mdf_opt.AR, p_mdf_opt.throttle, p_mdf_opt.W_fuel, opt_mdf.retcode)

# Evaluate trim at MDF optimum
upd_mdf!(model.params, p_mdf_opt)
model.state .= trim_state
solve_steady_state_monolithic(model)
mdf_range = model.state.performance.Range
mdf_mtow  = model.state.weight.MTOW
@printf("MDF trim check — Range=%.0f km, MTOW=%.1f kN\n",
        mdf_range * 1e3, mdf_mtow)

# ─────────────────────────────────────────────────────────────────────────────
# 4. SAND optimization (same problem, all-at-once)
# ─────────────────────────────────────────────────────────────────────────────
println("\n--- SAND Optimization ---")

# Reset model to initial design
upd_mdf!(model.params, p_opt_mdf)     # restore initial DV values
model.state .= trim_state
solve_steady_state_monolithic(model)
x_sand_init = copy(model.state)
p_const_sand = copy(model.params)

sand_result = solve_optimization_sand(
    model, obj_mdf, p_opt_mdf, x_sand_init;
    lb             = lb_dv,
    ub             = ub_dv,
    cons_fn        = cons_mdf,
    lcons          = lcons_dv,
    ucons          = ucons_dv,
    p_const        = p_const_sand,
    update_params! = upd_mdf!,
    verbose        = true,
)

sol_sand, active_idx, opt_axes, state_axes = sand_result
p_sand_opt = ComponentArray(sol_sand.u[1:length(p_opt_mdf)], opt_axes...)

@printf("\nSAND optimal — S_ref=%.1f m², AR=%.2f, throttle=%.3f, W_fuel=%.1f kN  (%s)\n",
        p_sand_opt.S_ref, p_sand_opt.AR, p_sand_opt.throttle, p_sand_opt.W_fuel, sol_sand.retcode)

# Cross-check
upd_mdf!(model.params, p_sand_opt)
model.state .= trim_state
solve_steady_state_monolithic(model)
@printf("SAND trim check — Range=%.0f km, MTOW=%.1f kN\n",
        model.state.performance.Range * 1e3, model.state.weight.MTOW)

# ─────────────────────────────────────────────────────────────────────────────
# 5. Summary plot
# ─────────────────────────────────────────────────────────────────────────────
methods  = ["Initial",        "MDF Opt",        "SAND Opt"]
S_refs   = [params.S_ref0,    p_mdf_opt.S_ref,  p_sand_opt.S_ref]
ARs      = [params.AR0,       p_mdf_opt.AR,     p_sand_opt.AR]
throttles= [params.throttle0, p_mdf_opt.throttle, p_sand_opt.throttle]
fuels    = [params.W_fuel0,   p_mdf_opt.W_fuel, p_sand_opt.W_fuel]

pb1 = bar(methods, S_refs,    ylabel="S_ref (m²)",  title="Wing Area",    legend=false)
pb2 = bar(methods, ARs,       ylabel="AR",           title="Aspect Ratio", legend=false)
pb3 = bar(methods, throttles, ylabel="Throttle",     title="Throttle",     legend=false)
pb4 = bar(methods, fuels,     ylabel="W_fuel (kN)",  title="Fuel Weight",  legend=false)

plt_summary = plot(pb1, pb2, pb3, pb4, layout=(1,4), size=(1200, 350),
                   suptitle="Aircraft Sizing — MDF vs SAND Comparison")
display(plt_summary)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Save
# ─────────────────────────────────────────────────────────────────────────────
results = merge(Dict(string(k)=>v for (k,v) in pairs(params)), Dict(
    "mdf_S_ref"      => p_mdf_opt.S_ref,
    "mdf_AR"         => p_mdf_opt.AR,
    "mdf_throttle"   => p_mdf_opt.throttle,
    "mdf_W_fuel"     => p_mdf_opt.W_fuel,
    "mdf_range_km"   => mdf_range * 1e3,
    "mdf_mtow"       => mdf_mtow,
    "mdf_retcode"    => string(opt_mdf.retcode),
    "sand_S_ref"     => p_sand_opt.S_ref,
    "sand_AR"        => p_sand_opt.AR,
    "sand_throttle"  => p_sand_opt.throttle,
    "sand_W_fuel"    => p_sand_opt.W_fuel,
    "sand_range_km"  => model.state.performance.Range * 1e3,
    "sand_mtow"      => model.state.weight.MTOW,
    "sand_retcode"   => string(sol_sand.retcode),
))

filename = savename("aircraft_sizing", params, "jld2")
@tagsave(datadir("opt", filename), results)
println("\nResults saved to: ", datadir("opt", filename))
