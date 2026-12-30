## Aircraft Design Optimization — stability-constrained MDO with MDF and SAND
#
# A design-optimization companion to the AeroFuse analysis notebook
# (scripts/aircraft_analysis_demo.jl). That notebook walks through a single
# forward analysis of a transport aircraft: geometry → VLM aerodynamics →
# weight & balance (CG) → static-margin stability → drag build-up → L/D.
#
# Here we reproduce those disciplines as *differentiable analytical surrogates*
# and wire them into a coupled `MonolithicModel`, then run a gradient-based
# design optimization on top of the coupled system:
#
#   minimize   MTOW
#   w.r.t.     wing area S_ref, aspect ratio AR, htail area S_h, fuel weight W_fuel
#   subject to Breguet range        ≥ R_min
#              static margin  SM_min ≤ SM ≤ SM_max
#              MTOW                  ≤ MTOW_max
#              cruise CL             ≤ CL_max
#              (multidisciplinary trim residuals = 0)
#
# Disciplines (all algebraic — this is a steady cruise design point):
#   aero          (S_ref, AR, S_h)      → (CL, CD)          [trim + drag build-up]
#   structures    (S_ref, AR, MTOW)     → W_wing            [wing weight]
#   weight        (W_wing, S_h, W_fuel) → (MTOW, x_cg)      [mass + CG / balance]
#   stability     (S_ref, AR, S_h, x_cg)→ SM                [neutral point, static margin]
#   performance   (CL, CD, MTOW, W_fuel)→ Range             [Breguet range]
#
# The couplings that make this a genuine MDO:
#   - aero.CL needs weight.MTOW (lift = weight trim), weight.MTOW needs
#     structures.W_wing, and structures.W_wing needs weight.MTOW  → implicit loop.
#   - stability.SM needs weight.x_cg, which depends on every component weight.
#   - larger S_h stabilises (↑SM) but adds tail weight and parasitic drag (↓range).
#
# Workflow: MDF trim → MDF optimization → SAND optimization → compare → save.

using DrWatson
@quickactivate

using CoupledModels
using OptimizationIpopt
using ComponentArrays
using Printf
using Plots
using LinearAlgebra

# ─────────────────────────────────────────────────────────────────────────────
# %% Problem parameters (mission-level knobs + initial design point)
# ─────────────────────────────────────────────────────────────────────────────
params = (
    # Mission / requirements
    W_payload = 150_000.0,   # Payload weight [N]
    MTOW_max  = 750_000.0,   # Maximum takeoff weight [N]
    R_min     = 5_000e3,     # Minimum required range [m]  (5 000 km)
    SM_min    = 5.0,         # Minimum static margin [% MAC]
    SM_max    = 20.0,        # Maximum static margin [% MAC]
    CL_max    = 0.65,        # Maximum usable cruise CL
    # Initial design variables
    S_ref0    = 123.0,       # Wing area [m²]
    AR0       = 9.0,         # Aspect ratio
    S_h0      = 30.0,        # Horizontal-tail area [m²]
    W_fuel0   = 180_000.0,   # Fuel weight [N]
)

# Physical / geometric constants (kept out of `params` to keep savename short)
const_ = (
    rho     = 0.365,   # Cruise density [kg/m³] (~11 km)
    speed   = 230.0,   # Cruise TAS [m/s]
    t_c     = 0.12,    # Wing thickness-to-chord ratio
    sweep   = 25.0,    # Wing quarter-chord sweep [deg]
    e_osw   = 0.85,    # Oswald efficiency
    c_t     = 1.93e-4, # Thrust-specific fuel consumption [1/s]
    W_fixed = 250_000.0, # Fixed weight: engines + systems + furnishings [N]
    k_wing  = 730.0,   # Wing areal-weight coefficient [N/m²]
    k_htail = 400.0,   # Htail areal-weight coefficient [N/m²]
    # Longitudinal stations from nose [m]
    x_wing    = 17.0,  # Wing group CG
    x_htail   = 34.0,  # Htail group CG
    x_fuel    = 17.0,  # Fuel (wing tanks) CG
    x_payload = 18.0,  # Payload (cabin) CG
    x_fixed   = 16.0,  # Fixed group CG
    x_ac_w    = 16.5,  # Wing aerodynamic centre
    l_h       = 17.0,  # Tail arm (wing AC → htail AC) [m]
    # Stability model constants
    V_f     = 236.8,   # Fuselage volume [m³] (K_f·w_f²·L_f)
    eta_h   = 0.90,    # Tail dynamic-pressure efficiency
    deps_da = 0.35,    # Downwash gradient dε/dα
    a_h     = 3.80,    # Htail lift-curve slope [1/rad]
    # Reference values for the wing-weight correlation
    AR_ref   = 9.0,
    MTOW_ref = 700_000.0,
)

# Wing lift-curve slope (Helmbold/DATCOM, per rad) — used by aero & stability.
wing_lift_slope(AR, sweep_deg) = 2π * AR /
    (2 + sqrt(4 + AR^2 * (1 + tan(sweep_deg * π / 180)^2)))

# ─────────────────────────────────────────────────────────────────────────────
# %% 1. Build the coupled model
# ─────────────────────────────────────────────────────────────────────────────
model = MonolithicModel()

## 1.1  Aerodynamics: trim CL + parasite/induced drag build-up
add_component!(model, :aero,
    ComponentVector(CL = 0.57, CD = 0.038),
    ComponentVector(S_ref = params.S_ref0, AR = params.AR0, S_h = params.S_h0,
                    rho = const_.rho, speed = const_.speed, t_c = const_.t_c,
                    e_osw = const_.e_osw),
    (x, p, xg, t) -> begin
        W  = xg.weight.MTOW                       # lift = weight (trim)
        q  = 0.5 * p.rho * p.speed^2
        CL_eq = W / (q * p.S_ref)
        k   = 1.0 / (π * p.AR * p.e_osw)          # induced-drag factor
        # Parasite drag: base + thickness penalty + tail wetted-area penalty
        CD0 = 0.018 + 0.004 * (p.t_c / 0.12) + 0.010 * (p.S_h / p.S_ref)
        CD_eq = CD0 + k * CL_eq^2
        return [CL_eq - x.CL, CD_eq - x.CD]
    end;
    is_algebraic = true)

## 1.2  Structures: wing weight (couples to MTOW → implicit)
add_component!(model, :structures,
    ComponentVector(W_wing = 90_000.0),
    ComponentVector(S_ref = params.S_ref0, AR = params.AR0,
                    k_wing = const_.k_wing, AR_ref = const_.AR_ref,
                    MTOW_ref = const_.MTOW_ref),
    (x, p, xg, t) -> begin
        MTOW = xg.weight.MTOW
        W_w  = p.k_wing * p.S_ref * sqrt(p.AR / p.AR_ref) *
               sqrt(max(MTOW, 1.0) / p.MTOW_ref)
        return [W_w - x.W_wing]
    end;
    is_algebraic = true)

## 1.3  Weight & balance: MTOW build-up and CG location
add_component!(model, :weight,
    ComponentVector(MTOW = 680_000.0, x_cg = 17.0),
    ComponentVector(W_payload = params.W_payload, W_fixed = const_.W_fixed,
                    W_fuel = params.W_fuel0, S_h = params.S_h0,
                    k_htail = const_.k_htail,
                    x_wing = const_.x_wing, x_htail = const_.x_htail,
                    x_fuel = const_.x_fuel, x_payload = const_.x_payload,
                    x_fixed = const_.x_fixed),
    (x, p, xg, t) -> begin
        W_wing  = xg.structures.W_wing
        W_htail = p.k_htail * p.S_h
        MTOW_eq = W_wing + W_htail + p.W_payload + p.W_fixed + p.W_fuel
        moment  = W_wing   * p.x_wing   + W_htail    * p.x_htail +
                  p.W_fuel * p.x_fuel   + p.W_payload* p.x_payload +
                  p.W_fixed* p.x_fixed
        x_cg_eq = moment / MTOW_eq
        return [MTOW_eq - x.MTOW, x_cg_eq - x.x_cg]
    end;
    is_algebraic = true)

## 1.4  Stability: neutral point and static margin (% MAC)
add_component!(model, :stability,
    ComponentVector(SM = 12.0),
    ComponentVector(S_ref = params.S_ref0, AR = params.AR0, S_h = params.S_h0,
                    sweep = const_.sweep, l_h = const_.l_h, x_ac_w = const_.x_ac_w,
                    V_f = const_.V_f, eta_h = const_.eta_h, deps_da = const_.deps_da,
                    a_h = const_.a_h),
    (x, p, xg, t) -> begin
        b     = sqrt(p.AR * p.S_ref)
        c_bar = p.S_ref / b                       # mean aerodynamic chord
        a_w   = wing_lift_slope(p.AR, p.sweep)     # wing lift-curve slope
        V_h   = p.S_h * p.l_h / (p.S_ref * c_bar)  # tail volume coefficient
        # Fuselage destabilising moment-lift derivative (slender-body theory)
        Cm_f_CL = 2 * p.V_f / (p.S_ref * c_bar * a_w)
        # Stick-fixed neutral point (from nose)
        x_np = p.x_ac_w + c_bar *
               ((p.a_h / a_w) * p.eta_h * V_h * (1 - p.deps_da) - Cm_f_CL)
        SM_eq = (x_np - xg.weight.x_cg) / c_bar * 100.0
        return [SM_eq - x.SM]
    end;
    is_algebraic = true)

## 1.5  Performance: Breguet cruise range
add_component!(model, :performance,
    ComponentVector(Range = params.R_min),
    ComponentVector(speed = const_.speed, c_t = const_.c_t, W_fuel = params.W_fuel0),
    (x, p, xg, t) -> begin
        CL = xg.aero.CL; CD = xg.aero.CD; MTOW = xg.weight.MTOW
        LD = CL / CD
        W_end = MTOW - p.W_fuel                   # weight at end of cruise
        R_eq  = (p.speed / p.c_t) * LD * log(MTOW / max(W_end, 1.0))
        return [R_eq - x.Range]
    end;
    is_algebraic = true)

# ─────────────────────────────────────────────────────────────────────────────
## 2. Coupling topology + MDF trim at the initial design
# ─────────────────────────────────────────────────────────────────────────────
generate_xdsm(model)

println("\nRunning MDF trim at the initial design point...")
solve_steady_state_monolithic(model)

report_state(tag) = begin
    @printf("  [%s]  MTOW=%.0f N  x_cg=%.2f m  W_wing=%.0f N\n",
            tag, model.state.weight.MTOW, model.state.weight.x_cg,
            model.state.structures.W_wing)
    @printf("        CL=%.3f  CD=%.5f  L/D=%.2f\n",
            model.state.aero.CL, model.state.aero.CD,
            model.state.aero.CL / model.state.aero.CD)
    @printf("        Static margin=%.2f %%   Range=%.0f km\n",
            model.state.stability.SM, model.state.performance.Range / 1e3)
end
report_state("init")

trim_state = copy(model.state)

# ─────────────────────────────────────────────────────────────────────────────
# 3. Optimization problem definition (shared by MDF and SAND)
# ─────────────────────────────────────────────────────────────────────────────
p_opt_init = ComponentVector(S_ref  = params.S_ref0, AR     = params.AR0,
                             S_h    = params.S_h0,   W_fuel = params.W_fuel0)

# Splice design variables into the full parameter vector.
upd! = (p_full, p_cv) -> begin
    p_full.aero.S_ref       = p_cv.S_ref
    p_full.structures.S_ref = p_cv.S_ref
    p_full.stability.S_ref  = p_cv.S_ref

    p_full.aero.AR          = p_cv.AR
    p_full.structures.AR    = p_cv.AR
    p_full.stability.AR     = p_cv.AR

    p_full.aero.S_h         = p_cv.S_h
    p_full.weight.S_h       = p_cv.S_h
    p_full.stability.S_h    = p_cv.S_h

    p_full.weight.W_fuel      = p_cv.W_fuel
    p_full.performance.W_fuel = p_cv.W_fuel
end

# Objective: minimize takeoff weight (a state → handled by the adjoint).
obj_fn = (x, p) -> x.weight.MTOW

# Constraints, all written as g(x, p) ≥ 0.
cons_fn = (x, p) -> [
    x.performance.Range - params.R_min,     # range ≥ R_min
    params.MTOW_max     - x.weight.MTOW,     # MTOW ≤ MTOW_max
    x.stability.SM      - params.SM_min,     # SM   ≥ SM_min
    params.SM_max       - x.stability.SM,    # SM   ≤ SM_max
    params.CL_max       - x.aero.CL,         # CL   ≤ CL_max
]
n_cons = 5

lb_dv = [ 90.0,  7.0, 15.0,  80_000.0]
ub_dv = [180.0, 13.0, 55.0, 260_000.0]

# ─────────────────────────────────────────────────────────────────────────────
# 4. MDF optimization (converge trim at every design point, adjoint gradients)
# ─────────────────────────────────────────────────────────────────────────────
println("\n--- MDF Optimization ---")
println("Minimize MTOW  s.t.  Range ≥ $(params.R_min/1e3) km,  " *
        "$(params.SM_min) ≤ SM ≤ $(params.SM_max) %,  MTOW ≤ $(params.MTOW_max/1e3) kN")

opt_mdf = solve_optimization(
    model, obj_fn, p_opt_init;
    lb             = lb_dv,
    ub             = ub_dv,
    cons_fn        = cons_fn,
    lcons          = zeros(n_cons),
    ucons          = fill(Inf, n_cons),
    p_const        = copy(model.params),
    update_params! = upd!,
    verbose        = true,
)

p_mdf = ComponentArray(opt_mdf.u, getaxes(p_opt_init)...)
@printf("\nMDF optimum — S_ref=%.1f m²  AR=%.2f  S_h=%.1f m²  W_fuel=%.0f N  (%s)\n",
        p_mdf.S_ref, p_mdf.AR, p_mdf.S_h, p_mdf.W_fuel, string(opt_mdf.retcode))

# Re-trim at the MDF optimum for a consistency check.
upd!(model.params, p_mdf)
model.state .= trim_state
solve_steady_state_monolithic(model)
report_state("MDF")
mdf_mtow  = model.state.weight.MTOW
mdf_range = model.state.performance.Range
mdf_SM    = model.state.stability.SM

# ─────────────────────────────────────────────────────────────────────────────
## 5. SAND optimization (all-at-once: states + design vars are optimizer DOFs)
# ─────────────────────────────────────────────────────────────────────────────
println("\n--- SAND Optimization ---")

# Reset to the initial design and re-trim for the SAND starting state.
upd!(model.params, p_opt_init)
model.state .= trim_state
solve_steady_state_monolithic(model)
x_sand_init  = copy(model.state)
p_const_sand = copy(model.params)

sand_result = solve_optimization_sand(
    model, obj_fn, p_opt_init, x_sand_init;
    lb             = lb_dv,
    ub             = ub_dv,
    cons_fn        = cons_fn,
    lcons          = zeros(n_cons),
    ucons          = fill(Inf, n_cons),
    p_const        = p_const_sand,
    update_params! = upd!,
    verbose        = true,
)

# SANDResult: named-field access (positional destructuring is also supported).
p_sand = ComponentArray(sand_result.sol.u[1:length(p_opt_init)],
                        sand_result.opt_axes...)
@printf("\nSAND optimum — S_ref=%.1f m²  AR=%.2f  S_h=%.1f m²  W_fuel=%.0f N  (%s)\n",
        p_sand.S_ref, p_sand.AR, p_sand.S_h, p_sand.W_fuel,
        string(sand_result.sol.retcode))

# Cross-check the SAND optimum with an independent MDF trim.
upd!(model.params, p_sand)
model.state .= trim_state
solve_steady_state_monolithic(model)
report_state("SAND")
sand_mtow  = model.state.weight.MTOW
sand_range = model.state.performance.Range
sand_SM    = model.state.stability.SM

# ─────────────────────────────────────────────────────────────────────────────
## 6. Visualize the aircraft designs (top-down planform)
# ─────────────────────────────────────────────────────────────────────────────
# The planform is reconstructed from the design variables (S_ref, AR, S_h) and
# the fixed layout constants. Taper ratios, tail aspect ratio, tail sweep and
# fuselage outline are *schematic drawing assumptions* — they set the shape but
# are not part of the optimization.
draw = (λ_w = 0.30, λ_h = 0.40, AR_h = 4.0, sweep_h = 30.0, L_f = 37.0, w_f = 4.0)

# Trapezoidal lifting surface → (right-half Shape, left-half Shape, span, root chord).
function surface_shapes(area, AR_s, taper, sweep_deg, x_ac; ac_frac = 0.25)
    b    = sqrt(AR_s * area)             # span
    s    = b / 2                         # semi-span
    c_r  = 2area / (b * (1 + taper))     # root chord
    c_t  = taper * c_r                   # tip chord
    tanΛ = tan(sweep_deg * π / 180)
    x_le = x_ac - ac_frac * c_r          # anchor root LE relative to the AC station
    # Right half (y ≥ 0): root LE → tip LE → tip TE → root TE
    xs = [x_le, x_le + s * tanΛ, x_le + s * tanΛ + c_t, x_le + c_r]
    ys = [0.0,  s,                s,                      0.0]
    return Shape(xs, ys), Shape(xs, -ys), b, c_r
end

# Blunt-ellipse fuselage outline.
function fuselage_shape(L, w)
    xs   = range(0, L, length = 60)
    half = [(w / 2) * sqrt(max(0.0, 1 - ((x - L/2) / (L/2))^2)) for x in xs]
    return Shape(vcat(xs, reverse(xs)), vcat(half, -reverse(half)))
end

fuse_shp = fuselage_shape(draw.L_f, draw.w_f)

# Overlay one design's wing + horizontal tail (translucent, single legend entry).
function overlay_design!(plt, S_ref, AR, S_h; color, label)
    wing_r, wing_l, b_w, _ = surface_shapes(S_ref, AR, draw.λ_w, const_.sweep, const_.x_ac_w)
    ht_r,   ht_l,   _,   _ = surface_shapes(S_h, draw.AR_h, draw.λ_h, draw.sweep_h, const_.x_htail)
    # Only the first sub-shape carries the label so the legend shows one entry.
    plot!(plt, [wing_r, wing_l, ht_r, ht_l];
          fillcolor = color, fillalpha = 0.35, linecolor = color, linewidth = 2,
          label = [label "" "" ""])
    return b_w
end

# Axis limits sized to the largest (widest-span) design.
b_max = maximum([sqrt(params.AR0 * params.S_ref0), sqrt(p_mdf.AR * p_mdf.S_ref)])
xl = (-2.0, draw.L_f + 6.0)
yl = (-(b_max / 2 + 4.0), b_max / 2 + 4.0)

fmt(S_ref, AR, S_h) = "S_ref=$(round(S_ref; digits=1)) m², AR=$(round(AR; digits=1)), " *
                      "S_h=$(round(S_h; digits=1)) m²"

plt_designs = plot(aspect_ratio = :equal, xlims = xl, ylims = yl, grid = false,
                   size = (1000, 650), legend = :topright,
                   xlabel = "x (m)", ylabel = "y (m)",
                   title = "Aircraft Design — Initial vs Optimized Planform (overlay)")

# Shared fuselage first, then the two designs superimposed with transparency.
plot!(plt_designs, fuse_shp; fillcolor = :grey90, linecolor = :grey50, label = "")
overlay_design!(plt_designs, params.S_ref0, params.AR0, params.S_h0;
                color = :steelblue, label = "Initial:  " * fmt(params.S_ref0, params.AR0, params.S_h0))
overlay_design!(plt_designs, p_mdf.S_ref, p_mdf.AR, p_mdf.S_h;
                color = :orangered, label = "Optimized:  " * fmt(p_mdf.S_ref, p_mdf.AR, p_mdf.S_h))
display(plt_designs)

mkpath(plotsdir())
savefig(plt_designs, plotsdir("aircraft_design_planform.png"))
println("\nPlanform figure saved to: ", plotsdir("aircraft_design_planform.png"))

# ─────────────────────────────────────────────────────────────────────────────
## 7. Save results
# ─────────────────────────────────────────────────────────────────────────────
results = merge(Dict(string(k) => v for (k, v) in pairs(params)), Dict(
    "mdf_S_ref"    => p_mdf.S_ref,    "sand_S_ref"    => p_sand.S_ref,
    "mdf_AR"       => p_mdf.AR,       "sand_AR"       => p_sand.AR,
    "mdf_S_h"      => p_mdf.S_h,      "sand_S_h"      => p_sand.S_h,
    "mdf_W_fuel"   => p_mdf.W_fuel,   "sand_W_fuel"   => p_sand.W_fuel,
    "mdf_MTOW"     => mdf_mtow,       "sand_MTOW"     => sand_mtow,
    "mdf_range_km" => mdf_range/1e3,  "sand_range_km" => sand_range/1e3,
    "mdf_SM"       => mdf_SM,         "sand_SM"       => sand_SM,
    "mdf_retcode"  => string(opt_mdf.retcode),
    "sand_retcode" => string(sand_result.sol.retcode),
))

filename = savename("aircraft_design_opt", params, "jld2")
@tagsave(datadir("opt", filename), results)
println("\nResults saved to: ", datadir("opt", filename))
