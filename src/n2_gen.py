"""
n2_gen.py  —  Generate an OpenMDAO N2 HTML diagram from a CoupledModels JSON description.

Called by Julia's generate_n2() as a subprocess:

    python3 n2_gen.py <json_file> <outfile> <title>

The JSON file produced by Julia has this structure:
{
  "components": [
    { "name": "aircraft",   "type": "ODE",       "n_states": 3, "n_params": 9,
      "state_names":  ["v", "gamma", "h"],
      "param_names":  ["mass", "S", ...] },
    ...
  ],
  "connections": [
    { "src": "aircraft.v", "tgt": "structures.v" },
    ...
  ]
}

N2 variable layout per component
─────────────────────────────────
Every component is modelled as an OpenMDAO ImplicitComponent so that the
residual relationship is visible:

  Outputs  (left column in the N2 matrix):
    • one output node per state  →  e.g. "v", "gamma", "h"
      These carry the residual: R(state, inputs) = 0.
      For an ODE component this is  ẋ - f(x,p,t) = 0;
      for an algebraic component it is the explicit residual g(x,p) = 0.

  Inputs   (right columns in the N2 matrix):
    • own states  (the component reads its own states to form the residual)
    • coupling inputs  (states borrowed from other components)
    • parameter inputs  (scalar parameters, sourced from _auto_ivc)

This means every arrow in the connection matrix represents a real
physical data flow:
  coupling arc  :  src_comp.state  →  tgt_comp.<state_name>_in
  parameter arc :  _auto_ivc.vN   →  comp.<param_name>

The "_in" suffix on coupling inputs distinguishes them from the output
variable of the same name and prevents the N2 viewer from collapsing them.
"""
import sys, json, base64, zlib, os, inspect

# ── 1. Read arguments ────────────────────────────────────────────────────────
json_file = sys.argv[1]
outfile   = sys.argv[2]
title     = sys.argv[3] if len(sys.argv) > 3 else "CoupledModels N2 Diagram"

with open(json_file) as f:
    model_spec = json.load(f)

comps = model_spec["components"]
conns = model_spec["connections"]          # [{src: "comp.var", tgt: "comp.var"}, ...]
cycle_members = set(model_spec.get("cycle_members", []))

# ── 2. Helper: make a single variable node ────────────────────────────────────
def make_var(name, typ, val=None, shape="(1,)"):
    d = {
        "name":        name,
        "type":        typ,            # "input" or "output"
        "dtype":       "ndarray",
        "is_discrete": False,
        "distributed": False,
        "shape":       shape,
        "desc":        "",
        "units":       "None",
    }
    if typ == "output":
        d["implicit"] = True          # all outputs are implicit (residual-bearing)
    v = [float(val)] if val is not None else [0.0]
    d["val"]             = v
    d["val_min_indices"] = [0]
    d["val_min"]         = v[0]
    d["val_max_indices"] = [0]
    d["val_max"]         = v[0]
    return d

# ── 3. Build one component node ───────────────────────────────────────────────
def make_component(comp):
    name        = comp["name"]
    comp_type   = comp.get("type", "ODE")
    state_names = comp.get("state_names", [f"x{i}" for i in range(comp.get("n_states", 1))])
    param_names = comp.get("param_names", [])
    in_cycle    = comp.get("in_cycle", False)

    children = []

    # ── Outputs: one per state (each carries an implicit residual) ────────────
    for sname in state_names:
        children.append(make_var(sname, "output"))

    seen_inputs = set()

    # ── Inputs: own states (the component reads itself to build the residual) ─
    for sname in state_names:
        iname = f"{sname}_self"
        children.append(make_var(iname, "input"))
        seen_inputs.add(iname)

    # ── Inputs: coupling variables received from other components ─────────────
    # Named "<src_var>_in" so they are distinct from the output of the same name.
    for c in conns:
        tgt_comp, _, _ = c["tgt"].partition(".")
        _, _, src_var  = c["src"].partition(".")
        if tgt_comp == name:
            iname = f"{src_var}_in"
            if iname not in seen_inputs:
                children.append(make_var(iname, "input"))
                seen_inputs.add(iname)

    # ── Inputs: parameters (sourced from _auto_ivc) ───────────────────────────
    for pname in param_names:
        if pname not in seen_inputs:
            children.append(make_var(pname, "input"))
            seen_inputs.add(pname)

    # ── Solver assignment ─────────────────────────────────────────────────────
    if in_cycle:
        nl_solver = ""
        ln_solver = ""
    elif comp_type == "Algebraic":
        nl_solver = "NL: Newton"
        ln_solver = "LN: Direct"
    else:
        nl_solver = "NL: RUNONCE"
        ln_solver = "LN: RUNONCE"

    return {
        "name":                    name,
        "type":                    "subsystem",
        "class":                   f"coupledmodels:{name}",
        "expressions":             None,
        "nonlinear_solver":        nl_solver,
        "nonlinear_solver_options": None,
        "linear_solver":           ln_solver,
        "linear_solver_options":   None,
        "subsystem_type":          "component",
        "is_parallel":             False,
        "component_type":          "implicit",   # always implicit — residual-based
        "children":                children,
        "options":                 {"type": comp_type},
    }

# ── 4. Build _auto_ivc node ───────────────────────────────────────────────────
ivc_children = []
ivc_idx      = 0
ivc_outputs  = []    # [(ivc_var_name, comp_name, param_name), ...]
for comp in comps:
    for pname in comp.get("param_names", []):
        ivc_var = f"v{ivc_idx}"
        ivc_children.append(make_var(ivc_var, "output"))
        ivc_outputs.append((ivc_var, comp["name"], pname))
        ivc_idx += 1

auto_ivc_node = {
    "name":                    "_auto_ivc",
    "type":                    "subsystem",
    "class":                   "openmdao.core.indep_var_comp:IndepVarComp",
    "expressions":             None,
    "nonlinear_solver":        "",
    "nonlinear_solver_options": None,
    "linear_solver":           "",
    "linear_solver_options":   None,
    "subsystem_type":          "component",
    "is_parallel":             False,
    "component_type":          "indep",
    "children":                ivc_children,
    "options":                 {},
}

# ── 5. Root group tree ────────────────────────────────────────────────────────
tree = {
    "name":                    "root",
    "type":                    "root",
    "class":                   "coupledmodels:MonolithicModel",
    "expressions":             None,
    "nonlinear_solver":        "NL: Newton",
    "nonlinear_solver_options": {"iprint": 2, "maxiter": 100, "atol": 1e-10, "rtol": 1e-10},
    "linear_solver":           "LN: Direct",
    "linear_solver_options":   {"iprint": 1},
    "component_type":          None,
    "subsystem_type":          "group",
    "is_parallel":             False,
    "children":                [auto_ivc_node] + [make_component(c) for c in comps],
    "options":                 {},
}

# ── 6. abs2prom ───────────────────────────────────────────────────────────────
abs2prom_input  = {}
abs2prom_output = {}

# State outputs: promoted to their own name
for comp in comps:
    cname = comp["name"]
    for s in comp.get("state_names", []):
        abs2prom_output[f"{cname}.{s}"] = s

# _auto_ivc outputs: promoted name = plain param name (matches component input promotion)
for (ivc_var, cname, pname) in ivc_outputs:
    abs2prom_output[f"_auto_ivc.{ivc_var}"] = pname

# Own-state self-inputs: promoted to "<state>_self"
for comp in comps:
    cname = comp["name"]
    for s in comp.get("state_names", []):
        abs2prom_input[f"{cname}.{s}_self"] = f"{s}_self"

# Coupling inputs: promoted to "<src_var>_in"
for c in conns:
    tgt_comp, _, _ = c["tgt"].partition(".")
    _, _, src_var  = c["src"].partition(".")
    abs2prom_input[f"{tgt_comp}.{src_var}_in"] = f"{src_var}_in"

# Parameter inputs: promoted to plain param name (matches _auto_ivc output promotion)
for (ivc_var, cname, pname) in ivc_outputs:
    abs2prom_input[f"{cname}.{pname}"] = pname

# ── 7. connections_list ───────────────────────────────────────────────────────
# Three kinds of connections:
#   (a) state → own self-input:   comp.state → comp.state_self
#   (b) coupling:                 src_comp.state → tgt_comp.state_in
#   (c) parameter:                _auto_ivc.vN → comp.param
connections_list = []
seen = set()

def add_conn(src, tgt):
    key = (src, tgt)
    if key not in seen:
        connections_list.append({"src": src, "tgt": tgt})
        seen.add(key)

# (a) Own self-inputs — each state feeds back into the same component
for comp in comps:
    cname = comp["name"]
    for sname in comp.get("state_names", []):
        add_conn(f"{cname}.{sname}", f"{cname}.{sname}_self")

# (b) Coupling connections
for c in conns:
    tgt_comp, _, _ = c["tgt"].partition(".")
    src_comp, _, src_var = c["src"].partition(".")
    add_conn(f"{src_comp}.{src_var}", f"{tgt_comp}.{src_var}_in")

# (c) Parameter connections from _auto_ivc
for (ivc_var, cname, pname) in ivc_outputs:
    add_conn(f"_auto_ivc.{ivc_var}", f"{cname}.{pname}")

# ── 8. declare_partials ───────────────────────────────────────────────────────
declare_partials = sorted(set(f"{c['tgt']} > {c['src']}" for c in connections_list))

# ── 9. sys_pathnames_list ─────────────────────────────────────────────────────
sys_pathnames_list = sorted(cycle_members)

# ── 10. Assemble model_data ───────────────────────────────────────────────────
model_data = {
    "tree":                  tree,
    "md5_hash":              None,
    "sys_pathnames_list":    sys_pathnames_list,
    "connections_list":      connections_list,
    "abs2prom":              {"input": abs2prom_input, "output": abs2prom_output},
    "driver": {
        "name":         "MonolithicSolver",
        "type":         "optimization",
        "options":      {},
        "opt_settings": None,
        "supports":     {},
    },
    "design_vars":           {},
    "responses":             {},
    "declare_partials_list": declare_partials,
    "options":               {},
}

# ── 11. Compress and inject into OpenMDAO index.html ─────────────────────────
json_bytes     = json.dumps(model_data, separators=(",", ":")).encode("utf-8")
compressed     = zlib.compress(json_bytes, level=9)
compressed_b64 = base64.b64encode(compressed).decode("ascii")

import openmdao
from openmdao.visualization.htmlpp import HtmlPreprocessor
from openmdao.utils.general_utils import default_noraise
from openmdao import __version__ as openmdao_version

openmdao_dir = os.path.dirname(inspect.getfile(openmdao))
vis_dir      = os.path.join(openmdao_dir, "visualization/n2_viewer")

html_vars = {
    "title":            f"OpenMDAO Model Hierarchy and N2 diagram: {title}",
    "embeddable":       "non-embedded-diagram",
    "openmdao_version": openmdao_version,
    "model_data":       model_data,
    "initial_path":     None,
}

import tempfile, re
tmp      = tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w")
tmp_name = tmp.name
tmp.close()

HtmlPreprocessor(
    os.path.join(vis_dir, "index.html"),
    tmp_name,
    allow_overwrite=True,
    var_dict=html_vars,
    json_dumps_default=default_noraise,
    verbose=False,
).run()

with open(tmp_name, "r", encoding="utf-8") as f:
    html = f.read()

html = re.sub(
    r'var compressedModel = "[^"]*"',
    f'var compressedModel = "{compressed_b64}"',
    html,
)

with open(outfile, "w", encoding="utf-8") as f:
    f.write(html)

os.unlink(tmp_name)
print(f"N2 diagram written to: {os.path.abspath(outfile)}")

