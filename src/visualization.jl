# --- XDSM Visualization Utility ---

"""
    generate_xdsm(model::MonolithicModel, t=0.0)
Automatically deduces the data flow between components by evaluating the
Jacobian sparsity pattern and prints an XDSM-like adjacency matrix.
Rows act as the targets (equations), columns act as the sources (variables).
"""
function generate_xdsm(model::MonolithicModel, t=0.0)
    J = get_jacobian(model, t)

    # Extract axes from the ComponentArray to find index ranges
    ax = getaxes(model.state)[1]
    comp_names = keys(ax)

    println("=== XDSM Dependency Matrix (Data Flow) ===")
    # Header
    print(rpad("Target \\ Source", 18))
    for source in comp_names
        print(rpad(source, 15))
    end
    println()

    # Rows
    for target in comp_names
        print(rpad(target, 18))
        for source in comp_names
            if source == target
                # Diagonal: The component itself
                print(rpad("[ " * string(target) * " ]", 15))
            else
                # Off-diagonal: Does the target's ODE depend on the source's state?
                target_idx = ax[target].idx
                source_idx = ax[source].idx

                # If any partial derivative is non-zero, there is a data dependency
                if couples(J, target_idx, source_idx)
                    print(rpad("    -->    ", 15))
                else
                    print(rpad("     .     ", 15))
                end
            end
        end
        println()
    end
    println("==========================================")
end

# --- N2 Diagram HTML Visualization ---

"""
    generate_n2(model::MonolithicModel; outfile="n2.html", title="CoupledModels N2 Diagram",
                show_browser=true, t=0.0,
                python=get(ENV, "COUPLEDMODELS_PYTHON", "python3"),
                script=joinpath(@__DIR__, "n2_gen.py"))

Generates a genuine OpenMDAO N2 HTML diagram for the coupled model by:
  1. Deriving the coupling topology from the Jacobian sparsity pattern.
  2. Writing a JSON description of the model to a temp file.
  3. Calling `n2_gen.py` (via Python) which builds the full OpenMDAO `model_data`
     dict, compresses it with zlib, and injects it into the real OpenMDAO
     `index.html` template — producing an N2 file identical to what
     `openmdao.api.n2()` would generate.

The result is a single self-contained HTML file that uses the official OpenMDAO
N2 JavaScript viewer (hierarchy tree, connection matrix, solver tree, etc.).

# Arguments
- `model`        : `MonolithicModel` to visualise.
- `outfile`      : Output filename (default `"n2.html"`).
- `title`        : Diagram title string.
- `show_browser` : If `true` (default), opens the file in the system browser.
- `t`            : Time at which to evaluate the Jacobian (default `0.0`).
- `python`       : Python executable to use (must have `openmdao` installed).
                   Defaults to the `COUPLEDMODELS_PYTHON` environment variable if
                   set, otherwise `"python3"`.
- `script`       : Path to `n2_gen.py` (defaults to same directory as this file).
"""
function generate_n2(model::MonolithicModel;
                     outfile      = "n2.html",
                     title        = "CoupledModels N2 Diagram",
                     show_browser = true,
                     t            = 0.0,
                     python       = get(ENV, "COUPLEDMODELS_PYTHON", "python3"),
                     script       = joinpath(@__DIR__, "n2_gen.py"))

    J    = get_jacobian(model, t)
    ax   = getaxes(model.state)[1]
    pax  = getaxes(model.params)[1]
    comps = collect(keys(ax))
    n    = length(comps)

    # ── Component type: ODE vs Algebraic ─────────────────────────────────────
    function comp_type(i)
        isempty(model.mass_diag) && return "ODE"
        idx = ax[comps[i]].idx
        all(j -> model.mass_diag[j] == 0.0, idx) ? "Algebraic" : "ODE"
    end

    # ── Symbolic names (fall back gracefully if not registered) ──────────────
    function state_names_for(c)
        haskey(model.var_names, c) ? model.var_names[c] :
            ["$(c)_$i" for i in 1:length(ax[c].idx)]
    end
    function param_names_for(c)
        haskey(model.param_names, c) ? model.param_names[c] :
            ["$(c)_p$i" for i in 1:length(pax[c].idx)]
    end

    # ── Coupling connections from Jacobian sparsity ───────────────────────────
    connections = Dict{String,String}[]

    for i in 1:n, j in 1:n
        i == j && continue
        tgt_comp = comps[i];  src_comp = comps[j]
        tgt_idx  = ax[tgt_comp].idx;  src_idx = ax[src_comp].idx
        couples(J, tgt_idx, src_idx) || continue

        src_snames = state_names_for(src_comp)
        for (ki, col) in enumerate(src_idx)
            couples(J, tgt_idx, col) || continue
            src_var = src_snames[ki]
            push!(connections, Dict(
                "src" => "$(src_comp).$(src_var)",
                "tgt" => "$(tgt_comp).$(src_var)",
            ))
        end
    end
    unique!(connections)

    # ── Build the JSON spec expected by n2_gen.py ─────────────────────────────
    comp_specs = [
        Dict(
            "name"        => string(comps[i]),
            "type"        => comp_type(i),
            "n_states"    => length(ax[comps[i]].idx),
            "n_params"    => length(pax[comps[i]].idx),
            "state_names" => state_names_for(comps[i]),
            "param_names" => param_names_for(comps[i]),
        )
        for i in 1:n
    ]

    model_spec = Dict(
        "components"  => comp_specs,
        "connections" => connections,
    )

    # ── Write JSON to a temp file ─────────────────────────────────────────────
    json_tmp = tempname() * ".json"
    open(json_tmp, "w") do io
        function to_json(v)
            if v isa AbstractDict
                pairs_str = join(["\"$(k)\": $(to_json(val))" for (k, val) in v], ", ")
                return "{$pairs_str}"
            elseif v isa AbstractVector
                return "[" * join(to_json.(v), ", ") * "]"
            elseif v isa AbstractString
                return "\"$(v)\""
            else
                return string(v)
            end
        end
        write(io, to_json(model_spec))
    end

    abs_out = abspath(outfile)

    # ── Call n2_gen.py ────────────────────────────────────────────────────────
    cmd = `$python $script $json_tmp $abs_out $title`
    result = run(pipeline(cmd; stdout=stdout, stderr=stderr))
    rm(json_tmp; force=true)

    if result.exitcode != 0
        error("n2_gen.py failed with exit code $(result.exitcode). " *
              "Make sure OpenMDAO is installed in the Python environment: $python")
    end

    if show_browser
        if Sys.isapple()
            run(`open $abs_out`; wait=false)
        elseif Sys.iswindows()
            run(`cmd /c start $abs_out`; wait=false)
        else
            run(`xdg-open $abs_out`; wait=false)
        end
    end

    return abs_out
end
