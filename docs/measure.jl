# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Run from the package root:
# julia --startup-file=no -O0 --project=. -e 'include("docs/measure.jl"); include("docs/measure_tutorials.jl")'

using Printf: @sprintf
using LinearAlgebra: norm
using WaveBifurcations
push!(LOAD_PATH, joinpath(pkgdir(WaveBifurcations), "test"))
using DoubleFloats: Double64
pop!(LOAD_PATH)
using WaveContinuation: PALC, continue_branch
using WaveOrbits: CollocationMesh, OrbitSegment, PeriodicOrbit, HomoclinicProblem,
                  ReversibleSymmetry, mesh_base_grid, evaluate_orbit, solve_connecting_orbit

include("examples/tut_equilibria.jl")
include("examples/tut_normal_forms.jl")
include("examples/tut_spatial_wilton.jl")
include("examples/tut_cycles_bt.jl")
include("examples/tut_maps_snaking.jl")

const MEASURE_CREDIT = "# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)"
const MEASURE_NUMBERS = Dict{String, NamedTuple}()

function measure_csv(key, header, rows)
    data = collect(rows)
    width = length(split(header, ','))
    @assert !isempty(data)
    @assert all(row -> length(row) == width &&
        all(v -> v isa AbstractString ? !isempty(v) : isfinite(v), row), data) key
    mkpath(joinpath(@__DIR__, "data"))
    open(joinpath(@__DIR__, "data", key * ".csv"), "w") do io
        println(io, MEASURE_CREDIT)
        println(io, header)
        for row in data
            println(io, join(measure_cell.(row), ','))
        end
    end
    println(key, "  ", length(data), " rows")
end
measure_cell(x::Integer) = string(x)
measure_cell(x::AbstractFloat) = string(Float64(x))
measure_cell(s::AbstractString) = occursin(r"[,\n\r\"]", s) ?
    "\"" * replace(s, "\"" => "\"\"") * "\"" : s

measure_sci(x) = @sprintf("%.3e", Float64(x))
measure_number(key, value, digits = 0) = MEASURE_NUMBERS[key] = (; value, digits)

function measure_json(s::AbstractString)
    @assert !any(iscntrl, s)
    "\"" * replace(s, "\\" => "\\\\", "\"" => "\\\"") * "\""
end
measure_json(x::Real) = (@assert isfinite(x); string(x))
measure_json(xs::Union{Tuple, AbstractVector}) = "[" * join(measure_json.(xs), ", ") * "]"
function measure_json(item::NamedTuple)
    props = (measure_json(string(k)) * ": " * measure_json(v) for (k, v) in pairs(item))
    "{" * join(props, ", ") * "}"
end
function measure_write_numbers()
    open(joinpath(@__DIR__, "numbers.json"), "w") do io
        println(io, "{")
        names = sort!(collect(keys(MEASURE_NUMBERS)))
        for (j, name) in enumerate(names)
            item = MEASURE_NUMBERS[name]
            print(io, "  ", measure_json(name), ": ", measure_json(item))
            println(io, j == length(names) ? "" : ",")
        end
        println(io, "}")
    end
end

function run_main_measurements()
    # Quickstart Kawahara focusing check
    first_nf = hamiltonian_hopf_normal_form(kawahara_spatial_system(; nu = 1.0, gamma = 0.0), zeros(4), [2.0])
    measure_number("kawaharaQ2Err", measure_sci(abs(first_nf.q2 - (-19 / 18))))

    # Hero Figure (left): Bautin 2-param diagram (Hopf line + LPC parabola + GH point)
    hero_rows = Vector{Tuple{String, Float64, Float64}}()
    hc_bautin = continue_hopf(te_bautin_sys, zeros(2), [0.0, -0.8], (1, 2);
        method = PALC(step = 0.08, max_step = 0.1, direction = 1, max_steps = 25))
    for p in hc_bautin.params
        push!(hero_rows, ("hopf", p[2], p[1]))
    end
    o_lpc, _ = tc_circle(10, 5, 2, -0.01; radius = sqrt(0.1))
    lp_start = locate_cycle_bifurcation(tc_bautin_sys, :LPC, o_lpc, [-0.01, 0.2])
    lpc_curve = continue_lpc(tc_bautin_sys, lp_start.orbit, lp_start.params, (1, 2);
        method = PALC(step = 0.05, max_step = 0.08, direction = 1, max_steps = 48))
    for p in lpc_curve.params
        push!(hero_rows, ("lpc", p[2], p[1]))
    end
    push!(hero_rows, ("gh", 0.0, 0.0))
    measure_csv("hero_bautin_curves", "series,alpha2,alpha1", hero_rows)

    # Hero Figure (right): 1D Swift–Hohenberg L₀, L_π snaking ladder + rungs
    x1d = tm_sh1d.metadata[:x]
    dx1d = x1d[2] - x1d[1]
    l2n(u) = sqrt(dx1d * sum(abs2, u))
    snake_rows = Vector{Tuple{String, Float64, Float64}}()
    for (tag, bname) in (("L0", :L0), ("Lpi", :Lpi))
        for pt in tm_snake.branches[bname]
            push!(snake_rows, (tag, pt.parameter, l2n(pt.state)))
        end
    end
    rung_idx = 0
    for q in tm_snake.rung_bifurcations
        q.switched || continue
        rung_idx += 1
        rung_idx > 3 && break
        for pt in q.rung
            push!(snake_rows, ("rung_$(rung_idx)", pt.parameter, l2n(pt.state)))
        end
    end
    measure_csv("hero_snaking_1d", "branch,r,l2norm", snake_rows)
    measure_number("snakingL0Folds", tm_l0_folds)
    measure_number("snakingLpiFolds", tm_lpi_folds)

    # Equilibria figure: cusp curve + BT squared Hopf frequency curve
    fc_full = continue_fold(te_cp_sys, [0.4], [-2 * 0.4^3, 3 * 0.4^2], (1, 2);
        method = PALC(step = 0.025, max_step = 0.035, direction = -1, max_steps = 45))
    measure_csv("equilibria_cusp_curve", "u,alpha1,alpha2",
        [(u[1], p[1], p[2]) for (u, p) in zip(fc_full.states, fc_full.params)])
    hc_bt = continue_hopf(te_bt_sys, [-0.25, 0.0], [-0.0625, 0.25], (1, 2);
        method = PALC(step = 0.025, max_step = 0.035, direction = -1, max_steps = 26))
    measure_csv("equilibria_hopf_kappa", "step,u1,alpha1,alpha2,kappa",
        [(i, hc_bt.states[i][1], hc_bt.params[i][1], hc_bt.params[i][2], hc_bt.aux[i][1])
         for i in eachindex(hc_bt.states)])

    # Normal forms figure: 5th-order FD U-curve + 4-precision AD table
    measure_csv("bautin_fd_curve", "h,rel_err",
        [(h, e) for (h, e) in zip(tn_hs, tn_fd_errs)])
    measure_number("bautinL2FdBestErr", measure_sci(tn_fd_best))
    # Exact analytical E(e₁, e₁, e₁, e₁, e₁) on tn_bautin_graph is (-240, 0, -240)
    exact_E_vec = [-240.0, 0.0, -240.0]
    e_ad_rel = max(norm(tn_exact_E - exact_E_vec) / norm(exact_E_vec), 1e-16)
    # Bazykin predator-prey BT benchmark (Kuznetsov 2023, pp. 630–631): exact K₀₂ = (64/343, 60/343)
    bazykin_sys = BifurcationSystem((u, a) -> begin
        x, y = u
        loss = x * y / (1 + a[1] * x)
        [x - loss, loss - (3 * y) / 2 - a[2] * y^2]
    end; state_dim = 2, param_dim = 2)
    prec_rows = Vector{Tuple{String, Float64, Float64, Float64}}()
    for (label, T) in (("Float32", Float32), ("Float64", Float64),
                       ("Double64", Double64), ("BigFloat", BigFloat))
        b = bautin_normal_form(tn_graph_sys, zeros(T, 3), zeros(T, 2))
        bt_t = bogdanov_takens_normal_form(bazykin_sys, T[9, 4], T[inv(T(3)), T(3) / T(16)])
        e_vec_t = multilinear_E(tn_graph_sys, zeros(T, 3), zeros(T, 2),
                                T[1, 0, 0], T[1, 0, 0], T[1, 0, 0], T[1, 0, 0], T[1, 0, 0])
        ex_t = T[-240, 0, -240]
        e_rel_t = max(Float64(norm(e_vec_t - ex_t) / norm(ex_t)), 1e-77)
        e_l2 = max(Float64(abs(b.l2 + inv(sqrt(T(2))))), 1e-77)
        e_k02 = max(Float64(norm(bt_t.K02 - T[T(64) / T(343), T(60) / T(343)])), 1e-77)
        push!(prec_rows, (label, e_l2, e_k02, e_rel_t))
    end
    measure_csv("bautin_ad_precision", "precision,bautin_err,bt_k02_err,e_rel_err", prec_rows)
    measure_number("bautinL2Float64Err", measure_sci(tn_prec_errs["Float64"]))
    measure_number("bautinL2Double64Err", measure_sci(tn_prec_errs["Double64"]))
    measure_number("bautinL2BigFloatErr", measure_sci(max(tn_prec_errs["BigFloat"], 1e-77)))

    # Spatial dynamics + Wilton figure
    nus_grid = collect(range(0.0, 1.3; length = 53))
    q2_rows = map(nus_grid) do nu
        q2n = hamiltonian_hopf_normal_form(ts_kaw, zeros(4), [2.0, 0.0, nu, 1.0];
                                           param_index = 2, k0 = 1.0).q2
        (nu, q2n, 3 / 4 - 19 * nu^2 / 18)
    end
    measure_csv("spatial_q2_sweep", "nu,q2_num,q2_exact", q2_rows)

    x_env = ts_env_sol.period .* mesh_base_grid(ts_env_sol.mesh)
    u_crest = ts_env_sol.values[1, :]
    u_trough = ts_env_pi.values[1, :]
    measure_csv("spatial_envelope_profile", "x,u_crest,u_trough",
        [(x_env[i], u_crest[i], u_trough[i]) for i in eachindex(x_env)])

    kds = 10.0 .^ range(-1.5, 1.0; length = 61)
    measure_csv("spatial_wilton_bond", "kd,tau2,tau3,tau4",
        [(kd, wilton_critical_bond(2; kd), wilton_critical_bond(3; kd),
          wilton_critical_bond(4; kd)) for kd in kds])
    measure_number("wiltonDeepBond2", ts_tau_deep2, 1)

    # Cycles PRC + BT homoclinic figure
    t_prc = 2π .* tc_prc.tau
    Z1_ex = -sin.(t_prc) ./ 0.5
    Z2_ex = cos.(t_prc) ./ 0.5
    id_errs = map(eachindex(tc_prc.tau)) do i
        u = evaluate_orbit(tc_orb.segment, tc_prc.tau[i])
        f = evaluate_rhs(tc_sl_sys, u, [0.25, 1.0])
        abs(tc_prc.prc[1, i] * f[1] + tc_prc.prc[2, i] * f[2] - 1.0)
    end
    measure_csv("cycles_prc_stuart", "tau,Z1_num,Z2_num,Z1_exact,Z2_exact,dZ1_num,dZ2_num,id_err",
        [(tc_prc.tau[i], tc_prc.prc[1, i], tc_prc.prc[2, i], Z1_ex[i], Z2_ex[i],
          tc_prc.dprc[1, i], tc_prc.dprc[2, i], max(id_errs[i], 1e-16))
         for i in eachindex(tc_prc.tau)])
    measure_number("prcMaxIdentityErr", measure_sci(tc_prc.normalization_error))

    bt_eps = [0.03, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25]
    bt_rows = map(bt_eps) do eps
        pr = bt_homoclinic_predictor(tc_bt_sys, tc_bt_nf, eps)
        hp = bt_to_homoclinic_problem(tc_bt_sys, pr)
        sol = solve_connecting_orbit(hp.problem, hp.guess, hp.parameter; tol = 1e-13)
        @assert sol.segment.converged
        a1_sol = sol.segment.parameter
        a2_sol = hp.params[2]
        (eps, a1_sol, a2_sol, a1_sol / a2_sol^2, sol.segment.residual_norm)
    end
    measure_csv("cycles_bt_homoclinic", "eps,alpha1,alpha2,ratio,residual", bt_rows)
    measure_number("btHomoclinicResidual", measure_sci(tc_hsol.segment.residual_norm))

    tau_bt = mesh_base_grid(tc_hsol.segment.mesh)
    measure_csv("cycles_bt_profile", "tau,u1,u2",
        [(tau_bt[i], tc_hsol.segment.values[1, i], tc_hsol.segment.values[2, i])
         for i in eachindex(tau_bt)])

    # Maps Hénon cascade + 1D snaking profiles
    hen_rows = Vector{Tuple{Float64, Float64, Int}}()
    b_hen = 0.2
    for a in range(-0.15, 0.48; length = 35)
        disc = (1 - b_hen)^2 + 4 * a
        disc >= 0 || continue
        x_fp = (-(1 - b_hen) + sqrt(disc)) / 2
        push!(hen_rows, (a, x_fp, 1))
    end
    a_pd = 3 * (1 - b_hen)^2 / 4
    for a in range(a_pd + 0.005, 0.85; length = 35)
        disc2 = 4 * a - 3 * (1 - b_hen)^2
        disc2 >= 0 || continue
        x_p = ((1 - b_hen) + sqrt(disc2)) / 2
        x_m = ((1 - b_hen) - sqrt(disc2)) / 2
        push!(hen_rows, (a, x_p, 2))
        push!(hen_rows, (a, x_m, 2))
    end
    measure_csv("maps_henon_cascade", "a,x1,period", hen_rows)

    prof_rows = Vector{Tuple{String, Float64, Float64}}()
    l0_pts = tm_snake.branches[:L0]
    lpi_pts = tm_snake.branches[:Lpi]
    idxs = unique(clamp.(round.(Int, [1, length(l0_pts) * 0.45, length(l0_pts)]), 1, length(l0_pts)))
    for (k, idx) in enumerate(idxs)
        u = l0_pts[idx].state
        for i in eachindex(x1d)
            push!(prof_rows, ("L0_s$(k)", x1d[i], u[i]))
        end
    end
    u_pi = lpi_pts[end].state
    for i in eachindex(x1d)
        push!(prof_rows, ("Lpi_end", x1d[i], u_pi[i]))
    end
    measure_csv("maps_snaking_profiles", "label,x,u", prof_rows)

    measure_write_numbers()
end

run_main_measurements()
