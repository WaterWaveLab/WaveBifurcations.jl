# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using WaveBifurcations
using LinearAlgebra: norm
using WaveOrbits: solve_orbit

# Exact baseline: 3D coupled graph Bautin system (ω = √2) whose invariant manifold
# z = φ(x, y) excites every multilinear form B, C, D, E while keeping l₁ = 0, l₂ = -1/√2.
function tn_bautin_graph(u, a)
    x, y, z = u
    w0 = sqrt(oftype(x, 2))
    r2 = x^2 + y^2
    e = z - (x^2 + x * y + y^3 + x^4)
    h = a[1] + r2 * (a[2] - r2)
    dx = x * h - y * (w0 + r2) + (x + x^2) * e
    dy = y * h + x * (w0 + r2) + (y + x * y) * e
    [dx, dy, -2 * e + (2 * x + y + 4 * x^3) * dx + (x + 3 * y^2) * dy]
end
tn_graph_sys = BifurcationSystem(tn_bautin_graph; state_dim = 3, param_dim = 2)
tn_sl_sys = BifurcationSystem((u, a) -> [(a[1] - u[1]^2 - u[2]^2) * u[1] - u[2],
    u[1] + (a[1] - u[1]^2 - u[2]^2) * u[2]]; state_dim = 2, param_dim = 1)
tn_sl_nf = hopf_normal_form(tn_sl_sys, zeros(2), [0.0]; param_index = 1)
tn_gh_f64 = bautin_normal_form(tn_graph_sys, zeros(3), zeros(2))
tn_l2_exact = -inv(sqrt(2.0))
@assert abs(tn_sl_nf.l1 + 1.0) < 1e-14 && abs(tn_gh_f64.l1) < 1e-14 && abs(tn_gh_f64.l2 - tn_l2_exact) < 1e-14
println("Stuart–Landau l₁ = ", round(tn_sl_nf.l1; digits = 12),
        ", 3D Bautin l₂ = ", round(tn_gh_f64.l2; digits = 12),
        ", |l₂ + 1/√2| = ", round(abs(tn_gh_f64.l2 - tn_l2_exact); sigdigits = 3))
##
# Codimension-two projections: Bogdanov–Takens (with quadratic unfolding K₀₂, K₁₁),
# Zero–Hopf (Gavrilov–Guckenheimer), and Double–Hopf (simple vs difficult).
tn_bt_sys = BifurcationSystem((u, a) -> begin
    b1 = a[1] + a[1] * a[2] + 3 * a[2]^2
    b2 = a[2] + 5 * a[2]^2
    [u[2], b1 + u[1]^2 + (b2 + u[1]) * u[2]]
end; state_dim = 2, param_dim = 2)
tn_zh_sys = BifurcationSystem((u, a) -> begin
    x, y, z = u
    r2 = y^2 + z^2
    h = a[2] - 3 * x + 4 * x^2 + 5 * r2
    w = 1 + 2 * x - 3 * x^2 + r2
    [a[1] + x^2 - 2 * r2 + 2 * x^3 + 3 * x * r2, h * y - w * z, w * y + h * z]
end; state_dim = 3, param_dim = 2)
tn_hh_sys = BifurcationSystem((u, a) -> begin
    x, y, z, t = u
    r1, r2 = x^2 + y^2, z^2 + t^2
    h1, h2 = a[1] - 2 * r1 + 3 * r2, a[2] + 4 * r1 - 5 * r2
    w1, w2 = 5 + r1 - r2, 3 - r1 + 2 * r2
    [h1 * x - w1 * y, w1 * x + h1 * y, h2 * z - w2 * t, w2 * z + h2 * t]
end; state_dim = 4, param_dim = 2)
tn_bt = bogdanov_takens_normal_form(tn_bt_sys, zeros(2), zeros(2))
tn_zh = zero_hopf_normal_form(tn_zh_sys, zeros(3), zeros(2))
tn_hh = double_hopf_normal_form(tn_hh_sys, zeros(4), zeros(2))
@assert tn_bt.K02 == [-6.0, -10.0] && tn_bt.K11 == [-1.0, 0.0]
@assert tn_zh.s == -1 && abs(tn_zh.theta + 3.0) < 1e-13 && tn_zh.gavrilov_case === :negative_negative
@assert abs(tn_hh.theta + 0.6) < 1e-13 && abs(tn_hh.delta + 2.0) < 1e-13 && tn_hh.case_kind === :simple
println("BT K₀₂ = ", tn_bt.K02, ", ZH θ = ", round(tn_zh.theta; digits = 4),
        ", HH (θ, δ) = (", round(tn_hh.theta; digits = 4), ", ", round(tn_hh.delta; digits = 4), ")")
##
# Controlled breakdown: 5th-order central finite differences on D⁵f[v,v,v,v,v] suffer
# severe cancellation in Float64, stalling many orders above machine precision.
function tn_fd5(f, x, v, h)
    (f(x + 3h * v) - 4f(x + 2h * v) + 5f(x + h * v) -
     5f(x - h * v) + 4f(x - 2h * v) - f(x - 3h * v)) / (2h^5)
end
tn_v = [1.0, 0.0, 0.0]
tn_exact_E = multilinear_E(tn_graph_sys, zeros(3), zeros(2), tn_v, tn_v, tn_v, tn_v, tn_v)
tn_hs = 10.0 .^ range(-4.0, -0.5; length = 36)
tn_fd_errs = [norm(tn_fd5(x -> tn_bautin_graph(x, zeros(2)), zeros(3), tn_v, h) - tn_exact_E) /
              max(1.0, norm(tn_exact_E)) for h in tn_hs]
tn_fd_best = minimum(tn_fd_errs)
@assert tn_fd_best > 1e-6 && norm(tn_exact_E) > 10.0
println("Best O(h²) central 5th-order FD relative error in Float64 = ", round(tn_fd_best; sigdigits = 3))
##
# Principled recovery: polarized Taylor jets evaluate Bautin l₂ cleanly across
# Float32, Float64, Double64, and BigFloat with zero step-size tuning.
push!(LOAD_PATH, joinpath(pkgdir(WaveBifurcations), "test"))
using DoubleFloats: Double64
pop!(LOAD_PATH)
tn_prec_errs = Dict{String, Float64}()
for (label, T) in (("Float32", Float32), ("Float64", Float64),
                   ("Double64", Double64), ("BigFloat", BigFloat))
    b = bautin_normal_form(tn_graph_sys, zeros(T, 3), zeros(T, 2))
    err = Float64(abs(b.l2 + inv(sqrt(T(2)))))
    tn_prec_errs[label] = err
end
@assert tn_prec_errs["Float32"] < 1e-5 && tn_prec_errs["Float64"] < 1e-14
@assert tn_prec_errs["Double64"] < 1e-30 && tn_prec_errs["BigFloat"] < 1e-70
println("Taylor-jet Bautin |l₂ + 1/√2|: Float64 = ", round(tn_prec_errs["Float64"]; sigdigits = 3),
        ", Double64 = ", round(tn_prec_errs["Double64"]; sigdigits = 3),
        ", BigFloat = ", round(tn_prec_errs["BigFloat"]; sigdigits = 3))
##
# Switch from the located supercritical Hopf point onto a WaveOrbits periodic orbit.
tn_hpt = locate_hopf(tn_sl_sys, zeros(2), [0.0], 1)
tn_sw = switch_hopf_to_cycle(tn_sl_sys, tn_hpt, 0.1)
tn_orbit = solve_orbit(tn_sw.problem, tn_sw.segment, tn_sw.parameter)
tn_rad_err = maximum(abs(norm(col) - 0.1) for col in eachcol(tn_orbit.segment.values))
@assert tn_orbit.segment.converged && abs(tn_orbit.segment.period - 2π) < 1e-9 && tn_rad_err < 1e-8
println("Switched cycle period = ", round(tn_orbit.segment.period; digits = 8),
        ", max radius error = ", round(tn_rad_err; sigdigits = 3))
