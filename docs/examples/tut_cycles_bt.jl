# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using WaveBifurcations
using LinearAlgebra: norm
using WaveContinuation: PALC
using WaveOrbits: CollocationMesh, OrbitSegment, PeriodicOrbit, mesh_base_grid,
                  evaluate_orbit, solve_orbit, solve_connecting_orbit

function tc_circle(M, m, d, p; radius = 1.0, speed = 1.0)
    mesh = CollocationMesh(M, m)
    t = 2π .* mesh_base_grid(mesh)
    vals = zeros(d, length(t))
    vals[1, :] .= radius .* cos.(t)
    vals[2, :] .= radius .* sin.(t)
    seg = OrbitSegment(mesh, vals, 2π / speed, p; converged = true, residual_norm = 0.0)
    return PeriodicOrbit(seg, ComplexF64[], Float64[]), t
end

# Act 1: Exact Stuart–Landau continuous adjoint PRC and pointwise conservation.
tc_sl_sys = BifurcationSystem((u, p) -> begin
    h = p[1] - u[1]^2 - u[2]^2
    [h * u[1] - p[2] * u[2], p[2] * u[1] + h * u[2]]
end; state_dim = 2, param_dim = 2)
tc_orb, tc_t = tc_circle(16, 6, 2, 0.25; radius = 0.5)
tc_prc = compute_prc(tc_sl_sys, tc_orb, [0.25, 1.0])
tc_expected_prc = transpose([-sin.(tc_t) cos.(tc_t)]) ./ 0.5
tc_prc_err = maximum(abs, tc_prc.prc .- tc_expected_prc)
@assert tc_prc_err < 1e-11 && tc_prc.normalization_error < 1e-11
println("Stuart–Landau PRC max error = ", round(tc_prc_err; sigdigits = 3),
        ", max |⟨Z, f⟩ − 1| = ", round(tc_prc.normalization_error; sigdigits = 3))
##
# Act 2: LPC, PD, and NS normal forms on analytical cycle benchmarks, plus PD switching.
tc_bautin_sys = BifurcationSystem((u, p) -> begin
    r2 = u[1]^2 + u[2]^2
    h = p[1] + p[2] * r2 - r2^2
    [h * u[1] - u[2], u[1] + h * u[2]]
end; state_dim = 2, param_dim = 2)
tc_flip_sys = BifurcationSystem((u, p) -> begin
    x, y, z, w = u
    h = 1 - x^2 - y^2
    t = p[1] - p[2] * (z^2 + w^2)
    [h * x - y, h * y + x, ((x - 1) * z + (y - 1) * w) / 2 + t * z,
     ((y + 1) * z - (1 + x) * w) / 2 + t * w]
end; state_dim = 4, param_dim = 2)
tc_torus_sys = BifurcationSystem((u, p) -> begin
    x, y, z, w, h = u
    a = 1 - x^2 - y^2
    b = p[1] - p[3] * h
    [a * x - y, a * y + x, b * z - p[2] * w, b * w + p[2] * z, z^2 + w^2 - h]
end; state_dim = 5, param_dim = 3)

tc_o_lpc, _ = tc_circle(8, 6, 2, -1.0)
tc_lpc = lpc_normal_form(tc_bautin_sys, tc_o_lpc, [-1.0, 2.0])
tc_o_pd, _ = tc_circle(8, 5, 4, 0.002)
tc_pd_pt = locate_cycle_bifurcation(tc_flip_sys, :PD, tc_o_pd, [0.0, 1.0])
tc_sw = switch_period_doubling(tc_flip_sys, tc_pd_pt, 0.1)
tc_pd_orb = solve_orbit(tc_sw.problem, tc_sw.segment, tc_sw.parameter; tol = 1e-11).segment
tc_o_ns, _ = tc_circle(8, 5, 5, 0.0)
tc_ns = ns_normal_form(tc_torus_sys, tc_o_ns, [0.0, 0.2, 1.0])
@assert abs(tc_lpc.b + 4.0) < 1e-8 && abs(tc_pd_pt.normal_form.c + 1 / (2π)) < 1e-8
@assert tc_pd_orb.converged && abs(tc_pd_orb.period - 4π) < 1e-8 && abs(tc_ns.d + 1 / π) < 1e-8
println("LPC b = ", round(tc_lpc.b; digits = 6), ", PD c = ", round(tc_pd_pt.normal_form.c; digits = 6),
        ", doubled T = ", round(tc_pd_orb.period; digits = 6), ", NS d = ", round(tc_ns.d; digits = 6))
##
# Act 3: Controlled breakdown — a coarse M = 3, m = 2 mesh breaks pointwise PRC invariance,
# and comparing c_PD against -1/(2π) confirms the 1/6 prefactor over the printed 1/3.
tc_coarse_orb, _ = tc_circle(3, 2, 2, 0.25; radius = 0.5)
tc_coarse_prc = compute_prc(tc_sl_sys, tc_coarse_orb, [0.25, 1.0])
tc_factor_ratio = abs(tc_pd_pt.normal_form.c / (-1 / (2π)))
@assert tc_coarse_prc.normalization_error > 1e-3 && abs(tc_factor_ratio - 1.0) < 1e-8
println("Coarse mesh PRC |⟨Z, f⟩ − 1| = ", round(tc_coarse_prc.normalization_error; sigdigits = 3),
        ", corrected c_PD / exact = ", round(tc_factor_ratio; digits = 8))
##
# Act 4: Refine the PRC mesh and monitor codimension-two cycle singularities along PD and NS curves.
tc_monitors = cycle_codim2_monitors(tc_torus_sys, :NS, tc_o_ns, [0.0, 0.2, 1.0])
tc_pd_curve = continue_pd(tc_flip_sys, tc_pd_pt.orbit, [0.0, -0.04], (1, 2);
                          method = PALC(step = 0.06, max_steps = 2))
tc_ns_curve = continue_ns(tc_torus_sys, tc_o_ns, [0.0, 0.246, 1.0], (1, 2);
                          method = PALC(step = 0.04, max_steps = 2))
@assert only(tc_pd_curve.codim2_points).kind === :GPD
@assert only(tc_ns_curve.codim2_points).kind === :R4
println("NS monitors = ", length(tc_monitors),
        ", PD curve detected = ", only(tc_pd_curve.codim2_points).kind,
        ", NS curve detected = ", only(tc_ns_curve.codim2_points).kind)
##
# Act 5: Launch a homoclinic orbit directly from a Bogdanov–Takens point into WaveOrbits.
tc_bt_sys = BifurcationSystem((x, p) -> [x[2], p[1] + p[2] * x[1] + x[1]^2 - x[1] * x[2]];
                              state_dim = 2, param_dim = 2)
tc_bt_nf = bogdanov_takens_normal_form(tc_bt_sys, zeros(2), zeros(2))
tc_pred = bt_homoclinic_predictor(tc_bt_sys, tc_bt_nf, 0.05)
tc_hprob = bt_to_homoclinic_problem(tc_bt_sys, tc_pred)
tc_hsol = solve_connecting_orbit(tc_hprob.problem, tc_hprob.guess, tc_hprob.parameter; tol = 1e-13)
tc_alpha1_sol = tc_hsol.segment.parameter
tc_melnikov = tc_alpha1_sol / tc_hprob.params[2]^2
@assert tc_hsol.segment.converged && tc_hsol.segment.residual_norm < 1e-12
@assert abs(tc_melnikov + 6 / 25) < 5e-3
println("BT homoclinic residual = ", round(tc_hsol.segment.residual_norm; sigdigits = 3),
        ", corrected α₁/α₂² = ", round(tc_melnikov; digits = 6), " (exact limit -0.24)")
