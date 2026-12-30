# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using WaveBifurcations
using LinearAlgebra: Diagonal, norm
using WaveContinuation: PALC, continue_branch

# Hand prediction: the cubic cusp f(u, α) = α₁ + α₂ u − u³ folds along
# α₁² − (4/27)α₂³ = 0, and the Bautin oscillator has a Hopf point at α₁ = 0, ω = 1.
te_cp_sys = BifurcationSystem((u, a) -> [a[1] + a[2] * u[1] - u[1]^3]; state_dim = 1, param_dim = 2)
te_bautin_sys = BifurcationSystem((u, a) -> begin
    x, y = u
    r2 = x^2 + y^2
    h = a[1] + r2 * (a[2] - r2)
    [h * x - y, x + h * y]
end; state_dim = 2, param_dim = 2)

te_fold = locate_equilibrium_fold(te_cp_sys, [0.55], [-0.20, 0.75], 1)
te_hopf = locate_hopf(te_bautin_sys, [0.05, -0.05], [0.04, -0.2], 1)
@assert te_fold.converged && abs(te_fold.u[1] - 0.5) < 1e-12 && abs(te_fold.params[1] + 0.25) < 1e-12
@assert te_hopf.converged && abs(te_hopf.params[1]) < 1e-12 && abs(te_hopf.omega - 1.0) < 1e-12
println("Located fold at (u, α₁) = (", round(te_fold.u[1]; digits = 6), ", ",
        round(te_fold.params[1]; digits = 6), "), Hopf at (α₁, ω) = (",
        round(te_hopf.params[1]; digits = 12), ", ", round(te_hopf.omega; digits = 6), ")")
##
# Two-parameter fold continuation crosses the cusp at (0, 0), and squared-operator
# Hopf continuation crosses κ = ω² = 0 cleanly at a Bogdanov–Takens point.
te_bt_sys = BifurcationSystem((u, a) -> [u[2], a[1] + u[1]^2 + (a[2] + u[1]) * u[2]];
                              state_dim = 2, param_dim = 2)
te_fold_curve = continue_fold(te_cp_sys, [0.2], [-0.016, 0.12], (1, 2);
    method = PALC(step = 0.037, max_step = 0.05, direction = -1, max_steps = 12))
te_hopf_curve = continue_hopf(te_bt_sys, [-0.1, 0.0], [-0.01, 0.1], (1, 2);
    method = PALC(step = 0.037, max_step = 0.05, direction = -1, max_steps = 12))
te_cp_hit = only(te_fold_curve.codim2_points)
te_bt_hit = only(te_hopf_curve.codim2_points)
@assert te_cp_hit.kind === :CP && norm(te_cp_hit.params) < 1e-11
@assert te_bt_hit.kind === :BT && first(te_hopf_curve.aux)[1] > 0 > last(te_hopf_curve.aux)[1]
println("Cusp hit residual = ", round(te_cp_hit.residual_norm; sigdigits = 3),
        ", Hopf curve κ crosses from ", round(first(te_hopf_curve.aux)[1]; digits = 4),
        " to ", round(last(te_hopf_curve.aux)[1]; digits = 4))
##
# Controlled breakdown: det(2 A ⊙ I) vanishes identically at a real neutral saddle (±1),
# so a bare sign change of ψ_H cannot distinguish a Hopf crossing from a saddle.
te_saddle_sys = BifurcationSystem((u, a) -> [(1 + a[1]) * u[1], (a[1] - 1) * u[2]];
                                  state_dim = 2, param_dim = 1)
te_psi_saddle = hopf_test_function([1.0 0.0; 0.0 -1.0])
te_rejected = try
    locate_hopf(te_saddle_sys, zeros(2), [0.0], 1)
    false
catch err
    err isa ArgumentError
end
@assert te_psi_saddle == 0.0 && te_rejected
println("Neutral saddle ψ_H = ", te_psi_saddle, ", direct locate_hopf rejected = ", te_rejected)
##
# Principled recovery: branch detection separates :H from :neutral_saddle, and
# Lyapunov–Schmidt classification distinguishes all Table 2.3 germs using g_vvv.
te_sl_sys = BifurcationSystem((u, a) -> [(a[1] - u[1]^2 - u[2]^2) * u[1] - u[2],
    u[1] + (a[1] - u[1]^2 - u[2]^2) * u[2]]; state_dim = 2, param_dim = 1)
te_br_sl = continue_branch(equilibrium_zero_problem(te_sl_sys, [0.0]), zeros(2), -0.16,
                           PALC(step = 0.07, max_step = 0.08, max_steps = 7))
te_br_sad = continue_branch(equilibrium_zero_problem(te_saddle_sys, [0.0]), zeros(2), -0.16,
                            PALC(step = 0.07, max_step = 0.08, max_steps = 7))
te_det_sl = only(detect_equilibrium_bifurcations(te_sl_sys, te_br_sl, [0.0]))
te_det_sad = only(detect_equilibrium_bifurcations(te_saddle_sys, te_br_sad, [0.0]))
@assert te_det_sl.kind === :H && te_det_sad.kind === :neutral_saddle

te_germs = (
    ((x, l) -> x^2 - l, :fold),
    ((x, l) -> x * (x - l), :transcritical),
    ((x, l) -> x^2 + l^2, :isola_center),
    ((x, l) -> x^3 - l * x, :pitchfork_supercritical),
    ((x, l) -> x^3 + l, :hysteresis),
    ((x, l) -> x^2 + l^3, :asymmetric_cusp),
    ((x, l) -> x^2 + l^4, :higher_degenerate),
    ((x, l) -> x^3 + l^2, :winged_cusp),
)
for (g, expected) in te_germs
    s = BifurcationSystem((u, a) -> [g(u[1], a[1])]; state_dim = 1, param_dim = 1)
    @assert classify_singularity(s, [0.0], [0.0]).singularity === expected
end
te_ac = lyapunov_schmidt(BifurcationSystem((u, a) -> [u[1]^2 + a[1]^3]; state_dim = 1, param_dim = 1),
                         [0.0], [0.0])
@assert te_ac.g_vvv ≈ 6.0
println("Detected kinds = (", te_det_sl.kind, ", ", te_det_sad.kind,
        "), asymmetric cusp g_vvv = ", round(te_ac.g_vvv; digits = 4))
##
# Scale up with Krylov–Schur monitoring (Stewart 2002) and refine codim-2 in Double64.
push!(LOAD_PATH, joinpath(pkgdir(WaveBifurcations), "test"))
using DoubleFloats: Double64
pop!(LOAD_PATH)
te_bigA = Matrix(Diagonal(-collect(1.0:45.0)))
te_bigA[1:2, 1:2] = [0.01 -1.0; 1.0 0.01]
te_krylov_val = hopf_test_function(te_bigA; method = :krylov, nev = 4)
te_cp_dd = locate_codim2(te_cp_sys, :CP, Double64[0.02], Double64[0.01, 0.02], (1, 2))
@assert abs(te_krylov_val - 0.02) < 1e-11 && te_cp_dd.converged && norm(te_cp_dd.params) < 1e-28
println("45D Krylov Hopf monitor = ", round(te_krylov_val; digits = 8),
        ", Double64 cusp param norm = ", round(Float64(norm(te_cp_dd.params)); sigdigits = 3))
