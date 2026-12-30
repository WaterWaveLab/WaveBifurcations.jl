# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using WaveBifurcations
using LinearAlgebra: norm

# Act 1: Logistic and Hénon flip bifurcations via exact chain-rule Taylor jets.
tm_log = DiscreteMapSystem((x, p) -> [p[1] * x[1] * (1 - x[1])]; state_dim = 1)
tm_hen = DiscreteMapSystem((x, p) -> [p[1] - x[1]^2 + p[2] * x[2], x[1]]; state_dim = 2, param_dim = 2)
tm_pd_log = locate_map_bifurcation(tm_log, :PD_map, [0.64], [2.95])
tm_pair = switch_map_period_doubling(tm_log, tm_pd_log, 0.02)
tm_pd_hen = locate_map_bifurcation(tm_hen, :PD_map, [0.42, 0.42], [0.47, 0.2])
@assert tm_pd_log.converged && abs(tm_pd_log.params[1] - 3.0) < 1e-12 && abs(tm_pd_log.normal_form.b - 9.0) < 1e-12
@assert norm(iterate_map(tm_log, tm_pair.x_plus, tm_pair.params) - tm_pair.x_minus) < 1e-12
@assert tm_pd_hen.converged && abs(tm_pd_hen.params[1] - 3 * 0.8^2 / 4) < 1e-12
println("Logistic flip α = ", round(tm_pd_log.params[1]; digits = 6),
        ", b = ", round(tm_pd_log.normal_form.b; digits = 4),
        ", Hénon flip a(b=0.2) = ", round(tm_pd_hen.params[1]; digits = 6))
##
# Act 2: Strong 1:4 resonance (R4) across |A| = 1 and Poincaré return map from an ODE.
tm_r4_sys = DiscreteMapSystem((x, p) -> begin
    a, b = x
    r = a^2 + b^2
    [-b - p[1] * r * b + p[2] * (3 * a^2 * b - b^3),
      a + p[1] * r * a + p[2] * (a^3 - 3 * a * b^2)]
end; state_dim = 2, param_dim = 2)
tm_r4_inner = map_resonance_normal_form(tm_r4_sys, :R4, zeros(2), [2.0, 1.0])
tm_r4_outer = map_resonance_normal_form(tm_r4_sys, :R4, zeros(2), [1.0, 2.0])
tm_ode = BifurcationSystem((u, p) -> begin
    h = p[1] - u[1]^2 - u[2]^2
    [h * u[1] - u[2], u[1] + h * u[2]]
end; state_dim = 2, param_dim = 1)
tm_pmap = poincare_map_system(tm_ode, [0.5, 0.0], [0.0, 1.0]; dt = 0.01)
tm_pmul = evaluate_state_jacobian(tm_pmap, [0.5], [0.25])[1]
@assert abs(tm_r4_inner.arnold_A) > 1.0 && abs(tm_r4_outer.arnold_A) < 1.0
@assert abs(tm_pmul - exp(-π)) < 1e-8
println("R4 |A| = (", round(abs(tm_r4_inner.arnold_A); digits = 4), ", ",
        round(abs(tm_r4_outer.arnold_A); digits = 4), "), Poincaré multiplier err = ",
        round(abs(tm_pmul - exp(-π)); sigdigits = 3))
##
# Act 3: Controlled breakdown — 2D hexagonal Swift–Hohenberg has a 6D D₆ kernel at r = 0,
# where naive 1D branch switching cannot separate rolls from transcritical hexagons.
tm_sh2d = swift_hohenberg_2d_system(9, 9; Lx = 4π, Ly = 4π / sqrt(3.0))
tm_eq_chk = check_equivariance(tm_sh2d, cos.(1.0:81.0), [0.0, 1.0])
tm_iso = kernel_isotropy_subgroups(tm_sh2d, zeros(81), [0.0, 1.0])
tm_abe = algebraic_bifurcation_equations(tm_sh2d, zeros(81), [0.0, 1.0])
@assert tm_eq_chk.is_equivariant && size(tm_abe.m) == (6, 6)
println("2D D₆ equivariant = ", tm_eq_chk.is_equivariant, ", kernel dim = ", size(tm_abe.m, 1),
        ", isotropy subgroups = ", length(tm_iso))
##
# Act 4: Principled recovery — D₆ Algebraic Bifurcation Equations separate transcritical
# hexagons (H⁺/H⁻) from pitchfork rolls with verified small residuals.
tm_seeds = switch_equivariant_branch(tm_sh2d, zeros(81), [0.0, 1.0]; eps_amp = 0.01)
tm_hex = filter(s -> s.bifurcation_type === :transcritical, tm_seeds)
tm_rolls = filter(s -> startswith(string(s.subgroup.name), "roll_"), tm_seeds)
@assert Set(s.subgroup.name for s in tm_hex) == Set((:Hplus, :Hminus))
@assert !isempty(tm_rolls) && all(s -> norm(tm_sh2d.rhs(s.u0, s.params), Inf) < 2e-5, tm_seeds)
println("D₆ seeds: hexagons = ", length(tm_hex), ", rolls = ", length(tm_rolls),
        ", H⁺ r = ", round(tm_hex[1].params[1]; digits = 4))
##
# Act 5: Trace 1D cubic–quintic Swift–Hohenberg L₀ and L_π homoclinic snaking with rungs.
tm_sh1d = swift_hohenberg_1d_system(121)
tm_snake = continue_snaking_1d(tm_sh1d, [-0.2, 2.0]; max_steps = 45, rung_steps = 12)
tm_l0_folds = length(tm_snake.folds[:L0])
tm_lpi_folds = length(tm_snake.folds[:Lpi])
tm_rungs = count(q -> q.connected, tm_snake.rung_bifurcations)
@assert tm_l0_folds >= 4 && tm_lpi_folds >= 4 && tm_rungs >= 2
println("1D snaking folds (L₀, L_π) = (", tm_l0_folds, ", ", tm_lpi_folds,
        "), pinning window = ", round.(tm_snake.snaking_window; digits = 4),
        ", connected rungs = ", tm_rungs)
