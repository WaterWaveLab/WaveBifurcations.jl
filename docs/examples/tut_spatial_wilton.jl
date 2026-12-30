# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using WaveBifurcations
using LinearAlgebra: norm
using WaveOrbits: HomoclinicProblem, ReversibleSymmetry, mesh_base_grid, solve_connecting_orbit

# Act 1: Reversible 0²⁺ normal form of the steady Korteweg–de Vries equation.
ts_kdv = kdv_spatial_system()
ts_rev = check_reversibility(ts_kdv, [1.0, -2.0], [1.0])
ts_nf02 = reversible_02_normal_form(ts_kdv, zeros(2), [0.0])
ts_pred02 = reversible_02_solitary_predictor(ts_nf02, 1.0)
ts_x02 = ts_pred02.period .* mesh_base_grid(ts_pred02.mesh)
ts_exact02 = sech.(ts_x02 ./ 2) .^ 2
ts_err02 = maximum(abs, ts_pred02.values[1, :] .- ts_exact02)
@assert ts_rev.is_reversible && ts_nf02.kind === :plus && ts_err02 < 1e-14
println("KdV 0²⁺ (c₁, c₂, c₃) = ", (ts_nf02.c1, ts_nf02.c2, ts_nf02.c3),
        ", predictor max error = ", round(ts_err02; sigdigits = 3))
##
# Act 2: Sweep ν at γ = 1 in u⁗ + P u″ + (1 + μ) u − ν u² + γ u³ = 0 at P = 2
# to verify q₂(ν) = 3/4 − (19/18)ν² and the focusing threshold ν_c = √(27/38).
ts_kaw = kawahara_spatial_system()
ts_nu_crit = sqrt(27 / 38)
ts_nus = [0.0, 0.5, 0.8, ts_nu_crit, 1.0, 1.2]
ts_q2s = [hamiltonian_hopf_normal_form(ts_kaw, zeros(4), [2.0, 0.0, nu, 1.0];
                                       param_index = 2, k0 = 1.0).q2 for nu in ts_nus]
ts_q2_exact = [3 / 4 - 19 * nu^2 / 18 for nu in ts_nus]
@assert maximum(abs, ts_q2s .- ts_q2_exact) < 1e-13
println("Focusing threshold ν_c = ", round(ts_nu_crit; digits = 6),
        ", max |q₂ − q₂_exact| = ", round(maximum(abs, ts_q2s .- ts_q2_exact); sigdigits = 3))
##
# Act 3: Controlled breakdown — requesting a bright envelope wave in the defocusing
# regime (q₂ > 0), on the oscillatory side (q₁ μ < 0), or at real collision P = -2 fails explicitly.
ts_defoc = hamiltonian_hopf_normal_form(ts_kaw, zeros(4), [2.0, 0.0, 0.5, 1.0];
                                        param_index = 2, k0 = 1.0)
ts_bad_defoc = try; hamiltonian_hopf_envelope_predictor(ts_defoc, 0.2); false; catch e; e isa ArgumentError; end
ts_bad_belyakov = try; hamiltonian_hopf_normal_form(ts_kaw, zeros(4), [-2.0]); false; catch e; e isa ArgumentError; end
@assert !ts_defoc.focusing && ts_bad_defoc && ts_bad_belyakov
println("Defocusing q₂(0.5) = ", round(ts_defoc.q2; digits = 6),
        ", rejected defocusing = ", ts_bad_defoc, ", rejected Belyakov P=-2 = ", ts_bad_belyakov)
##
# Act 4: Seed a focusing bright envelope pulse (ν = 1, γ = 0, q₂ = -19/18) and
# converge it directly inside WaveOrbits.HomoclinicProblem with ReversibleSymmetry.
ts_nf_hh = hamiltonian_hopf_normal_form(ts_kaw, zeros(4), [2.0])
ts_env_guess = hamiltonian_hopf_envelope_predictor(ts_nf_hh, -0.2)
ts_env_pi = hamiltonian_hopf_envelope_predictor(ts_nf_hh, -0.2; phase = π)
ts_hom_prob = HomoclinicProblem((u, p) -> ts_kaw.rhs(u, [p]); state_dim = 4,
    equilibrium = zeros(4), half_length = ts_env_guess.period,
    reversibility = ReversibleSymmetry(ts_kaw.involution))
ts_env_sol = solve_connecting_orbit(ts_hom_prob, ts_env_guess, 1.8; tol = 1e-13).segment
@assert ts_env_sol.converged && ts_env_sol.residual_norm < 1e-12
@assert ts_env_pi.values ≈ -ts_env_guess.values
println("Converged focusing envelope crest u(0) = ", round(ts_env_sol.values[1, 1]; digits = 6),
        ", residual = ", round(ts_env_sol.residual_norm; sigdigits = 3))
##
# Act 5: Capillary–gravity Wilton critical Bond numbers across depth and 1:2 deep-water ripples.
ts_tau_deep2 = wilton_critical_bond(2; kd = Inf)
ts_tau_deep3 = wilton_critical_bond(3; kd = Inf)
ts_kd_shallow = 1e-4
ts_depth_bond2 = wilton_critical_bond(2; kd = ts_kd_shallow) / ts_kd_shallow^2
ts_wilton = wilton_ripple_normal_form(; m = 2, kd = Inf, eps_amp = 0.05)
@assert ts_tau_deep2 == 0.5 && abs(ts_tau_deep3 - 1 / 3) < 1e-15 && abs(ts_depth_bond2 - 1 / 3) < 1e-7
@assert Set(b.kind for b in ts_wilton.branches) == Set((:elevation, :dimpled))
println("Wilton τ_c(2, ∞) = ", ts_tau_deep2, ", B_c(2, 1e-4) = ", round(ts_depth_bond2; digits = 6),
        ", deep-water c₀ = ", round(ts_wilton.phase_speed; digits = 6))
