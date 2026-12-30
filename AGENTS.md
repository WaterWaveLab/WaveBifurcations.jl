<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Guide for software agents using WaveBifurcations.jl

This guide explains how an autonomous software agent formulates, detects, locates, classifies, continues, and verifies bifurcations and normal forms using `WaveBifurcations.jl` without relying on visual plots. Every exported routine returns a structured named result, validates algebraic and symmetry prerequisites explicitly, and preserves the caller's floating-point type (`Float32`, `Float64`, `Double64`, and `BigFloat`).

## Scope boundary and dependencies

Use `WaveBifurcations.jl` for local codimension-one and codimension-two equilibrium bifurcations (`LP`, `H`, `BP`, `CP`, `BT`, `GH`, `ZH`, `HH`), Lyapunov–Schmidt singularity classification, exact Taylor-jet multilinear directional derivatives (`B`, `C`, `D`, `E`), Haragus–Iooss reversible spatial-dynamics reductions (`0²⁺`, `0²⁻`, `(i k₀)²`, `0²(i k₀)`), capillary–gravity `1:m` Wilton ripple resonances, periodic-orbit bifurcations (`LPC`, `PD`, `NS` and eleven codimension-two monitors), continuous adjoint Phase Response Curves (`PRC`/`dPRC`), Bogdanov–Takens homoclinic initialization, discrete and Poincaré return-map bifurcations through strong resonances `R1`–`R4`, and equivariant PDE kernel branching (`Z₂`, `O(2)`, `D_n`, `D₄`, `D₆`) with Swift–Hohenberg homoclinic snaking. Core runtime dependencies are `WaterWaveBase`, `WaveContinuation`, `WaveOrbits`, and `LinearAlgebra`.

## Choosing the right engine

Select the system container matching the mathematical structure before writing code:

1. **Equilibrium curves, Hopf detection, two-parameter loci, and Kuznetsov normal forms**: wrap `f(u, α)` in `BifurcationSystem(f; state_dim, param_dim, param_names)`. Trace 1D branches via `equilibrium_zero_problem` with `WaveContinuation.continue_branch`, scan via `detect_equilibrium_bifurcations`, refine with `locate_equilibrium_fold`, `locate_hopf`, `locate_equilibrium_branch_point`, or `locate_codim2`, trace 2D curves via `continue_fold`, `continue_hopf`, or `continue_branch_point`, and compute exact normal forms (`fold_normal_form`, `hopf_normal_form`, `cusp_normal_form`, `bogdanov_takens_normal_form`, `bautin_normal_form`, `zero_hopf_normal_form`, `double_hopf_normal_form`) or `lyapunov_schmidt` + `classify_singularity`. Always check `pt.kind === :neutral_saddle` on Hopf detections because `det(2 A ⊙ I)` also vanishes at real opposite-sign eigenvalue pairs `±σ`.
2. **Reversible travelling-wave spatial ODEs and Wilton ripples**: wrap `F(u, μ)` and its involution `R` (`R² = I`) in `SpatialDynamicsSystem(F, R; ...)` or start from `kdv_spatial_system()`, `kawahara_spatial_system()`, or `water_wave_reversible_system()`. Verify `check_reversibility(sys, u, μ).is_reversible`, compute `reversible_02_normal_form`, `hamiltonian_hopf_normal_form`, or `reversible_02_hopf_normal_form`, and convert directly into `WaveOrbits` guesses using `reversible_02_solitary_predictor` or `hamiltonian_hopf_envelope_predictor`. For capillary–gravity harmonic resonances call `wilton_critical_bond(m; kd)` and `wilton_ripple_normal_form`.
3. **Limit-cycle bifurcations, PRCs, and BT-to-homoclinic startup**: supply any `WaveOrbits.PeriodicOrbit` or `OrbitBranch` to `detect_cycle_bifurcations`, `locate_cycle_bifurcation`, `lpc_normal_form`, `pd_normal_form`, `ns_normal_form`, `switch_period_doubling`, `continue_lpc`, `continue_pd`, `continue_ns`, `cycle_codim2_monitors`, and `compute_prc`. Confirm pointwise `PRC` normalization `prc.normalization_error < 1e-8` before interpreting phase sensitivity. From any `BogdanovTakensNormalForm`, call `bt_homoclinic_predictor` and `bt_to_homoclinic_problem` to launch `WaveOrbits.solve_connecting_orbit`.
4. **Discrete maps and Poincaré sections**: wrap `G(x, α)` in `DiscreteMapSystem(G; state_dim, param_dim)` or construct a return map with `poincare_map_system`. Use `map_fixed_point_problem`, `detect_map_bifurcations`, `locate_map_bifurcation`, `map_fold_normal_form`, `map_flip_normal_form`, `map_neimark_sacker_normal_form`, `map_resonance_normal_form`, `switch_map_period_doubling`, and `continue_map_fold`/`flip`/`neimark_sacker`.
5. **Equivariant PDEs and homoclinic snaking**: build `EquivariantPDESystem(F, G; ...)` using `z2_group`, `o2_group`, `dn_group`, `d4_square_group`, or `d6_hex_group`, or start from `swift_hohenberg_1d_system` / `swift_hohenberg_2d_system`. Verify `check_equivariance(sys, u, α).is_equivariant`, inspect `kernel_isotropy_subgroups`, compute `algebraic_bifurcation_equations`, launch axial branches with `switch_equivariant_branch`, or trace 1D localized ladders via `continue_snaking_1d`.

```julia
using WaveBifurcations

sys = kawahara_spatial_system(; nu = 1.0, gamma = 0.0)
nf = hamiltonian_hopf_normal_form(sys, zeros(4), [2.0])
@assert nf.focusing && abs(nf.q2 - (-19 / 18)) < 1e-13
```

## Exact field contracts and verification checks

Inspect structured result fields directly rather than guessing names:

- `Codim1Point{T}` exposes `kind` (`:LP`, `:H`, `:BP`, `:neutral_saddle`), `u`, `params`, `param_index`, `omega`, `eigenvalues`, `right_vec`, `left_vec`, `residual_norm`, `converged`, `normal_form`, and `metadata`.
- `Codim2Point{T}` exposes `kind` (`:CP`, `:BT`, `:GH`, `:ZH`, `:HH`, `:DH`), `u`, `params`, `param_indices`, `omega`, `eigenvalues`, `residual_norm`, `converged`, `normal_form`, and `metadata`.
- `LyapunovSchmidtResult{T}` exposes `u`, `params`, `param_index`, `q`, `p`, `g_x`, `g_lambda`, `g_xx`, `g_xlambda`, `g_lambdalambda`, `g_xxx`, `g_xxlambda`, `g_xxxx`, `hessian_det`, `residual_norm`, and `g_vvv` (needed to distinguish asymmetric cusps `x² + λ³` from `x² + λ⁴`).
- `BautinNormalForm{T}` exposes `u`, `params`, `omega`, `l1`, `l2`, `c1`, `c2`, `q`, `p`, and `nondegenerate`; `BogdanovTakensNormalForm{T}` exposes `a`, `b`, `q0`, `q1`, `p0`, `p1`, `h20`, `h11`, `h02`, `K10`, `K01`, `K02`, `K11`, `transversality_det`, and `nondegenerate`.
- `HamiltonianHopfNormalForm{T}` exposes `k0`, `q1`, `q2`, `q3`, `p1`, `p2`, `p3`, `zeta0`, `zeta1`, `eta0`, `eta1`, and `focusing` (`q2 < 0`).
- `PRCResult{T}` exposes `tau`, `prc`, `dprc`, `period`, `normalization_error`, `adjoint_residual`, and `angular`.
- `BTHomoclinicPredictor{T}` exposes `segment`, `u_saddle`, `params`, `param_indices`, `epsilon`, `half_period`, `order`, and `bt`.
- `SnakingBranchResult{T}` exposes `branches`, `folds`, `rung_bifurcations`, `snaking_window`, and `metadata`.

Always verify `converged`, `residual_norm`, `nondegenerate`, `pt.kind !== :neutral_saddle`, and `check_reversibility` or `check_equivariance` before trusting a downstream continuation or branch switch. For complete assertion-checked workflows, read `docs/build/llms.txt`, `docs/build/*.md`, or run the five tutorials under `docs/examples/` (`tut_equilibria.jl`, `tut_normal_forms.jl`, `tut_spatial_wilton.jl`, `tut_cycles_bt.jl`, and `tut_maps_snaking.jl`).
