---
name: wave-bifurcations
description: Detect, locate, classify, switch branches at, and continue in two parameters codimension-one and codimension-two bifurcations of equilibria, limit cycles, reversible spatial-dynamics wave systems, discrete maps, and equivariant PDEs in Julia with WaveBifurcations.
---
<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Analyze local bifurcations and exact normal forms

Use Julia 1.10 or later with `WaveBifurcations` installed (see [README.md](../../README.md)). Consult the [built plain-text reading list](../build/llms.txt), the [built Markdown tutorials](../build/tutorial-equilibria.md), the [worked programs](../examples), the [numerical checks](../../VALIDATION.md), and the [mathematical manual](../manual/manual.typ) (or the online pages at `https://waterwavelab.org/docs/WaveBifurcations/`).

## Equilibria, bordered continuation and exact normal forms

Wrap `u' = f(u, α)` in `BifurcationSystem(rhs; state_dim, param_dim)` with generic Julia callbacks accepting `WaveContinuation.ContinuationJet`. Trace one-parameter branches via `equilibrium_zero_problem` and `WaveContinuation.continue_branch`, then detect genuine `:LP`, `:H`, and `:BP` points (rejecting neutral saddles) with `detect_equilibrium_bifurcations`. Refine points directly with `locate_equilibrium_fold`, `locate_hopf`, `locate_equilibrium_branch_point`, or `locate_codim2`, and trace two-parameter curves with `continue_fold`, `continue_hopf`, and `continue_branch_point` to locate `CP`, `BT`, `GH`, `ZH`, `HH`, and `DH`. Classify scalar singularities with `lyapunov_schmidt` and `classify_singularity`, and compute exact Taylor-jet AD normal forms (`Float32`, `Float64`, `Double64`, `BigFloat`) with `fold_normal_form`, `hopf_normal_form`, `cusp_normal_form`, `bogdanov_takens_normal_form`, `bautin_normal_form`, `zero_hopf_normal_form`, `double_hopf_normal_form`, and `switch_hopf_to_cycle`.

## Reversible spatial dynamics and Wilton ripples

Define a reversible spatial ODE `u_x = F(u, μ)` with involution `R` (`R² = I`) inside `SpatialDynamicsSystem` and verify reversibility with `check_reversibility`. Compute exact center-manifold reductions with `reversible_02_normal_form`, `hamiltonian_hopf_normal_form`, and `reversible_02_hopf_normal_form`, seed solitary or bright envelope waves directly into `WaveOrbits` via `reversible_02_solitary_predictor` and `hamiltonian_hopf_envelope_predictor`, and compute capillary–gravity harmonic resonances with `wilton_critical_bond` and `wilton_ripple_normal_form`.

## Limit-cycle bifurcations, PRC/dPRC, BT-homoclinic startup and discrete maps

Analyze `WaveOrbits` periodic orbits with `detect_cycle_bifurcations`, `locate_cycle_bifurcation`, `lpc_normal_form`, `pd_normal_form`, `ns_normal_form`, `switch_period_doubling`, `continue_lpc`, `continue_pd`, `continue_ns`, and `cycle_codim2_monitors`. Compute continuous Malkin adjoint Phase Response Curves with `compute_prc` (checking `normalization_error`), and seed homoclinic connecting orbits from a `BogdanovTakensNormalForm` using `bt_homoclinic_predictor` and `bt_to_homoclinic_problem` before calling `WaveOrbits.solve_connecting_orbit`. For discrete or Poincaré maps, wrap `G(x, α)` in `DiscreteMapSystem` (or `poincare_map_system`) and use `detect_map_bifurcations`, `locate_map_bifurcation`, `continue_map_fold`, `continue_map_flip`, `continue_map_neimark_sacker`, `map_fold_normal_form`, `map_flip_normal_form`, `switch_map_period_doubling`, `map_neimark_sacker_normal_form`, and `map_resonance_normal_form`.

## Equivariant PDE branching and homoclinic snaking

Wrap symmetric PDE equilibrium problems in `EquivariantPDESystem(rhs, group; state_dim, param_dim)` using `z2_group`, `o2_group`, `dn_group`, `d4_square_group`, or `d6_hex_group`, or start from `swift_hohenberg_1d_system` and `swift_hohenberg_2d_system`. Verify equivariance with `check_equivariance`, enumerate axial isotropy subgroups with `kernel_isotropy_subgroups`, solve the reduced algebraic bifurcation equations with `algebraic_bifurcation_equations`, switch onto rolls, squares, or hexagons with `switch_equivariant_branch`, and trace `L_0`, `L_π`, and asymmetric rungs with `continue_snaking_1d`.
