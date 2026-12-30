<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# WaveBifurcations.jl

Codimension-one and codimension-two equilibrium, limit-cycle, discrete-map, reversible spatial-dynamics, capillary–gravity Wilton-ripple, and equivariant PDE bifurcation analysis with exact Taylor-jet multilinear normal forms in pure Julia.

## Purpose and scope

Nonlinear water-wave equations and dynamical systems exhibit rich qualitative transitions across parameter space: equilibrium folds and Andronov–Hopf bifurcations colliding at cusp, Bogdanov–Takens, Bautin, Zero–Hopf, and Double–Hopf organizing centers; limit cycles undergoing folds, period doubling, and Neimark–Sacker torus instabilities; reversible solitary waves and envelope wave packets switching between focusing and defocusing regimes; capillary–gravity Wilton ripple resonances; and symmetry-breaking patterns and homoclinic snaking ladders in partial differential equations. The library `WaveBifurcations.jl` provides the Layer 3 bifurcation-theory and normal-form engine of the WaterWaveLab Julia ecosystem, built directly on `WaterWaveBase.jl`, `WaveContinuation.jl`, and `WaveOrbits.jl`.

Every routine operates generically across `Float32`, `Float64`, `Double64`, and arbitrary-precision `BigFloat`, evaluating second- through fifth-order directional derivatives (`B`, `C`, `D`, `E`) and mixed parameter derivatives via exact dyadic signed polarization over univariate truncated Taylor series (`WaveContinuation.ContinuationJet`) rather than step-size-limited finite differences:

- **Minimally augmented bordered equilibria and Lyapunov–Schmidt classification** (`BifurcationSystem`, `equilibrium_zero_problem`, `hopf_test_function`, `detect_equilibrium_bifurcations`, `locate_equilibrium_fold`, `locate_hopf`, `locate_equilibrium_branch_point`, `locate_codim2`, `continue_fold`, `continue_hopf`, `continue_branch_point`, `lyapunov_schmidt`, `classify_singularity`): minimally augmented fold, squared-operator Hopf, and branch-point defining systems with exact adjoint derivatives (Govaerts 2000; Griewank and Reddien 1983), bialternate and Krylov–Schur Hopf monitors separating imaginary pairs from neutral saddles (Stewart 2002), and fourth-order contact-equivalence recognition covering fold, transcritical, isola, pitchfork, hysteresis, asymmetric cusp, winged cusp, and quartic fold germs (Golubitsky and Schaeffer 1985, Table 2.3).
- **Exact Taylor-jet multilinear automatic differentiation and Kuznetsov normal forms** (`multilinear_B`, `multilinear_C`, `multilinear_D`, `multilinear_E`, `mixed_df_du_dalpha`, `mixed_d2f_du2_dalpha`, `fold_normal_form`, `hopf_normal_form`, `switch_hopf_to_cycle`, `cusp_normal_form`, `bogdanov_takens_normal_form`, `bautin_normal_form`, `zero_hopf_normal_form`, `double_hopf_normal_form`): dimension-independent projection formulas for every codimension-one and codimension-two equilibrium normal form through fifth-order Bautin `ℓ₂` and second-order Bogdanov–Takens parameter unfoldings `K₁₀, K₀₁, K₀₂, K₁₁` (Kuznetsov 1999, 2023; Bosschaert and Kuznetsov 2024).
- **Reversible spatial dynamics and capillary–gravity Wilton ripples** (`SpatialDynamicsSystem`, `kdv_spatial_system`, `kawahara_spatial_system`, `water_wave_reversible_system`, `check_reversibility`, `reversible_02_normal_form`, `reversible_02_solitary_predictor`, `hamiltonian_hopf_normal_form`, `hamiltonian_hopf_envelope_predictor`, `reversible_02_hopf_normal_form`, `wilton_critical_bond`, `wilton_ripple_normal_form`): Haragus–Iooss center-manifold reductions for `0²⁺`, `0²⁻`, `(i k₀)²` Hamiltonian–Hopf, and `0²(i k₀)` spatial resonances with direct `WaveOrbits` solitary and envelope predictors (Kirchgässner 1982; Iooss and Pérouème 1993; Dias and Iooss 2003; Haragus and Iooss 2011), plus finite-depth and deep-water `1:m` Wilton ripple Bond numbers and `O(2)`-equivariant two-mode normal forms (Wilton 1915; McGoldrick 1970; Langer et al. 2024).
- **Limit-cycle bifurcations, continuous PRCs, and Bogdanov–Takens homoclinic startup** (`detect_cycle_bifurcations`, `locate_cycle_bifurcation`, `lpc_normal_form`, `pd_normal_form`, `ns_normal_form`, `switch_period_doubling`, `continue_lpc`, `continue_pd`, `continue_ns`, `cycle_codim2_monitors`, `compute_prc`, `bt_homoclinic_predictor`, `bt_to_homoclinic_problem`): Gauss–Legendre periodic normalization for `LPC`, `PD`, and `NS` with all eleven codimension-two cycle monitors (De Witte et al. 2013; Kuznetsov 2023, incorporating two verified factor corrections to Appendix A Eqs. A.29 and A.40), Malkin adjoint Phase Response Curves `PRC` and `dPRC` (Ermentrout 1996; Govaerts and Sautois 2006), and third-order Bogdanov–Takens homoclinic initialization feeding `WaveOrbits.solve_connecting_orbit` (Beyn 1994; Al-Hdaibat et al. 2016; Bosschaert and Kuznetsov 2024).
- **Discrete and Poincaré return-map bifurcations** (`DiscreteMapSystem`, `iterate_map`, `iterated_map_system`, `map_fixed_point_problem`, `poincare_map_system`, `detect_map_bifurcations`, `locate_map_bifurcation`, `map_fold_normal_form`, `map_flip_normal_form`, `map_neimark_sacker_normal_form`, `map_resonance_normal_form`, `switch_map_period_doubling`, `continue_map_fold`, `continue_map_flip`, `continue_map_neimark_sacker`): fold, flip, Neimark–Sacker, Chenciner `ℓ₂`, and strong resonances `R1`, `R2`, `R3`, and `R4` via exact chain-rule Taylor jets on arbitrary iterates `G⁽ᵏ⁾` (Kuznetsov and Meijer 2005; Kuznetsov 2023).
- **Equivariant PDEs, Algebraic Bifurcation Equations, and homoclinic snaking** (`SymmetryGroupSpec`, `EquivariantPDESystem`, `z2_group`, `o2_group`, `dn_group`, `d4_square_group`, `d6_hex_group`, `check_equivariance`, `kernel_isotropy_subgroups`, `algebraic_bifurcation_equations`, `switch_equivariant_branch`, `swift_hohenberg_1d_system`, `swift_hohenberg_2d_system`, `continue_snaking_1d`): discrete symmetry verification, axial isotropy subgroup decomposition, exact Taylor-jet Algebraic Bifurcation Equations separating rolls, squares, and hexagons (Golubitsky, Stewart, and Schaeffer 1988; Uecker et al. 2014), and 1D Swift–Hohenberg `L₀`/`L_π` homoclinic snaking with asymmetric rung switching (Swift and Hohenberg 1977; Burke and Knobloch 2006, 2007; Lloyd et al. 2008).

## Installation

Use Julia 1.10 or later. Run this command once from any folder to add the WaterWaveLab Julia registry and install `WaveBifurcations`.

```sh
julia --project=@bifurcations -e '
  using Pkg
  Pkg.Registry.add("General")
  Pkg.Registry.add(Pkg.RegistrySpec(
      url="https://github.com/WaterWaveLab/WaterWaveRegistry.git"))
  Pkg.add("WaveBifurcations")'
```

Start Julia with `julia --project=@bifurcations`. The [manual](https://waterwavelab.org/docs/WaveBifurcations/manual.pdf) proves every normal-form projection, bordered system, and benchmark, and the [online pages](https://waterwavelab.org/docs/WaveBifurcations/) provide searchable documentation, plain-text copies for AI agents, a nine-formulation model catalogue, and five progressive five-act illustrated and animated tutorials.

## Quick start

Evaluate the reversible `(i k₀)²` Hamiltonian–Hopf normal form of the fourth-order Kawahara spatial equation `u'''' + P u'' + u − u² = 0` at `P = 2` and verify the exact focusing coefficient `q₂ = −19/18`.

```julia
using WaveBifurcations

sys = kawahara_spatial_system(; nu = 1.0, gamma = 0.0)
nf = hamiltonian_hopf_normal_form(sys, zeros(4), [2.0])
(k0 = nf.k0, q1 = nf.q1, q2 = nf.q2, focusing = nf.focusing, err_q2 = abs(nf.q2 - (-19 / 18)))
```

## Documentation, tutorials, and testing

The library ships synchronized human and agent documentation: a downloadable Typst mathematical manual (`docs/build/manual.pdf`, with complete step-by-step proofs, literature corrections, and verified multi-precision benchmarks), searchable online web pages with plain-text copies (`docs/build/*.md`), a nine-formulation model catalogue (`docs/models.json`), an agent guide ([AGENTS.md](AGENTS.md)), a machine-readable overview ([llms.txt](llms.txt)), and five progressive five-act assertion-checked tutorials (`docs/examples/tut_equilibria.jl`, `tut_normal_forms.jl`, `tut_spatial_wilton.jl`, `tut_cycles_bt.jl`, and `tut_maps_snaking.jl`). Run `make test` for the full verification suite, `make tutorials` to execute all five tutorials standalone, and `make measure docs check` to regenerate numerical tables, vector figures, synchronized animations, web pages, and the PDF manual.

## Licensing and support

The package is released under the GNU Affero General Public License v3.0 only ([LICENSE](LICENSE)), with an optional commercial licence available for closed-source distribution ([COMMERCIAL.md](COMMERCIAL.md)). Voluntary support options are described in [SUPPORT.md](SUPPORT.md), citation metadata live in [CITATION.cff](CITATION.cff), and validation evidence is summarised in [VALIDATION.md](VALIDATION.md).
