<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Validation and verification record

Check `WaveBifurcations` against exact analytical normal forms, closed-form dispersion relations, independent arbitrary-precision symbolic algebra, and dual-version Julia execution across `Float32`, `Float64`, `Double64`, and `BigFloat`.

A small nonlinear residual shows only that a solver satisfied its discrete equations. The verification suite therefore also confronts exact algebraic normal forms across four floating-point types, tests independent 100-digit symbolic derivations of every projection identity, checks collocation and spatial-dynamics predictors handed directly into `WaveOrbits`, and runs every documented tutorial and docstring example. The [worked examples](docs/examples/) reproduce the measurements below, and the [shared bibliography](docs/refs.bib) identifies every cited primary source.

## Reproduce the checks

Start in the `WaveBifurcations` package directory with the dependencies declared in [the test project](test/Project.toml). Instantiate both environments and run the full test driver.

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=test -e 'using Pkg; Pkg.instantiate()'
make test
```

The following measurements come from the full integrated test suite (`1,913` checks across Julia `1.10.14` and Julia `1.13.6`, covering core types and polarized Taylor-jet automatic differentiation, equilibria and Kuznetsov normal forms, reversible spatial dynamics and equivariant PDE snaking, limit-cycle bifurcations and discrete maps, `Aqua` and `ExplicitImports` hygiene, zero method ambiguities, complete `WaterWaveTestSuite.check_help` coverage, and all `131` exported docstring `jldoctest` blocks), together with the quickstart script and all five worked tutorials run sequentially in one session with a single BLAS thread. Every analytical formula in the library and manual was additionally cross-checked independently in 100-digit Python arithmetic (`71` high-precision numerical checks passing with maximum residual `1.50 × 10⁻⁸¹`).

## Check a known wave packet first

The [first example](docs/examples/first.jl) evaluates the reversible `(i k₀)²` Hamiltonian–Hopf normal form of the fourth-order Kawahara equation `u'''' + P u'' + u - u² = 0` at its double imaginary collision `P = 2` (Dias and Iooss 2003, p. 33, equation (32)). Exact polarized Taylor jets recover the critical wavenumber `k₀ = 1`, linear unfolding slope `q₁ = −1/4`, and focusing cubic coefficient `q₂ = −19/18` to full `Float64` precision (`|q₂ + 19/18| < 10⁻¹³`, measured `0.000 × 10⁰`), confirming bright envelope solitary waves for `P < 2`.

## Equilibria, bordered systems, and Lyapunov–Schmidt reduction

The [equilibrium tests](test/test_equilibria_normal_forms.jl) (`502` assertions) verify minimally augmented fold, squared-operator Hopf, and branch-point locators and two-parameter continuation curves following Govaerts (2000), Chapters 3–6, and Griewank and Reddien (1983). On the cubic cusp normal form `α₁ + α₂ u − u³ = 0`, two-parameter fold continuation hits the cusp origin with residual `5.4 × 10⁻²¹`, while squared-operator Hopf continuation tracks `κ = ω²` smoothly across zero from genuine Hopf crossings (`κ > 0`) into real neutral saddles (`κ < 0`) at a Bogdanov–Takens point. Direct `locate_hopf` rejects neutral saddles where the raw bialternate determinant `det(2 A ⊙ I)` vanishes falsely, and `hopf_test_function(...; method = :krylov)` reproduces the leading pair-sum monitor on a 45-dimensional system (`0.02`) via shift-invert Krylov–Schur iteration (Stewart 2002).

Recursive bordered Lyapunov–Schmidt reduction verifies every elementary contact-equivalence germ in Tables 2.1 and 2.3 of Golubitsky and Schaeffer (1985), pp. 196–198, including the Hessian-kernel directional third derivative `g_vvv` distinguishing the asymmetric cusp `x² + λ³` (`g_vvv = 6.0` on the tutorial benchmark) from higher quartic degeneracies. Two-parameter codimension-two refinement (`CP`, `BT`, `GH`, `ZH`, `HH`, and defective `1:1` `DH`) passes in `Float64` and `Double64`.

## Exact Taylor-jet differentiation and Kuznetsov normal forms

The [core AD tests](test/test_types_ad.jl) (`182` assertions) verify exact dyadic signed polarization through fifth order (`B`, `C`, `D`, `E`) and exact mixed parameter jets across `Float32`, `Float64`, `Double64`, and `BigFloat`, including componentwise complex-conjugate splitting without spurious tiny-vector roundoff floors. On the coupled three-dimensional invariant-graph Bautin system with irrational frequency `ω = √2` (exciting all five multilinear forms simultaneously with exact `l₁ = 0` and `l₂ = −1/√2`), an `O(h²)` seven-point central fifth-order finite difference on `E(e₁, e₁, e₁, e₁, e₁)` stalls at a minimum `Float64` relative error of `1.844 × 10⁻⁶`, whereas exact polarized Taylor jets drop monotonically across `Float64` (`2.220 × 10⁻¹⁶`), `Double64` (`6.163 × 10⁻³³`), and `BigFloat` (`⩽ 1.000 × 10⁻⁷⁷`).

On Bazykin's predator–prey Bogdanov–Takens benchmark (Kuznetsov 2023, pp. 630–631; Bosschaert and Kuznetsov 2024, pp. 421–427), exact unfolding errors on `K₀₂ = (64/343, 60/343)` fall monotonically from `2.87 × 10⁻⁷` (`Float32`) to `1.07 × 10⁻¹⁵` (`Float64`), `9.68 × 10⁻³²` (`Double64`), and `2.10 × 10⁻⁷⁶` (`BigFloat`). On the Lorenz-84 Zero–Hopf benchmark, `BigFloat` evaluation confirms the exact ratio `θ = Re(H₁₁₀) / G₂₀₀ = −252130 / 62051` to `7 × 10⁻⁷⁷`, documenting a verified factor-of-two misprint in Theorem 8.6 (p. 372) and Example 8.4 (p. 417) of Kuznetsov (2023). Supercritical Hopf-to-cycle switching hands directly into `WaveOrbits.solve_orbit`, converging to the Stuart–Landau circle of period `2π` with maximum radius error `2.97 × 10⁻¹⁰`.

## Reversible spatial dynamics, Wilton ripples, and equivariant PDE snaking

The [spatial and equivariant tests](test/test_spatial_equivariant.jl) (`759` assertions) verify Haragus–Iooss reversible `0²⁺`, `0²⁻`, `(i k₀)²`, and `0²(i k₀)` center-manifold reductions (Haragus and Iooss 2011, Chapter 4). On Korteweg–de Vries spatial dynamics, `reversible_02_normal_form` recovers `(c₁, c₂, c₃) = (1, −3/2, 0)` and reproduces the exact `sech²` solitary profile to `1.11 × 10⁻¹⁶`. Across the fourth-order Kawahara–Swift–Hohenberg family `u'''' + P u'' + u − ν u² + γ u³ = 0` at `P = 2, γ = 1`, `hamiltonian_hopf_normal_form` matches `q₂(ν) = 3/4 − (19/18) ν²` to `1.11 × 10⁻¹⁶` across the focusing transition `ν_c = √(27/38) ≈ 0.842927`, raises structured diagnostics in the defocusing and real Belyakov (`P = −2`) regimes, and seeds `WaveOrbits.solve_connecting_orbit` to converge bright envelope pulses with residual `3.33 × 10⁻¹⁶` in `Float64` and `< 10⁻¹³` through `BigFloat`. For capillary–gravity Wilton ripples (Wilton 1915; McGoldrick 1970; Trichtchenko, Milewski, and Vanden-Broeck 2016), `wilton_critical_bond` matches both the deep-water limit `τ_c(m, ∞) = 1/m` (`0.5` for `1:2`, `1/3` for `1:3`) and the shallow-water Korteweg–de Vries limit `τ_c(m, k d) / (k d)² → 1/3`, while `wilton_ripple_normal_form` separates elevation and dimpled branches (`a₂ = ±a₁/2` in deep water).

Equivariant PDE checks verify discrete `Z₂`, `O(2)`, `D_n`, `D₄`, and `D₆` group actions, axial isotropy decomposition (Golubitsky, Stewart, and Schaeffer 1988, Chapter XIII), and truncated Algebraic Bifurcation Equations (Uecker, Wetzel, and Rademacher 2014). On the two-dimensional `D₆` hexagonal Swift–Hohenberg lattice, `algebraic_bifurcation_equations` and `switch_equivariant_branch` decompose the six-dimensional critical kernel into `13` isotropy subgroups and launch two transcritical hexagonal branches (`H⁺`, `H⁻`) alongside six pitchfork roll seeds (`residual < 2 × 10⁻⁵`). On the one-dimensional cubic–quintic Swift–Hohenberg equation (`b₃ = 2.0`), `continue_snaking_1d` traces `6` folds on `L₀`, `8` folds on `L_π`, and `14` connected asymmetric rungs in the tutorial run (and `10` folds on `L₀`, `12` folds on `L_π`, and `20` rung matches at `80` steps in the full test suite) across the pinning window `(−0.7126, −0.6186)`.

## Limit cycles, Phase Response Curves, homoclinics, and discrete maps

The [cycle and discrete-map tests](test/test_cycles_maps.jl) (`453` assertions) verify `LPC`, `PD`, and `NS` normal forms on `WaveOrbits` Gauss–Legendre collocation meshes (De Witte et al. 2013; Kuznetsov 2023, Section 10.3), documenting two verified missing numerical factors in Appendix A of Kuznetsov (2023), pp. 219 and 221 (`1/6` vs `1/3` in Eq. A.29 and factor `2` on `B(τ; h₁₁, v)` in Eq. A.40). On analytical cycle benchmarks, `lpc_normal_form` recovers `b = −4`, `pd_normal_form` recovers `c = −1/(2π)` and switches onto a converged period-`4π` orbit, and `ns_normal_form` recovers `d = −1/π`. Continuous adjoint Phase Response Curves (`compute_prc`) on the Stuart–Landau cycle match the analytical curve to `1.55 × 10⁻¹⁵` in `Float64` and `3.33 × 10⁻³¹` in `Double64`, with pointwise invariance residual `max |⟨Z(τ), f(u(τ))⟩ − 1| = 1.660 × 10⁻¹²` in the tutorial mesh.

Bogdanov–Takens homoclinic startup (`bt_homoclinic_predictor` and `bt_to_homoclinic_problem`, following Beyn 1994, Al-Hdaibat et al. 2016, and Bosschaert and Kuznetsov 2024) converges directly in `WaveOrbits.solve_connecting_orbit` to residual `5.813 × 10⁻¹⁶` (`1.42 × 10⁻¹⁶` in `Float64`, `8.48 × 10⁻³⁴` in `Double64`, and `5.99 × 10⁻⁷⁹` in `BigFloat`), approaching the exact Melnikov parabola `α₁ / α₂² = −6/25 = −0.24` (`−0.239795` at small unfolding scale). Discrete-map and Poincaré return-map tests verify exact logistic flip (`α = 3, b = 9`), Hénon flip (`a = 3(1 − b)² / 4`), sheared rotational Neimark–Sacker and Chenciner coefficients, all eleven two-parameter map singularity crossings, and strong resonances `R1`–`R4` (`|A| ∈ {1/2, 1, 2}`).

## Regenerate figures, manuals, and reader checks

To regenerate all CSV datasets, house-style SVG figures, animations, both editions of the documentation (online HTML, plain-text Markdown twins, `llms.txt`, and the 81-page Typst PDF manual), and all five standalone tutorials, run

```sh
make tutorials
make measure
make docs
make check
```

Every figure, number, example, notation table, and model formulation is generated from a single source shared between the [online reference](docs/src/index.md) and the [mathematical manual](docs/manual/manual.typ).
