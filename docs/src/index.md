<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# WaveBifurcations.jl

Locate equilibrium, periodic-orbit, discrete-map, reversible spatial-dynamics, and equivariant partial-differential-equation bifurcations in Julia, compute exact higher-order normal forms through fifth order without finite differences, and launch every emerging branch.

Suppose a nonlinear wave equation undergoes an instability where eigenvalues collide on the imaginary axis. Knowing whether bright envelope solitary waves bifurcate requires the exact cubic normal-form coefficient, not merely linear dispersion. The first example computes that coefficient directly from the spatial differential equation in seven lines. The five tutorials then walk through equilibrium organizing centers, fifth-order Taylor-jet precision, capillary–gravity Wilton ripples, periodic-orbit Phase Response Curves and Bogdanov–Takens homoclinics, and equivariant Swift–Hohenberg homoclinic snaking.

## Install

Use Julia 1.10 or later. Run these lines once in Julia to create a shared environment for the examples. Skip any registry you have already added.

```text
using Pkg
Pkg.Registry.add("General")
Pkg.Registry.add(Pkg.RegistrySpec(
    url="https://github.com/WaterWaveLab/WaterWaveRegistry.git"))
Pkg.activate("bifurcations"; shared = true)
Pkg.add(["WaveBifurcations", "WaveContinuation", "WaveOrbits", "DoubleFloats"])
```

Start the examples with `julia --project=@bifurcations`. The library builds directly on `WaveContinuation` for continuation arcs and `WaveOrbits` for periodic and homoclinic collocation. The extended-precision checks also use `Double64` from `DoubleFloats`.

## Predict wave-packet focusing before computing a solitary wave

The fourth-order reversible model of [Dias2003a](@cite), p. 33, equation (32), governs steady solitary wave packets near the minimum phase speed of capillary–gravity water waves:

```math
u'''' + P u'' + u - u^2 = 0.
```

At ``P = 2``, the characteristic equation ``(\lambda^2 + 1)^2 = 0`` has a non-semisimple double imaginary pair ``\lambda = \pm i`` (`k_0 = 1`). Under the reversible normal form of [Haragus2011](@cite), Section 4.3.3, bright envelope solitary waves bifurcate into ``P < 2`` whenever the cubic focusing coefficient ``q_2`` is negative. Hand calculation for ``\nu = 1, \gamma = 0`` predicts ``q_1 = -1/4`` and ``q_2 = -19/18 \approx -1.0555555555555556``.

[first](@example)

The returned `HamiltonianHopfNormalForm` confirms `k0 = 1.0`, `q1 = -0.25`, `q2 = -19/18` (absolute error [kawaharaQ2Err](@number)), and `focusing = true` without writing a single finite difference or symbolic derivative. Passing `nf` directly to `hamiltonian_hopf_envelope_predictor` produces an initial segment ready for `WaveOrbits.solve_connecting_orbit`. See [quickstart](@manual) for the derivation and [overview](@manual) for the full architecture.

## Choose a tutorial

Two-parameter bifurcation curves organize where oscillations start, reverse criticality, or turn into folds of cycles, while spatial symmetries organize localized snaking ladders and patterned states.

[Two-parameter Bautin diagram separating supercritical Hopf, subcritical Hopf, and fold-of-cycles regimes beside the intertwined even and odd homoclinic snaking branches of the one-dimensional cubic–quintic Swift–Hohenberg equation.](@drawing:hero_bifurcations)

Inspect the [Bautin curve data](@data:hero_bautin_curves) or the [Swift–Hohenberg snaking branches](@data:hero_snaking_1d). The equilibrium bordering methods follow [Govaerts2000](@cite) and [Kuznetsov2023a](@cite); the homoclinic snaking formulation follows [Burke2006](@cite) and [Burke2007](@cite).

Start by [locating folds, Hopf curves, and Lyapunov–Schmidt singularities](tutorial-equilibria.md). Next [verify fifth-order Taylor-jet Bautin normal forms across four precisions](tutorial-normal-forms.md). For steady water waves, [analyze reversible spatial dynamics and Wilton ripples](tutorial-spatial-wilton.md). To follow oscillations and connecting orbits, [compute Phase Response Curves, period doubling, and Bogdanov–Takens homoclinics](tutorial-cycles-bt.md). Finally, [explore discrete-map strong resonances, hexagonal patterns, and homoclinic snaking](tutorial-maps-snaking.md). Each tutorial runs in five assertion-checked parts. See [tutorials](@manual) for the complete sequence.

## Find a solver

Use [equilibria and singularities](equilibria.md) for minimally augmented `LP`, `H`, and `BP` continuation, neutral-saddle rejection, and Lyapunov–Schmidt classification. Use [normal forms and multilinear AD](normal-forms.md) for exact polarized Taylor-jet derivatives `B`, `C`, `D`, `E` and all codimension-one and codimension-two equilibrium normal forms.

Use [reversible spatial dynamics and Wilton ripples](spatial-dynamics.md) for `0²⁺`, `0²⁻`, `(i k₀)²`, and `0²(i k₀)` center-manifold reductions and capillary–gravity `1:m` harmonic resonances. Use [limit cycles, PRCs, and homoclinic startup](cycles.md) for `LPC`, `PD`, and `NS` cycle bifurcations, continuous adjoint `PRC`/`dPRC`, and Bogdanov–Takens homoclinic initialization.

Use [discrete and Poincaré maps](maps.md) for fixed-point and period-`k` map bifurcations through strong resonances `R1`–`R4`. Use [equivariant PDEs and snaking](equivariant-pde.md) for `Z₂`, `O(2)`, `D_n`, `D₄`, and `D₆` kernel branching, Algebraic Bifurcation Equations, and Swift–Hohenberg homoclinic snaking.

## Equations and checks

The [model catalogue](models.md) states assumptions, units, conservation identities, and exact analytical benchmarks across all nine formulations. See [models](@manual) for the accompanying proofs.

[models](@models)

## Notation

The examples use dimensionless variables unless physical parameters are passed explicitly. All routines preserve the caller's units and floating-point type.

[bifurcations](@notation)

## Julia help

```@docs
WaveBifurcations.WaveBifurcations
```
