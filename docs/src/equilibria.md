<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Equilibria, bordered systems and Lyapunov–Schmidt

Detect, locate, classify and continue equilibrium folds, Andronov–Hopf points and branch points in one and two parameters without doubling the state dimension.

The [equilibrium continuation tutorial](tutorial-equilibria.md) traces a two-parameter fold and Hopf diagram into its organizing centers and checks a Lyapunov–Schmidt recognition table. See [equilibria](@manual) for the derivations and proofs.

## Problem containers and generic-precision linear algebra

Wrap an autonomous vector field ``u' = f(u, \alpha)`` in `BifurcationSystem` with generic Julia arithmetic so every routine preserves `Float32`, `Float64`, `Double64` and `BigFloat`. For extended-precision matrices where hardware LAPACK routines do not apply, `generic_schur`, `generic_eigen`, `generic_nullspace` and `refine_eigenpair` provide pure-Julia complex Hessenberg reduction, implicitly shifted Wilkinson QR iteration and bordered Newton–Rayleigh polishing following [Golub2013](@cite) and [Govaerts2000](@cite), Section 3.2.

```@docs
AbstractBifurcationSystem
AbstractNormalFormResult
BifurcationConvergenceError
BifurcationSystem
state_dimension
param_dimension
Codim1Point
Codim2Point
BifurcationCurve
generic_schur
generic_eigen
generic_nullspace
refine_eigenpair
bordered_complex_solve
```

## Bialternate products and codimension-one detection

Along a one-parameter branch traced by `WaveContinuation.continue_branch`, folds occur where ``\mathrm{det} f_u = 0`` and Andronov–Hopf bifurcations occur where a complex-conjugate eigenvalue pair crosses the imaginary axis. The bialternate test matrix ``2 f_u \star I`` of dimension ``n(n-1)/2`` has all pairwise eigenvalue sums ``\lambda_i + \lambda_j`` (``1 \leqslant j < i \leqslant n``) as its spectrum, as proved in [Govaerts2000](@cite), Proposition 4.4.3, p. 84, and [Kuznetsov2023a](@cite), Section 10.2.2.

```math
\psi_H(u, \alpha) = \mathrm{det}(2 f_u(u, \alpha) \star I).
```

Because real opposite pairs ``\pm \sigma`` also annihilate ``\psi_H``, `detect_equilibrium_bifurcations` inspects the critical spectrum and tags neutral saddles separately as `:neutral_saddle` instead of reporting false Hopf points. For large partial-differential-equation Jacobians, `hopf_test_function` switches automatically to a matrix-free shift-and-invert Krylov–Schur spectral monitor following [Stewart2002a](@cite).

```@docs
bialternate_product
bialternate_identity_product
bialternate_square_product
equilibrium_zero_problem
hopf_test_function
detect_equilibrium_bifurcations
```

## Minimally augmented bordered continuation

Following [Govaerts2000](@cite), Chapters 3–6, and [GRIEWANK1983](@cite), a fold curve in two parameters appends one scalar defining equation ``g(u, \alpha) = 0`` obtained from the bordered system

```math
f_u(u, \alpha) q + g w = 0, \quad v^T q = 1, \quad g(u, \alpha) = 0,
```

whose exact state and parameter derivatives follow from one adjoint solve as ``g_z = -p^T (f_u)_z q``. For two-parameter Hopf continuation, the real squared-operator defining system ``(f_u^2 + \kappa I) Q = 0`` with ``\kappa = \omega^2`` stays smooth across ``\kappa = 0``, locating Bogdanov–Takens (`BT`) and Zero–Hopf (`ZH`) organizing centers cleanly alongside Cusp (`CP`), Generalized Hopf (`GH`) and Double–Hopf (`HH`) points.

```@docs
locate_equilibrium_fold
locate_hopf
locate_equilibrium_branch_point
locate_codim2
continue_fold
continue_hopf
continue_branch_point
```

## Numerical Lyapunov–Schmidt reduction

At any equilibrium with a one-dimensional Jacobian kernel, `lyapunov_schmidt` eliminates the complementary subspace recursively through bordered linear systems without inverting the singular core, evaluating ``g_x, g_{\lambda}, g_{xx}, g_{x\lambda}, g_{\lambda\lambda}, g_{xxx}, g_{xx\lambda}, g_{xxxx}`` and the Hessian-kernel third derivative ``g_{vvv}`` exactly via Taylor jets. Passing the result to `classify_singularity` applies the contact-equivalence recognition table of [Golubitsky1985](@cite), Chapter IV, Table 2.3, pp. 196–198, distinguishing folds, transcritical crossings, isola centers, pitchforks, hysteresis points, asymmetric cusps, winged cusps and quartic folds.

```@docs
LyapunovSchmidtResult
SingularityClassification
lyapunov_schmidt
classify_singularity
```
