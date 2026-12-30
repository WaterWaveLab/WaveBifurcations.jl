<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Tutorial on equilibrium curves, Hopf detection and singularities

Locate folds, Andronov–Hopf points, and codimension-two organizing centers on equilibrium manifolds, reject neutral saddles cleanly, and classify degenerate steady-state singularities with Lyapunov–Schmidt reduction.

Run the five parts of `docs/examples/tut_equilibria.jl` in order in one Julia session. The [installation instructions](index.md) give the environment. Every state and parameter uses dimensionless units unless physical constants are passed explicitly. See [tutorial-equilibria](@manual) for the accompanying proofs.

## Predict a fold, a cusp and a Hopf point by hand

The normal form ``f(u, \alpha) = \alpha_1 + \alpha_2 u - u^3`` undergoes equilibrium folds whenever ``f = f_u = 0``, giving the exact semicubical parabola ``\alpha_1^2 - (4/27)\alpha_2^3 = 0`` with a cusp (`CP`) at the origin ``(u, \alpha_1, \alpha_2) = (0, 0, 0)``. Independently, the canonical planar Bautin oscillator ``\dot{x} = \alpha_1 x - y + \alpha_2 x r^2 - x r^4``, ``\dot{y} = x + \alpha_1 y + \alpha_2 y r^2 - y r^4`` has eigenvalues ``\alpha_1 \pm i`` at the origin, placing a simple Hopf bifurcation at ``\alpha_1 = 0`` with frequency ``\omega = 1`` and a generalized Hopf (`GH`) point at ``\alpha_2 = 0``.

[tut_equilibria-1](@example)

Both direct locators `locate_equilibrium_fold` and `locate_hopf` converge to machine accuracy without augmenting the state dimension by an explicit eigenvector copy.

## Trace two-parameter fold and Hopf curves to organizing centers

Passing the fold and Hopf locators directly into `continue_fold` and `continue_hopf` traces smooth two-parameter curves using minimally augmented bordered systems from [Govaerts2000](@cite), Chapters 3–5, and [Kuznetsov2023a](@cite), Section 10.2. Along the cusp fold curve, `locate_codim2` refines the exact cusp point `CP`; along a two-parameter Bogdanov–Takens system, `continue_hopf` crosses ``\kappa = \omega^2 = 0`` cleanly into the neutral-saddle branch where ``\kappa < 0``.

[tut_equilibria-2](@example)

[Left: exact semicubical fold curve traced through the cusp at the origin. Right: smooth continuation of the squared Hopf frequency across zero from genuine Hopf points into neutral saddles.](@drawing:tut_equilibria_cusp)

Inspect the [cusp curve data](@data:equilibria_cusp_curve) or the [squared-frequency sweep](@data:equilibria_hopf_kappa). Notice how the real squared operator ``f_u^2 + \kappa I`` stays smooth across ``\kappa = 0`` even though the complex eigenvectors coalesce at the Bogdanov–Takens point.

[As the continuation parameter moves through the Bogdanov–Takens point, a purely imaginary pair collapses to the origin and splits into a real neutral saddle pair while the squared frequency crosses zero linearly.](@animation:tut_equilibria_anim)

## Expose the neutral-saddle trap in bialternate Hopf detection

The classical bialternate test function ``\psi_H(A) = \mathrm{det}(2 A \star I)`` of [Govaerts1997](@cite) vanishes both at a true Hopf pair ``\pm i\omega`` and at a real neutral saddle ``\pm \sigma``. Relying blindly on a sign change of ``\psi_H`` mistakes a saddle crossing for an oscillatory instability.

[tut_equilibria-3](@example)

The raw bialternate scalar vanishes identically at the neutral saddle, confirming why a Hopf detector must check the sign of ``\kappa = \omega^2`` (or inspect the critical eigenvalues) before launching a limit-cycle branch.

## Separate true Hopf points and classify degenerate singularities

Calling `detect_equilibrium_bifurcations` separates genuine Hopf detections (`kind === :H`, with computed `HopfNormalForm`) from neutral saddles (`kind === :neutral_saddle`, with `normal_form === nothing`) automatically. At degenerate steady-state singularities with a one-dimensional kernel, `lyapunov_schmidt` and `classify_singularity` evaluate the exact reduced Taylor derivatives through fourth order (including the Hessian-kernel cubic derivative ``g_{vvv}`` of [Golubitsky1985](@cite), Table 2.3, pp. 196–198) to separate fold, transcritical, isola, pitchfork, hysteresis, asymmetric cusp, and winged cusp germs.

[tut_equilibria-4](@example)

Checking `g_vvv` cleanly distinguishes the codimension-two asymmetric cusp ``x^2 + \lambda^3`` from higher-order quartic degeneracies ``x^2 + \lambda^4`` even when all lower partial derivatives match.

## Scale up with Krylov–Schur monitoring and Double64 precision

For higher-dimensional discretizations where forming the ``n(n-1)/2`` bialternate matrix is prohibitive, `hopf_test_function(J; method = :krylov)` monitors the leading eigenvalues via shift-invert Krylov–Schur iterations following [Stewart2002a](@cite). Running `locate_codim2` in `Double64` verifies thirty-digit accuracy on the cusp and Bogdanov–Takens organizing centers.

[tut_equilibria-5](@example)

Review [equilibria](equilibria.md) for all bordered system options. The next tutorial [computes fifth-order Kuznetsov normal forms without finite differences](tutorial-normal-forms.md).
