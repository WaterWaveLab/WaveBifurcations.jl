<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Tutorial on exact Taylor-jet normal forms

Compute every codimension-one and codimension-two equilibrium normal form through fifth-order Bautin ``l_2`` using exact dyadic polarized Taylor jets, see why fifth-order finite differences fail, and launch limit cycles from supercritical Hopf points.

Run the five parts of `docs/examples/tut_normal_forms.jl` in order in one Julia session. The [installation instructions](index.md) give the environment. Every calculation preserves the caller's units and floating-point type. See [tutorial-normal-forms](@manual) for the exact polarization and projection proofs.

## Verify Stuart–Landau, cusp and Bautin normal forms by hand

On the coupled three-dimensional Bautin benchmark with invariant graph ``z = x^2 + x y + y^3 + x^4``, frequency ``\omega = \sqrt{2}``, and quintic coefficient ``s = -1`` under the default eigenvector normalization ``\max_j |q_j| = 1/2``, exact center-manifold projection gives first Lyapunov coefficient ``l_1 = 0`` and irrational second Lyapunov coefficient ``l_2 = -1/\sqrt{2}`` at the Bautin point ``(\alpha_1, \alpha_2) = (0, 0)``. Exact polarized Taylor jets via `hopf_normal_form` and `bautin_normal_form` recover both coefficients directly from the vector field without symbolic algebra.

[tut_normal_forms-1](@example)

The exact first Lyapunov coefficient error in `Float64` is machine roundoff, and the fifth-order Bautin coefficient error is [bautinL2Float64Err](@number).

## Compute Bogdanov–Takens, Zero–Hopf and Double–Hopf normal forms

The projection formulas of [Kuznetsov1999b](@cite), [Kuznetsov2023a](@cite), Section 8.7, and [Bosschaert2024](@cite), pp. 421–427, classify every codimension-two equilibrium singularity directly in ``\mathbb{R}^n``. Calling `bogdanov_takens_normal_form` returns both normal-form coefficients `(a, b)` and the complete quadratic parameter unfolding `(K10, K01, K02, K11)`; `zero_hopf_normal_form` and `double_hopf_normal_form` extract the exact Gavrilov–Guckenheimer and simple-versus-difficult invariants `s`, `θ`, and `δ`.

[tut_normal_forms-2](@example)

[Sweeping the Bautin parameter across the subcritical Hopf and fold-of-cycles curves causes stable and unstable periodic orbits to approach, collide tangentially at the exact fold parabola, and vanish.](@animation:tut_normal_forms_anim)

## Expose fifth-order finite-difference breakdown on Bautin

Evaluating the directional fifth derivative ``E(e_1, e_1, e_1, e_1, e_1)`` on the coupled three-dimensional Bautin system with an ``O(h^2)`` central finite difference of step ``h`` trades truncation error ``O(h^2)`` against floating-point cancellation ``O(\epsilon_{\mathrm{mach}} / h^5)``. Across the step-size sweep in `Float64`, the optimal step near ``h \approx 5 \times 10^{-3}`` leaves a minimum relative error near [bautinL2FdBestErr](@number), losing more than ten digits of accuracy before the normal-form sum even begins.

[tut_normal_forms-3](@example)

[Left: fifth-order finite-difference U-curve stalling near five digits of accuracy against flat machine-precision Taylor-jet AD. Right: monotonic four-precision Taylor-jet convergence on the irrational Bautin second Lyapunov coefficient and Bazykin Bogdanov–Takens unfolding vector.](@drawing:tut_normal_forms_fd_vs_ad)

Inspect the [finite-difference breakdown sweep](@data:bautin_fd_curve) and the [four-precision Taylor-jet table](@data:bautin_ad_precision).

## Recover full precision across Float32, Float64, Double64 and BigFloat

Replacing finite differences with dyadic signed polarization over univariate truncated Taylor series (`WaveContinuation.ContinuationJet`, following [Hairer1993a](@cite), pp. 47–49) evaluates `multilinear_B`, `multilinear_C`, `multilinear_D`, and `multilinear_E` without any step-size parameter. Re-running `bautin_normal_form` in `Float32`, `Float64`, `Double64`, and `BigFloat` drops the error monotonically to [bautinL2Float64Err](@number) (`Float64`), [bautinL2Double64Err](@number) (`Double64`), and [bautinL2BigFloatErr](@number) (`BigFloat`).

[tut_normal_forms-4](@example)

No code change is needed to switch precision: passing typed state and parameter vectors promotes every internal bordered solve and Taylor jet automatically.

## Switch from a supercritical Hopf point onto a WaveOrbits limit cycle

Once `hopf_normal_form` confirms supercriticality (`l1 < 0`), `switch_hopf_to_cycle` constructs the asymptotic periodic-orbit seed at amplitude ``\epsilon`` and hands it directly to `WaveOrbits.solve_orbit`. Checking the converged radius and period against the exact Stuart–Landau circle confirms seamless hand-off between `WaveBifurcations` and `WaveOrbits`.

[tut_normal_forms-5](@example)

See [normal forms](normal-forms.md) for the complete reference of multilinear AD helpers and normal-form structs. The next tutorial [reduces reversible spatial-dynamics water-wave equations and Wilton ripples](tutorial-spatial-wilton.md).
