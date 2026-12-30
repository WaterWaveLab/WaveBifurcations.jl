<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Tutorial on limit-cycle bifurcations, PRCs and homoclinics

Compute continuous adjoint Phase Response Curves (`PRC` and `dPRC`), classify limit-cycle folds (`LPC`), period doublings (`PD`), and Neimark–Sacker bifurcations (`NS`) on Gauss–Legendre collocation meshes, switch onto period-doubled cycles, and seed homoclinic orbits from Bogdanov–Takens points.

Run the five parts of `docs/examples/tut_cycles_bt.jl` in order in one Julia session. The [installation instructions](index.md) give the environment. Every orbit uses `WaveOrbits` collocation segments with dimensionless time normalized on ``[0, 1]``. See [tutorial-cycles-bt](@manual) for the proofs and the documented corrections to [Kuznetsov2023a](@cite), Appendix A.

## Verify the exact Stuart–Landau Phase Response Curve and identity

On the supercritical Stuart–Landau cycle ``\dot{x} = p x - y - x(x^2 + y^2)``, ``\dot{y} = x + p y - y(x^2 + y^2)`` at ``p = 1/4`` (radius ``r_0 = 1/2``, period ``T = 2\pi``), the continuous Malkin adjoint Phase Response Curve of [Ermentrout1996](@cite) and [Govaerts2006](@cite) is known in closed form: ``Z(\tau) = 2(-\sin(2\pi\tau), \cos(2\pi\tau))``. Calling `compute_prc` solves the periodic adjoint collocation problem and confirms pointwise conservation ``\langle Z(\tau), f(u(\tau)) \rangle = 1`` across the entire cycle to [prcMaxIdentityErr](@number).

[tut_cycles_bt-1](@example)

Inspect the [PRC comparison table](@data:cycles_prc_stuart). The derivative Phase Response Curve `dZ` satisfies the exact tangential identity without finite-differencing the periodic solution.

## Classify cycle folds, period doubling and Neimark–Sacker bifurcations

Applying `lpc_normal_form`, `pd_normal_form`, and `ns_normal_form` directly on `WaveOrbits.PeriodicOrbit` solutions evaluates the periodic center-manifold projections of [Witte2013](@cite) and [Kuznetsov2023a](@cite), Section 10.3 (with the corrected factors ``1/6`` in equation A.29 and ``2 B(h_{11}, v)`` in equation A.40). On a supercritical period-doubling bifurcation, `switch_period_doubling` constructs the period-``2T`` doubled orbit guess ready for `WaveOrbits.solve_orbit`.

[tut_cycles_bt-2](@example)

[Left: continuous adjoint Phase Response Curve and derivative Phase Response Curve on the Stuart–Landau cycle against exact formulas. Right: period-doubled cycle launched by switching from a period-doubling bifurcation.](@drawing:tut_cycles_pd_prc)

## Expose coarse-mesh PRC drift and verify the Appendix A correction

Evaluating a Phase Response Curve or periodic normal form on an under-resolved collocation mesh breaks the pointwise invariance ``\langle Z(\tau), f(u(\tau)) \rangle = 1`` visibly before the periodic profile itself looks distorted. Similarly, applying the unpatched prefactor ``1/3`` printed in equation (A.29) of [Kuznetsov2023a](@cite) doubles the true period-doubling coefficient `c_PD` on an exact analytical cycle benchmark.

[tut_cycles_bt-3](@example)

Monitoring `prc.normalization_error` provides an automatic, parameter-free check of adjoint resolution on every autonomous limit cycle.

## Recover accurate PRCs and monitor codimension-two cycle singularities

Refining the Gauss–Legendre collocation mesh collapses `prc.normalization_error` back to machine precision, while `cycle_codim2_monitors` evaluates all eleven codimension-two periodic-orbit test functions of [Witte2013](@cite) (`CP_LC`, `GPD`, `CH`, `R1`–`R4`, `LPPD`, `LPNS`, `PDNS`, `NSNS`) cleanly along two-parameter `continue_lpc`, `continue_pd`, and `continue_ns` branches.

[tut_cycles_bt-4](@example)

## Launch a WaveOrbits homoclinic orbit from a Bogdanov–Takens point

Starting solely from the local `BogdanovTakensNormalForm` of ``\dot{u}_1 = u_2``, ``\dot{u}_2 = \beta_1 + \beta_2 u_1 + u_1^2 - u_1 u_2`` at the origin, `bt_homoclinic_predictor` constructs the third-order asymptotic homoclinic profile and parameter locus ``\beta_1 = -(6/25)\beta_2^2 + O(|\beta_2|^3)`` following [BEYN1994](@cite), [Al-Hdaibat2016](@cite), and [Bosschaert2024](@cite). Passing the predictor through `bt_to_homoclinic_problem` into `WaveOrbits.solve_connecting_orbit` converges cleanly to residual [btHomoclinicResidual](@number).

[tut_cycles_bt-5](@example)

[Growing Bogdanov–Takens homoclinic orbit in the phase plane traced smoothly away from the origin beside the exact quadratic Melnikov parameter locus in the unfolding plane.](@animation:tut_cycles_bt_anim)

Inspect the [homoclinic locus data](@data:cycles_bt_homoclinic) or review [limit cycles and PRCs](cycles.md) for all cycle continuation options. The final tutorial [explores discrete-map resonances and equivariant Swift–Hohenberg snaking](tutorial-maps-snaking.md).
