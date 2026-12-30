<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Tutorial on discrete maps, strong resonances and homoclinic snaking

Analyze fixed points and period-``k`` cycles of discrete and Poincaré return maps through strong resonances `R1`–`R4`, decompose symmetric PDE kernels via `D₆` Algebraic Bifurcation Equations, and trace the full `L₀` and `L_π` homoclinic snaking ladder of the one-dimensional Swift–Hohenberg equation.

Run the five parts of `docs/examples/tut_maps_snaking.jl` in order in one Julia session. The [installation instructions](index.md) give the environment. Every map and PDE benchmark uses dimensionless coordinates. See [tutorial-maps-snaking](@manual) for the accompanying derivations.

## Verify logistic and Hénon period doubling with exact Taylor jets

The logistic map ``x_{n+1} = \alpha x_n (1 - x_n)`` undergoes a supercritical flip bifurcation at ``(\alpha, x) = (3, 2/3)``, and the Hénon map ``(x, y) \to (a - x^2 + b y, x)`` flips at ``a = 3(1 - b)^2 / 4``. Wrapping either map in `DiscreteMapSystem` allows `locate_map_bifurcation`, `map_flip_normal_form`, and `switch_map_period_doubling` to step directly onto the period-two branch of `iterated_map_system(sys, 2)` using exact chain-rule Taylor jets rather than finite differences.

[tut_maps_snaking-1](@example)

Inspect the [Hénon cascade data](@data:maps_henon_cascade). Every iterate ``G^{(k)}`` propagates `ContinuationJet` derivatives through all compositions automatically.

## Classify strong resonances R1–R4 and Poincaré return maps

At a `1:4` strong resonance (`R4`, multipliers ``\pm i``), the single complex modulus ``|A|`` of [Kuznetsov2023a](@cite), Section 9.5.4, decides whether invariant period-four cycles emerge (`|A| > 1`) or no period-four cycles bifurcate (`|A| < 1`). Evaluating `map_resonance_normal_form(sys, :R4, ...)` distinguishes both regimes cleanly, while `poincare_map_system` extracts a smooth discrete return map directly from an autonomous ODE flow.

[tut_maps_snaking-2](@example)

## Expose naive single-mode switching on multi-dimensional symmetric PDE kernels

On a two-dimensional periodic hexagonal domain, the Swift–Hohenberg equation ``0 = r u - (1 + \Delta)^2 u + \nu u^2 - u^3`` is equivariant under the hexagonal symmetry group `D_6` (`d6_hex_group`). At the primary instability ``r = 0``, the critical kernel is six-dimensional (three real wavevector pairs). Treating that instability with a generic one-dimensional branch switcher misses the transcritical quadratic coupling between hexagonal modes (`H^+` and `H^-`) and fails to separate rolls from hexagons.

[tut_maps_snaking-3](@example)

Inspecting `kernel_isotropy_subgroups` immediately reveals the multi-dimensional kernel and its axial isotropy subspaces before any nonlinear solver is launched.

## Separate rolls and hexagons with Algebraic Bifurcation Equations

Calling `algebraic_bifurcation_equations` computes the exact quadratic and cubic Taylor-jet reduced equations on the six-dimensional `D_6` kernel following [Golubitsky1988](@cite), Chapter XIII, and [Uecker2014](@cite). Passing the reduced equations to `switch_equivariant_branch` launches both the transcritical hexagonal branches (`H^+`/`H^-`, nonzero quadratic projection whenever ``\nu \neq 0``) and the pitchfork roll branches (`R`) cleanly inside their fixed-point subspaces.

[tut_maps_snaking-4](@example)

[Left: two-dimensional Swift–Hohenberg hexagonal pattern launched by equivariant D_6 branch switching alongside the roll mode. Right: Hénon period-doubling cascade traced across iterated maps.](@drawing:tut_maps_patterns)

## Trace the 1D Swift–Hohenberg homoclinic snaking ladder

For the one-dimensional cubic–quintic Swift–Hohenberg PDE ``0 = r u - (1 + \partial_x^2)^2 u + b_3 u^3 - u^5`` in the subcritical snaking regime ``b_3 = 2.0`` ([Burke2007](@cite); [Lloyd2008](@cite)), `continue_snaking_1d` traces both the even reflection-symmetric branch ``L_0`` ([snakingL0Folds](@number) folds) and the odd reflection-symmetric branch ``L_{\pi}`` ([snakingLpiFolds](@number) folds) across the finite pinning window and switches onto asymmetric connecting rungs.

[tut_maps_snaking-5](@example)

[As the continuation cursor climbs the intertwined homoclinic snaking ladder of the one-dimensional Swift–Hohenberg equation, the localized wave packet adds symmetric pairs of oscillations at every pair of folds.](@animation:tut_maps_snaking_anim)

Inspect the [snaking ladder data](@data:hero_snaking_1d) or the [localized wave profiles](@data:maps_snaking_profiles), and review [discrete maps](maps.md) and [equivariant PDEs](equivariant-pde.md) for the complete reference.
