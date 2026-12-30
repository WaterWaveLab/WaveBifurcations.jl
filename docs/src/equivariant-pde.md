<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Equivariant PDE branching and homoclinic snaking

Decompose multi-dimensional symmetry-forced kernels, solve reduced algebraic bifurcation equations for rolls, squares and hexagons, and trace localized homoclinic snaking ladders with asymmetric rung switching.

The [discrete maps and snaking tutorial](tutorial-maps-snaking.md) distinguishes rolls from transcritical hexagons on a planar lattice and traces intertwined `L₀` and `L_π` localized states through multiple snaking folds. See [maps-and-pde](@manual) for the equivariant proofs.

## Symmetry groups and equivariant PDE containers

Spatially symmetric partial differential equations satisfy ``F(\gamma u, \alpha) = \gamma F(u, \alpha)`` for every element ``\gamma`` of a symmetry group ``\Gamma`` such as ``Z_2``, ``O(2)``, ``D_n``, ``D_4`` or ``D_6`` ([Golubitsky1988](@cite), Chapters XIII–XV). Construct discrete group representations with `z2_group`, `o2_group`, `dn_group`, `d4_square_group` or `d6_hex_group`, wrap the discretized PDE in `EquivariantPDESystem` (interoperating with `WaterWaveBase` symmetries), and verify equivariance to machine precision with `check_equivariance`.

```@docs
SymmetryGroupSpec
EquivariantPDESystem
IsotropySubgroup
EquivariantBranchSeed
SnakingBranchResult
z2_group
o2_group
dn_group
d4_square_group
d6_hex_group
check_equivariance
```

## Isotropy subgroups and algebraic bifurcation equations

When a symmetric PDE loses stability with a multi-dimensional kernel ``V = \mathrm{ker}\, F_u``, the Equivariant Branching Lemma ([Golubitsky1988](@cite), Theorem XIII.3.3) guarantees a bifurcating branch inside every axial fixed-point subspace ``\mathrm{Fix}(S)`` of dimension one inside ``V``. Calling `kernel_isotropy_subgroups` enumerates these subspaces, `algebraic_bifurcation_equations` evaluates the exact quadratic and cubic reduced bifurcation equations via Taylor-jet AD following [Uecker2014](@cite) and [Dohnal2014](@cite), and `switch_equivariant_branch` constructs ready-to-continue branch seeds for every emerging pattern.

```@docs
kernel_isotropy_subgroups
algebraic_bifurcation_equations
switch_equivariant_branch
```

## Swift–Hohenberg patterns and homoclinic snaking

Canonical one-dimensional and planar Swift–Hohenberg systems ([Swift1977](@cite); [Burke2006](@cite); [Burke2007](@cite); [Lloyd2008](@cite)) are built with exact generic-precision Fourier spectral differentiation via `swift_hohenberg_1d_system` and `swift_hohenberg_2d_system`. Calling `continue_snaking_1d` traces the intertwined `L_0` and `L_π` localized branches (even and odd reflection-symmetric in the cubic–quintic model, or crest-centered and trough-centered even in the quadratic–cubic model) across the pinning window and detects symmetry-breaking pitchfork rungs linking them.

```@docs
swift_hohenberg_1d_system
swift_hohenberg_2d_system
continue_snaking_1d
```
