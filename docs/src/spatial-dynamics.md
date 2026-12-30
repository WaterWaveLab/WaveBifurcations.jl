<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Reversible spatial dynamics and Wilton ripples

Reduce reversible and Hamiltonian travelling-wave equations onto low-dimensional center manifolds, seed solitary and envelope waves into `WaveOrbits`, and resolve resonant capillary–gravity Wilton ripples.

The [spatial dynamics and Wilton tutorial](tutorial-spatial-wilton.md) verifies the exact focusing threshold of the fourth-order Kawahara–Swift–Hohenberg equation, continues a seeded envelope solitary wave, and splits the coexisting elevation and dimpled `1:2` Wilton branches. See [spatial-dynamics](@manual) for the center-manifold proofs.

## Reversible spatial systems

Steady travelling waves satisfy spatial evolution equations ``u_x = F(u, \mu)`` carrying a linear reversing involution ``R`` with ``R^2 = I`` and ``R F(u, \mu) = -F(R u, \mu)``, as formulated in [Kirchgassner1982](@cite), [Iooss1992](@cite) and [Dias2003a](@cite). Wrap the vector field and involution in `SpatialDynamicsSystem` and confirm discrete symmetry with `check_reversibility`.

```@docs
SpatialDynamicsSystem
check_reversibility
kdv_spatial_system
kawahara_spatial_system
water_wave_reversible_system
```

## Reversible center-manifold normal forms

Following [Haragus2011](@cite), Chapter 4, Sections 4.3.1–4.3.4, and [Iooss1993](@cite), three primary spatial resonances govern water-wave solitary profiles. At a reversible ``0^{2+}`` or ``0^{2-}`` double-zero point, the two-dimensional center manifold reduces to

```math
A_x = B, \quad B_x = c_1 \mu A + c_2 A^2 + c_3 A^3 + O(|A|^4),
```

predicting `sech²` solitary waves when ``c_2 \neq 0`` and symmetric `sech` pulses when ``c_2 = 0, c_3 < 0``. At a reversible ``(i k_0)^2`` Hamiltonian–Hopf collision, the four-dimensional center manifold reduces to the Iooss–Pérouème normal form with cubic coefficient ``q_2``; negative ``q_2`` guarantees bifurcating bright envelope solitary waves seeded directly into `WaveOrbits` via `hamiltonian_hopf_envelope_predictor`. At a ``0^2(i k_0)`` resonance, `reversible_02_hopf_normal_form` extracts the coupling between the solitary core and the oscillatory tail.

```@docs
Reversible02NormalForm
HamiltonianHopfNormalForm
Reversible02HopfNormalForm
reversible_02_normal_form
reversible_02_solitary_predictor
hamiltonian_hopf_normal_form
hamiltonian_hopf_envelope_predictor
reversible_02_hopf_normal_form
```

## Capillary–gravity Wilton ripples

When surface tension equates the linear phase speeds of harmonics ``k`` and ``m k``, regular Stokes perturbation breaks down through a resonant divisor ([Wilton1915](@cite); [McGoldrick1970](@cite); [Langer2024](@cite)). In finite depth ``d``, the critical Bond number satisfies

```math
\tau_c(m, k d) = \frac{m \tanh(k d) - \tanh(m k d)}{m (m \tanh(m k d) - \tanh(k d))},
```

approaching the deep-water value ``1 / m`` as ``k d \to \infty``. Calling `wilton_ripple_normal_form` constructs the ``O(2)``-equivariant two-mode resonant normal form of [Haragus2011](@cite), Section 4.2, and returns the coexisting elevation-crested and dimpled-crested ripple branches.

```@docs
WiltonRippleNormalForm
wilton_critical_bond
wilton_ripple_normal_form
```
