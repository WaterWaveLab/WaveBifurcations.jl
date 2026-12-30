<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Models and equations

Choose a bifurcation formulation by the object undergoing instability, the symmetry of the governing equations and the codimension of the singularity.

Start with the geometric object. Equilibria lose stability at folds, branch points and Hopf points; periodic orbits lose stability at cycle folds, period doublings and Neimark–Sacker bifurcations; reversible spatial ODEs organize solitary and envelope water waves; discrete maps capture Poincaré sections; and symmetric partial differential equations select rolls, squares, hexagons and localized snaking states.

Each entry states its defining equations, symbols, assumptions, checks and Julia interface. All examples use dimensionless coordinates and preserve the caller's units and floating-point precision. See [models](@manual) for the matching catalogue in the technical manual.

## Equilibrium singularities and exact normal forms

Use [equilibria and singularities](equilibria.md) for minimally augmented two-parameter continuation and numerical Lyapunov–Schmidt classification, and [exact normal forms](normal-forms.md) for Taylor-jet automatic-differentiation coefficients through fifth order.

[minimally-augmented-equilibrium](@model)

[lyapunov-schmidt-singularities](@model)

[kuznetsov-normal-forms](@model)

## Reversible spatial dynamics and Wilton ripples

Use [spatial dynamics](spatial-dynamics.md) when the independent variable is space along a steady travelling wave with a linear reversing involution or a harmonic capillary–gravity resonance.

[reversible-hamiltonian-spatial](@model)

[wilton-ripple-resonance](@model)

## Limit cycles, phase response and homoclinic startup

Use [limit-cycle bifurcations](cycles.md) to classify and continue periodic-orbit bifurcations on `WaveOrbits` collocation meshes, compute continuous adjoint phase response curves, and seed homoclinic connecting orbits directly from a Bogdanov–Takens point.

[limit-cycle-bifurcations](@model)

[phase-response-and-bt-homoclinic](@model)

## Discrete maps and equivariant PDE pattern selection

Use [discrete maps](maps.md) for iterated Poincaré return maps and strong resonances, and [equivariant PDE branching](equivariant-pde.md) for symmetry-breaking patterns and homoclinic snaking.

[discrete-map-bifurcations](@model)

[equivariant-pde-snaking](@model)
