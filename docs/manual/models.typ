// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)

= Bifurcation formulations and model catalogue <models>

Every algorithm in `WaveBifurcations` implements one of nine canonical local bifurcation, normal-form, spatial-dynamics, periodic-orbit, discrete-map, or equivariant-branching formulations. Each reference card below collects the defining equations, symbol definitions, assumptions, domain of use, invariants, exact verification benchmarks, primary literature citations, and public Julia entry points from the same shared source synchronized with the online catalogue.

#model("minimally-augmented-equilibrium")

For the proofs of the minimally augmented fold and squared-operator Hopf defining systems, adjoint derivative identity, and bialternate matrix spectrum, see @equilibria.

#model("lyapunov-schmidt-singularities")

For the recursive bordered Lyapunov--Schmidt reduction formulas through fourth order and the Golubitsky--Schaeffer contact-equivalence recognition conditions, see @equilibria.

#model("kuznetsov-normal-forms")

For the exact dyadic signed-polarization theorems up to fifth order, the `H` and `GH` ($ell_2$) projection proofs, and the summary of `LP`, `CP`, `BT`, `ZH`, and `HH` formulas, see @normal-forms.

#model("reversible-hamiltonian-spatial")

For the Haragus--Iooss center-manifold derivations of reversible `0²⁺`, `0²⁻`, `(i k_0)²` Hamiltonian--Hopf, and `0²(i k_0)` normal forms and the exact fifth-order Korteweg--de Vries and Swift--Hohenberg focusing thresholds, see @spatial-dynamics.

#model("wilton-ripple-resonance")

For the exact critical Bond-number dispersion resonance proof in deep and finite water and the `O(2)`-equivariant two-mode Wilton ripple summary, see @spatial-dynamics.

#model("limit-cycle-bifurcations")

For the periodic collocation eigenfunction and adjoint normalization proofs for period-doubling and Neimark--Sacker cycle bifurcations and the eleven codimension-two monitors, see @cycles.

#model("phase-response-and-bt-homoclinic")

For the proof of the continuous Malkin adjoint invariance identity and the leading-order Bogdanov--Takens Melnikov homoclinic derivation into `WaveOrbits`, see @cycles.

#model("discrete-map-bifurcations")

For the discrete-map `LP`, `PD`, and `NS` normal-form proofs and the strong `1:1` through `1:4` resonance summary, see @maps-and-pde.

#model("equivariant-pde-snaking")

For the proof of the Equivariant Branching Lemma, truncated algebraic bifurcation equations, and one-dimensional homoclinic snaking with asymmetric rung switching, see @maps-and-pde.
