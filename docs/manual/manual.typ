// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#set cite(form: "prose")
#show: manual.with(
  subtitle: "Codimension-one and codimension-two bifurcations, exact normal forms, spatial dynamics and equivariant patterns",
  opening: [
    Nonlinear wave families and dynamical systems reorganize qualitatively across critical parameter curves where equilibria fold or oscillate, limit cycles double in period or spawn invariant tori, solitary wave packets focus or disperse, and symmetric spatial patterns snake through finite pinning windows. Below, `WaveBifurcations` traces an exact two-parameter Bautin organizing diagram separating supercritical Hopf, subcritical Hopf, and fold-of-cycles regimes alongside the intertwined $L_0$ and $L_pi$ homoclinic snaking ladder of the one-dimensional Swift--Hohenberg partial differential equation.

    #drawing("hero_bifurcations", placement: none, width: 74%, caption: [Left: two-parameter Bautin diagram of the generalized Hopf oscillator showing the Hopf curve $alpha_1 = 0$ crossing the generalized Hopf point `GH` at $alpha_2 = 0$, where the exact fold-of-cycles curve $alpha_1 = -alpha_2^2 / 4$ emerges into $alpha_2 > 0$. Right: one-dimensional cubic--quintic Swift--Hohenberg homoclinic snaking of even ($L_0$) and odd ($L_pi$) localized states with asymmetric connecting rungs.]) <fig-hero_bifurcations>

    Six pillars unify bifurcation theory in arbitrary precision: bordered equilibrium continuation, bialternate and Krylov--Schur Hopf monitors, and Lyapunov--Schmidt singularity classification; exact dyadic polarized Taylor-jet Kuznetsov normal forms through fifth-order Bautin $ell_2$; Haragus--Iooss reversible spatial-dynamics reductions ($0^(2+)$, $0^(2-)$, $(i k_0)^2$, $0^2 (i k_0)$) and capillary--gravity Wilton ripples; periodic-orbit normal forms, continuous adjoint Phase Response Curves (`PRC`/`dPRC`), and Bogdanov--Takens homoclinic startup on sibling `WaveOrbits.jl` meshes; discrete and Poincaré return-map bifurcations through strong resonances `R1`--`R4`; and equivariant PDE branching ($ZZ_2$, $O (2)$, $D_n$, $D_4$, $D_6$) with Swift--Hohenberg homoclinic snaking.
  ],
  guide: [
    #v(1.5mm)
    Start with @overview for the notation, quick start, and formulations; read @equilibria through @maps-and-pde for proofs and numerical verifications of each engine, @models for the nine-formulation reference catalogue, and @tutorials for five worked five-stage tutorials.
  ],
)

= Organizing bifurcations, normal forms and pattern selection <overview>

Numerical continuation tracks smooth solution sheets until an eigenvalue or Floquet multiplier crosses the stability boundary; understanding what emerges beyond that crossing requires bordered defining systems to locate and continue the bifurcation locus in two parameters, exact higher-order multilinear projections to evaluate the critical normal-form coefficients, and structured branch-switching predictors to launch every emerging equilibrium, periodic orbit, solitary wave, or localized pattern cleanly. Built directly atop `WaterWaveBase.jl`, `WaveContinuation.jl`, and `WaveOrbits.jl`, `WaveBifurcations.jl` provides the unified Layer 3 bifurcation and normal-form engine of the WaterWaveLab Julia ecosystem.

== First exact normal form in seven lines <quickstart>

Install Julia 1.10 or later, activate an environment containing `WaveBifurcations`, and evaluate the reversible $(i k_0)^2$ Hamiltonian--Hopf normal form of the fourth-order Kawahara equation $u'''' + P u'' + u - u^2 = 0$ at its double imaginary collision $P = 2$ (@Dias2003a, Section 3.4). Exact polarized Taylor jets recover the critical wavenumber $k_0 = 1$, linear unfolding slope $q_1 = -1 / 4$, and focusing cubic coefficient $q_2 = -19 / 18$ to machine precision (absolute error #number("kawaharaQ2Err") in `Float64`), confirming the existence of symmetric bright envelope solitary waves for $P < 2$.

#example("first")

To analyze your own equilibrium or dynamical system $u' = f (u, alpha)$ right away, wrap `f(u, alpha)` in `sys = BifurcationSystem(f; state_dim = n, param_dim = m)` and pass `sys` directly into `locate_equilibrium_fold`, `locate_hopf`, `hopf_normal_form`, `bautin_normal_form`, `continue_fold`, or `continue_hopf` (see @tutorials for complete worked scripts and @reference for every signature, including the generic-precision eigensolvers `generic_schur`, `generic_eigen`, and `generic_nullspace`, and the `water_wave_reversible_system` constructor). Every exported routine preserves the caller's floating-point element type (`Float32`, `Float64`, double-double `Double64`, and arbitrary-precision `BigFloat`) in its returned bifurcation points, normal forms, two-parameter curves, and branch predictors. Because all second- through fifth-order directional derivatives are evaluated through exact univariate truncated Taylor series (`WaveContinuation.ContinuationJet`) combined by dyadic signed polarization, no finite-difference step size ever corrupts cubic or quintic normal-form coefficients. All state coordinates, periods, parameters, and tolerances remain in the caller's physical or dimensionless units.

== Promises and roadmap of this manual

This manual makes six concrete promises and keeps each one at its named chapter. First, @equilibria proves the minimally augmented bordered fold system and exact adjoint sensitivity $g_z = -p^T (f_u)_z q$, establishes the bialternate Hopf spectrum and squared-operator bordered system $f_u^2 + kappa I$, proves the fourth-order recursive Lyapunov--Schmidt formulas, and lists the Golubitsky--Schaeffer contact-equivalence recognition conditions (@thm-bordered-fold through @thm-lyapunov-schmidt). Second, @normal-forms proves exact dyadic signed polarization and complex real-split identities through fifth order, proves Kuznetsov's `H` and Bautin `GH` ($ell_2$) projection formulas, summarizes the `LP`, `CP`, `BT` (with the @Bosschaert2024 parameter unfolding), `ZH` (documenting a verified factor-of-two erratum in Theorem 8.6 and Example 8.4 of @Kuznetsov2023a, @rem-kuznetsov-zh-erratum), and `HH` projections, and compares `Float64` (#number("bautinL2Float64Err")), `Double64` (#number("bautinL2Double64Err")), and `BigFloat` (exact to 256-bit precision, plotted at the #number("bautinL2BigFloatErr") floor) accuracy against fifth-order finite-difference breakdown (#number("bautinL2FdBestErr")). Third, @spatial-dynamics proves the Haragus--Iooss reversible $0^(2+)$, $0^(2-)$, $(i k_0)^2$, and $0^2 (i k_0)$ center-manifold reductions, proves $q_2 = (3 / 4) gamma - (19 / 18) nu^2$ for the quadratic--cubic Kawahara--Swift--Hohenberg equation with focusing threshold $nu_c = sqrt(27 / 38)$, and proves the exact finite-depth capillary--gravity Wilton critical Bond number $tau_c (m, k d)$ (@thm-rev02 through @prop-wilton-bond).

Fourth, @cycles proves periodic-orbit `PD` and `NS` normal forms on `WaveOrbits` Gauss--Legendre collocation meshes (summarizing `LPC` and all eleven codimension-two cycle monitors), documents two verified missing numerical factors in Appendix A of @Kuznetsov2023a (@rem-kuznetsov-errata), proves pointwise Malkin adjoint invariance $chevron.l Z (tau), f (u (tau), alpha) chevron.r = 1$ for continuous `PRC` and `dPRC` (measured error #number("prcMaxIdentityErr")), and proves the leading Bogdanov--Takens Melnikov homoclinic asymptote $alpha_1 = -(6 / 25) alpha_2^2$ seeding `WaveOrbits` connecting orbits (converged residual #number("btHomoclinicResidual") in @tutorial-cycles-bt). Fifth, @maps-and-pde proves discrete-map `LP`, `PD`, and `NS` normal forms (summarizing strong resonances `R1`--`R4`), proves the Equivariant Branching Lemma (@thm-ebl), states the truncated Algebraic Bifurcation Equations on symmetry-forced kernels ($ZZ_2$, $O (2)$, $D_n$, $D_4$, $D_6$), and demonstrates one-dimensional Swift--Hohenberg homoclinic snaking (#number("snakingL0Folds") folds on $L_0$ and #number("snakingLpiFolds") folds on $L_pi$ in @tutorial-maps-snaking). Sixth, @tutorials presents five progressive five-stage, assertion-checked tutorials (hand prediction, quantitative run, controlled breakdown, recovery, and extended-precision or real-wave check) rendered with multi-panel key-frame montages here and interactive animations online. Global multi-parameter invariant manifolds and chaotic unstable periodic-orbit databases lie outside this scope.

== Shared notation

The table below fixes the shared notation in dimensionless form (`1` denotes a dimensionless quantity; every solver preserves physical units whenever dimensional equations are passed). Chapter-local parameters such as Swift--Hohenberg linear forcing $r$, Bond number $tau$, and complex strong-resonance modulus $|A|$ are defined explicitly where they first appear.

#notation(key: "bifurcations")

== Formulations at a glance

Nine canonical formulations organize `WaveBifurcations`, spanning minimally augmented equilibrium continuation, Lyapunov--Schmidt singularity classification, exact Taylor-jet Kuznetsov normal forms, reversible spatial dynamics, capillary--gravity Wilton ripples, periodic-orbit bifurcations, continuous Phase Response Curves and Bogdanov--Takens homoclinic startup, discrete and Poincaré return maps, and equivariant PDE pattern selection with homoclinic snaking. Full equations, assumptions, conservation laws, exact benchmarks, and verified literature credits appear in @models.

#models()

#include "equilibria.typ"
#include "normal_forms.typ"
#include "spatial_dynamics.typ"
#include "cycles.typ"
#include "maps_and_pde.typ"
#include "models.typ"
#include "tutorials.typ"
#pagebreak()
= Julia names and sources <reference>
#reference()
#pagebreak()
#heading(level: 2, numbering: none, outlined: false)[Sources]
#bibliography("/refs.bib", style: "/WaterWaveDocs/references.csl", title: none)
