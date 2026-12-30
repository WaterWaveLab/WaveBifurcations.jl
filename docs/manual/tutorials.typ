// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)

= Worked tutorials <tutorials>

The five progressive tutorials below teach every major computational decision in `WaveBifurcations` through five acts each: a hand-checkable baseline, a quantitative nonlinear confrontation, a controlled breakdown showing how a plausible shortcut fails silently, a principled recovery verified with assertions, and an extended-precision or real-wave check with explicit diagnostics. Every script lives under `docs/examples/` and executes cleanly both standalone (`make tutorials`) and sequentially in one Julia session.

== Equilibrium curves, Hopf detection and singularities <tutorial-equilibria>

This first tutorial solves the decision problem of locating equilibrium folds and Hopf points, continuing them in two parameters across organizing centers, rejecting neutral saddles, and classifying degenerate steady-state singularities (`docs/examples/tut_equilibria.jl`, proved in @equilibria).

*Act 1 (Hand prediction on cusp and Bautin equilibria).* Direct bordered locators #name("locate_equilibrium_fold") and #name("locate_hopf") recover exact fold and Hopf coordinates on the cubic cusp normal form and canonical Bautin oscillator to machine precision.

#example("tut_equilibria-1")

*Act 2 (Two-parameter fold and squared-operator Hopf continuation).* Calling #name("continue_fold") traces the exact semicubical cusp parabola $alpha_1^2 - (4 / 27) alpha_2^3 = 0$, while #name("continue_hopf") continues the squared operator $f_u^2 + kappa I$ smoothly across $kappa = 0$ at a Bogdanov--Takens point (@fig-tut_equilibria_cusp).

#example("tut_equilibria-2")

#drawing("tut_equilibria_cusp", placement: none, width: 100%, caption: [Left: two-parameter fold curve traced through the cusp at $(alpha_1, alpha_2) = (0, 0)$ by #name("continue_fold"). Right: squared Hopf frequency $kappa = omega^2$ crossing smoothly through zero at the Bogdanov--Takens point into the real neutral-saddle region $kappa < 0$.]) <fig-tut_equilibria_cusp>

*Act 3 (Controlled breakdown from raw bialternate Hopf monitoring).* Evaluating the bialternate determinant $psi_H = det (2 A dot.o I)$ directly at a real neutral saddle ($plus.minus sigma$) produces an exact zero indistinguishable from an imaginary Hopf crossing without checking $kappa = omega^2$ (@fig-tut_equilibria_anim).

#example("tut_equilibria-3")

#animation("tut_equilibria_anim", caption: [Key frames of the complex eigenvalue pair colliding at the origin and splitting into a real neutral saddle pair across the Bogdanov--Takens point beside the linear crossing of $kappa = omega^2$.]) <fig-tut_equilibria_anim>

*Act 4 (Neutral-saddle filtering and Lyapunov--Schmidt classification).* Using #name("detect_equilibrium_bifurcations") separates `:H` from `:neutral_saddle` cleanly, while #name("lyapunov_schmidt") and #name("classify_singularity") separate fold, transcritical, isola, pitchfork, hysteresis, asymmetric cusp (using $g_(v v v)$), and winged cusp germs.

#example("tut_equilibria-4")

*Act 5 (Krylov--Schur monitoring and Double64 refinement).* Passing `method = :krylov` to #name("hopf_test_function") scales spectral Hopf detection beyond small dense systems, and running #name("locate_codim2") in `Double64` verifies thirty-digit accuracy.

#example("tut_equilibria-5")

== Exact Taylor-jet normal forms <tutorial-normal-forms>

This second tutorial demonstrates exact dyadic polarized Taylor-jet multilinear automatic differentiation across all codimension-one and codimension-two equilibrium normal forms (`docs/examples/tut_normal_forms.jl`, proved in @normal-forms).

*Act 1 (Exact Stuart--Landau, cusp and Bautin baselines).* Calling #name("hopf_normal_form") and #name("bautin_normal_form") recovers $ell_1$ and fifth-order $ell_2$ directly to #number("bautinL2Float64Err") in `Float64`.

#example("tut_normal_forms-1")

*Act 2 (Bogdanov--Takens, Zero--Hopf and Double--Hopf projections).* Calling #name("bogdanov_takens_normal_form") extracts $(a, b)$ together with $(K_(1 0), K_(0 1), K_(0 2), K_(1 1))$, while #name("zero_hopf_normal_form") and #name("double_hopf_normal_form") classify the remaining codimension-two equilibrium centers.

#example("tut_normal_forms-2")

#animation("tut_normal_forms_anim", caption: [Key frames of the Bautin oscillator phase plane sweeping $alpha_1$ across the subcritical Hopf bifurcation and fold-of-cycles curve $alpha_1 = -alpha_2^2 / 4$ as stable and unstable periodic orbits collide and vanish.]) <fig-tut_normal_forms_anim>

*Act 3 (Controlled breakdown of fifth-order finite differences).* Sweeping step size $h$ in the $O (h^2)$ seven-point central finite-difference approximation to the directional fifth derivative $E (e_1, e_1, e_1, e_1, e_1)$ on the three-dimensional coupled Bautin system reveals a `Float64` cancellation minimum near #number("bautinL2FdBestErr") (@fig-tut_normal_forms_fd_vs_ad, while @fig-tut_normal_forms_anim illustrates the Bautin cycle collision).

#example("tut_normal_forms-3")

#drawing("tut_normal_forms_fd_vs_ad", placement: none, width: 100%, caption: [Left: $O (h^2)$ central fifth-order finite-difference error U-curve for $E (e_1, e_1, e_1, e_1, e_1)$ in `Float64` versus exact polarized Taylor-jet automatic differentiation. Right: monotonic multi-precision convergence on Bautin $ell_2 = -1 / sqrt(2)$ and Bazykin Bogdanov--Takens unfolding $K_(0 2)$ across `Float32`, `Float64`, `Double64`, and `BigFloat`.]) <fig-tut_normal_forms_fd_vs_ad>

*Act 4 (Principled recovery across four floating-point types).* Evaluating #name("bautin_normal_form") in `Float32`, `Float64`, `Double64`, and `BigFloat` achieves errors #number("bautinL2Float64Err") in `Float64`, #number("bautinL2Double64Err") in `Double64`, and exact 256-bit machine precision (`0.0`, plotted at the #number("bautinL2BigFloatErr") floor) in `BigFloat` with zero code changes.

#example("tut_normal_forms-4")

*Act 5 (Hopf-to-cycle branch switching into `WaveOrbits`).* Calling #name("switch_hopf_to_cycle") launches a supercritical limit cycle directly into `WaveOrbits.solve_orbit` matching the exact analytical circle.

#example("tut_normal_forms-5")

== Reversible spatial dynamics and Wilton ripples <tutorial-spatial-wilton>

This third tutorial applies Haragus--Iooss spatial-dynamics reductions and capillary--gravity Wilton-ripple analysis to steady travelling water waves (`docs/examples/tut_spatial_wilton.jl`, proved in @spatial-dynamics).

*Act 1 (Exact Korteweg--de Vries $0^(2+)$ reduction).* Checking #name("check_reversibility") and calling #name("reversible_02_normal_form") with #name("reversible_02_solitary_predictor") reproduces the exact $op("sech")^2$ solitary wave profile.

#example("tut_spatial_wilton-1")

*Act 2 (Exact focusing transition $q_2 (nu) = 3 / 4 - (19 / 18) nu^2$).* Sweeping #name("hamiltonian_hopf_normal_form") across $nu$ at $gamma = 1$ using the four-parameter overload `[P, mu, nu, gamma]` of #name("kawahara_spatial_system") pinpoints the exact focusing threshold $nu_c = sqrt(27 / 38)$ (@fig-tut_spatial_wilton_anim shows the growing focusing packet for $P < 2$).

#example("tut_spatial_wilton-2")

#animation("tut_spatial_wilton_anim", caption: [Key frames of the focusing bright envelope solitary wave packet of $u'''' + P u'' + u - u^2 = 0$ growing as $P$ decreases below $2$ beside the spatial eigenvalues splitting off $plus.minus i$.]) <fig-tut_spatial_wilton_anim>

*Act 3 (Controlled breakdown in defocusing and Belyakov regimes).* Requesting a bright envelope predictor when $q_2 > 0$ or at the real Belyakov point $P = -2$ raises explicit diagnostic errors instead of launching spurious guesses.

#example("tut_spatial_wilton-3")

*Act 4 (Seeding and converging a focusing envelope pulse in `WaveOrbits`).* Passing #name("hamiltonian_hopf_envelope_predictor") into `WaveOrbits.HomoclinicProblem` with `ReversibleSymmetry` converges cleanly to the fourth-order solitary wave packet (@fig-tut_spatial_wilton_profiles compares the KdV $0^(2+)$ predictor and $1:2$ Wilton branches).

#example("tut_spatial_wilton-4")

#drawing("tut_spatial_wilton_profiles", placement: none, width: 100%, caption: [Left: coexisting elevation-crested and dimpled-crested $1:2$ deep-water Wilton ripple branches predicted by #name("wilton_ripple_normal_form"). Right: reversible $0^(2+)$ Korteweg--de Vries solitary-wave predictor against the exact $op("sech")^2$ profile.]) <fig-tut_spatial_wilton_profiles>

*Act 5 (Finite-depth and deep-water Wilton ripples).* Calling #name("wilton_critical_bond") and #name("wilton_ripple_normal_form") verifies both limits (the depth Bond number $tau_c / (k d)^2 -> 1 / 3$ as $k d -> 0$ and the wavenumber Bond number $tau_c -> 1 / m$ as $k d -> oo$) and constructs both coexisting $1:2$ ripple branches.

#example("tut_spatial_wilton-5")

== Limit-cycle bifurcations, PRCs and homoclinics <tutorial-cycles-bt>

This fourth tutorial computes continuous adjoint Phase Response Curves, classifies periodic-orbit bifurcations on `WaveOrbits` collocation meshes, and launches homoclinic orbits from Bogdanov--Takens points (`docs/examples/tut_cycles_bt.jl`, proved in @cycles).

*Act 1 (Exact Stuart--Landau continuous PRC and pointwise conservation).* Calling #name("compute_prc") recovers $Z (tau) = 2 (-sin (2 pi tau), cos (2 pi tau))$ and verifies $max_tau |chevron.l Z (tau), f (u (tau)) chevron.r - 1| = #number("prcMaxIdentityErr")$.

#example("tut_cycles_bt-1")

*Act 2 (`LPC`, `PD`, and `NS` normal forms and period-doubling switch).* Calling #name("lpc_normal_form"), #name("pd_normal_form"), #name("ns_normal_form"), and #name("switch_period_doubling") classifies cycle criticality and seeds a period-$2 T$ branch (@fig-tut_cycles_pd_prc).

#example("tut_cycles_bt-2")

#drawing("tut_cycles_pd_prc", placement: none, width: 100%, caption: [Left: continuous adjoint Phase Response Curve component $Z_1 (tau)$ and scaled normalized-phase derivative $Z'_1 (tau) / (2 pi)$ on the Stuart--Landau cycle. Right: transverse antiperiodic modes of the converged period-$4 pi$ doubled limit cycle launched from a supercritical `PD` point.]) <fig-tut_cycles_pd_prc>

*Act 3 (Controlled breakdown on coarse meshes and Appendix A factor check).* Under-resolving the collocation mesh degrades the pointwise `PRC` normalization identity visibly, and the analytical cycle test exposes the factor-of-two discrepancy in @rem-kuznetsov-errata immediately.

#example("tut_cycles_bt-3")

*Act 4 (Codimension-two cycle monitors along `PD` and `NS` curves).* Refining the mesh back to the Act 1 resolution restores full `PRC` accuracy while #name("cycle_codim2_monitors") evaluates the eight Neimark--Sacker codimension-two monitors (out of eleven across `LPC`, `PD`, and `NS` curves) and flags `GPD` and `R4` along two-parameter branches.

#example("tut_cycles_bt-4")

*Act 5 (Bogdanov--Takens homoclinic startup into `WaveOrbits`).* Calling #name("bt_homoclinic_predictor") and #name("bt_to_homoclinic_problem") feeds directly into `WaveOrbits.solve_connecting_orbit`, converging to residual #number("btHomoclinicResidual") along $alpha_1 = -(6 / 25) alpha_2^2 + O (|alpha_2|^3)$ on the position-unfolded Bogdanov--Takens test family (@fig-tut_cycles_bt_anim).

#example("tut_cycles_bt-5")

#animation("tut_cycles_bt_anim", caption: [Key frames of the converged Bogdanov--Takens homoclinic orbit growing in the phase plane as the unfolding scale $epsilon_"code"$ increases beside the leading quadratic Melnikov locus in the $(alpha_2, alpha_1)$ plane.]) <fig-tut_cycles_bt_anim>

#pagebreak(weak: true)
== Discrete maps, strong resonances and homoclinic snaking <tutorial-maps-snaking>

This fifth tutorial joins iterated discrete and Poincaré return maps with equivariant PDE kernel branching and one-dimensional Swift--Hohenberg homoclinic snaking (`docs/examples/tut_maps_snaking.jl`, proved in @maps-and-pde).

*Act 1 (Logistic and Hénon flip bifurcations via exact chain-rule Taylor jets).* Calling #name("locate_map_bifurcation"), #name("map_flip_normal_form"), and #name("switch_map_period_doubling") detects supercritical flips and steps onto period-two orbits verified with #name("iterate_map") (and wrapped in #name("iterated_map_system") for multi-iterate continuation).

#example("tut_maps_snaking-1")

*Act 2 (Strong resonances `R1`--`R4` and Poincaré return maps).* Evaluating #name("map_resonance_normal_form") classifies the `R4` modulus $|A|$ transition cleanly while #name("poincare_map_system") builds a smooth section map from a continuous flow.

#example("tut_maps_snaking-2")

*Act 3 (Controlled breakdown on a six-dimensional $D_6$ PDE kernel).* Calling #name("kernel_isotropy_subgroups") on the two-dimensional Swift--Hohenberg equation exposes the six-dimensional hexagonal kernel where naive one-dimensional switching misses transcritical hexagonal coupling.

#example("tut_maps_snaking-3")

*Act 4 (Algebraic Bifurcation Equations and $D_6$ rolls versus hexagons).* Calling #name("algebraic_bifurcation_equations") and #name("switch_equivariant_branch") separates transcritical hexagons ($H^+$ and $H^-$) from pitchfork rolls ($R$) cleanly (@fig-tut_maps_patterns).

#example("tut_maps_snaking-4")

#drawing("tut_maps_patterns", placement: none, width: 100%, caption: [Left: two-dimensional Swift--Hohenberg hexagonal pattern ($H^+$ kernel direction) launched by #name("switch_equivariant_branch") on the $D_6$ lattice, tiled across two vertical periods $[0, 4 pi] times [0, 8 pi / sqrt(3)]$ at equal physical scale (`1:1` aspect ratio). Right: Hénon period-one to period-two flip bifurcation at $b = 0.2$.]) <fig-tut_maps_patterns>

*Act 5 (One-dimensional Swift--Hohenberg homoclinic snaking).* Calling #name("continue_snaking_1d") on the cubic--quintic Swift--Hohenberg equation at $b_3 = 2.0$ traces #number("snakingL0Folds") folds on $L_0$, #number("snakingLpiFolds") folds on $L_pi$, and asymmetric connecting rungs across the pinning window (@fig-tut_maps_snaking_anim).

#example("tut_maps_snaking-5")

#animation("tut_maps_snaking_anim", caption: [Key frames of the one-dimensional Swift--Hohenberg localized wave packet nucleating symmetric pairs of rolls as the continuation cursor climbs the $L_0$ homoclinic snaking ladder.]) <fig-tut_maps_snaking_anim>
