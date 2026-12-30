// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)

= Discrete return maps and equivariant PDE pattern selection <maps-and-pde>

Poincaré sections reduce continuous periodic orbits to smooth discrete maps $x_(n + 1) = G (x_n, alpha)$, while spatially symmetric partial differential equations select periodic rolls, squares, hexagons, and localized homoclinic-snaking ladders through multi-dimensional equivariant kernels. Both settings share the exact Taylor-jet multilinear differentiation engine of @normal-forms. This chapter keeps the fifth promise of @overview by deriving the discrete-map codimension-one normal forms (and summarizing the strong $1:1$ through $1:4$ resonances of @Kuznetsov2005a and @Kuznetsov2023a), proving the Equivariant Branching Lemma and stating the reduced algebraic bifurcation equations of @Golubitsky1988 and @Uecker2014, and illustrating one-dimensional Swift--Hohenberg homoclinic snaking alongside planar lattice pattern selection.

== Discrete-map codimension-one and codimension-two normal forms <sec-map-nf>

Consider a smooth discrete map $x |-> G (x, alpha)$ on $RR^n$ with fixed point $G (x_0, alpha_0) = x_0$ (or period-$k$ cycle $G^((k)) (x_0, alpha_0) = x_0$) and iterate Jacobian $A = D_x G^((k)) (x_0, alpha_0)$ (with $k = 1$ for fixed points). Along a one-parameter branch, fold (`LP_map`) and flip (`PD_map`) bifurcations are detected by $det (A - I) = 0$ and $det (A + I) = 0$, while Neimark--Sacker (`NS_map`) crossings are monitored by the product of $|mu|^2 - 1$ over complex-conjugate multiplier pairs in the upper half-plane (avoiding both real neutral saddles $mu_1 mu_2 = 1$ and reciprocal complex quadruples such as $plus.minus 2 i, plus.minus i / 2$ that vanish in the full bialternate determinant $det (A dot.o A - I)$ off the unit circle).

#theorem[
  At a fixed point $G (x_0, alpha_0) = x_0$ with biorthogonal critical eigenpair $chevron.l p, q chevron.r = 1$:
  1. At a simple fold ($A q = q$, $A^T p = p$), the one-dimensional center-manifold reduction $xi |-> xi + a xi^2 + c_"cusp" xi^3 + O (xi^4)$ has coefficients
  $ a = frac(1, 2) chevron.l p, B (q, q) chevron.r, wide c_"cusp" = frac(1, 6) chevron.l p, C (q, q, q) + 3 B (q, h_2) chevron.r, $ <eq-map-fold>
  where $(A - I) h_2 = -B (q, q) + 2 a q$ with $chevron.l p, h_2 chevron.r = 0$.
  2. At a simple flip ($A q = -q$, $A^T p = -p$), the reduced map $xi |-> -xi + b xi^3 + O (xi^4)$ has exact cubic coefficient
  $ b = frac(1, 6) chevron.l p, C (q, q, q) + 3 B (q, (I - A)^(-1) B (q, q)) chevron.r. $ <eq-map-flip>
  A positive value $b > 0$ yields a supercritical period-two orbit (as in the logistic map $x_(n + 1) = alpha x_n (1 - x_n)$ at $alpha = 3$, $x = 2 / 3$, where $b = 9 > 0$ under $q = 1, p = 1$); a negative value $b < 0$ yields a subcritical period-two orbit.
  3. At a nonresonant Neimark--Sacker point ($A q = e^(i theta) q$, $A^T p = e^(-i theta) p$, $e^(i k theta) eq.not 1$ for $k = 1, 2, 3, 4$), the complex normal form $z |-> e^(i theta) z + c_1 z^2 macron(z) + O (|z|^4)$ has exact first Lyapunov coefficient $d = op("Re") (e^(-i theta) c_1)$ given by
  $
    d &= frac(1, 2) op("Re") ( e^(-i theta) chevron.l p, C (q, q, macron(q)) + 2 B (q, (I - A)^(-1) B (q, macron(q))) \
    &quad + B (macron(q), (e^(2 i theta) I - A)^(-1) B (q, q)) chevron.r ).
  $ <eq-map-ns>
] <thm-map-nf>

#proof[
  *Step 1 (Center-manifold functional invariance).* Write the center manifold as $x = x_0 + H (xi)$ and the reduced map as $xi |-> f (xi)$. Invariance requires $G (x_0 + H (xi), alpha_0) = x_0 + H (f (xi))$ identically in powers of $xi$.

  *Step 2 (Fold and cusp).* Substitute $H (xi) = xi q + (1 / 2) xi^2 h_2 + (1 / 6) xi^3 h_3 + O (xi^4)$ and $f (xi) = xi + a xi^2 + c_"cusp" xi^3 + O (xi^4)$. Equating coefficients of $xi^2 / 2$ yields $A h_2 + B (q, q) = h_2 + 2 a q$, so $(A - I) h_2 = 2 a q - B (q, q)$. Pairing with $p$ ($p^T (A - I) = 0$, $p^T q = 1$) proves $a = (1 / 2) p^T B (q, q)$. When $a = 0$, equating coefficients of $xi^3 / 6$ yields $(A - I) h_3 + C (q, q, q) + 3 B (q, h_2) = 6 c_"cusp" q$; pairing with $p$ yields $c_"cusp"$ in @eq-map-fold.

  *Step 3 (Flip).* Substitute $H (xi) = xi q + (1 / 2) xi^2 h_2 + (1 / 6) xi^3 h_3 + O (xi^4)$ and $f (xi) = -xi + b xi^3 + O (xi^4)$. Because $(-xi)^2 = +xi^2$, equating coefficients of $xi^2 / 2$ produces $A h_2 + B (q, q) = h_2$, so $(I - A) h_2 = B (q, q)$ (invertible because $+1$ is not an eigenvalue of $A$). Equating coefficients of $xi^3 / 6$ produces $A h_3 + 3 B (q, h_2) + C (q, q, q) = -h_3 + 6 b q$, i.e., $(A + I) h_3 + 3 B (q, h_2) + C (q, q, q) = 6 b q$. Pairing with $p$ ($p^T (A + I) = 0$) proves @eq-map-flip. Evaluating @eq-map-flip on the logistic map $G (x, 3) = 3 x (1 - x)$ at $x_0 = 2 / 3$ with $A = -1$, $B (1, 1) = -6$, $C = 0$, and $(1 - A)^(-1) = 1 / 2$ yields $b = (1 / 6) dot 3 (-6) (-3) = 9 > 0$, matching the second iterate $G (G (2 / 3 + xi)) - (2 / 3 + xi) = -18 xi^3 + O (xi^4) = -2 b xi^3 + O (xi^4)$.

  *Step 4 (Neimark--Sacker).* Substituting $H (z, macron(z)) = z q + macron(z) macron(q) + (1 / 2) h_(2 0) z^2 + h_(1 1) z macron(z) + (1 / 2) overline(h_(2 0)) macron(z)^2 + (1 / 2) h_(2 1) z^2 macron(z) + dots.c$ and $z |-> e^(i theta) z + c_1 z^2 macron(z) + O (|z|^4)$ gives $(e^(2 i theta) I - A) h_(2 0) = B (q, q)$ and $(I - A) h_(1 1) = B (q, macron(q))$ at quadratic order (both invertible by the nonresonance assumption). At order $z^2 macron(z) / 2$, projecting $(e^(i theta) I - A) h_(2 1) + 2 c_1 q = C (q, q, macron(q)) + 2 B (q, h_(1 1)) + B (macron(q), h_(2 0))$ onto $p$ gives $2 c_1$ and $d = op("Re") (e^(-i theta) c_1)$, proving @eq-map-ns.
]

At strong resonances (`R1` at $theta = 0$, `R2` at $theta = pi$, `R3` at $theta = 2 pi / 3$, `R4` at $theta = pi / 2$), `map_resonance_normal_form` computes the exact resonant coefficients of @Kuznetsov2005a and @Kuznetsov2023a, Section 9.5; in particular, for the `1:4` map $z |-> i z + c z^2 macron(z) + d macron(z)^3 + O (|z|^4)$ (whose fourth-iterate approximating flow has coefficients $c_1 = -4 i c$ and $b_1 = -4 i d$), the complex Arnol'd parameter $A = -i c / |d| = c_1 / |b_1|$ (together with the detuning phase in the complex unfolding plane) governs the existence of period-four Arnol'd tongues versus invariant closed curves.

== Equivariant branching and Swift--Hohenberg homoclinic snaking <sec-equivariant>

When a discretized partial differential equation $F (u, alpha) = 0$ commutes with a symmetry group $Gamma$ ($F (gamma u, alpha) = gamma F (u, alpha)$ for every $gamma in Gamma$), critical kernels $V = ker (F_u (u_0, alpha_0))$ supported on a critical Fourier star are generically multi-dimensional ($dim V = 2$ for a single wavenumber pair under $O (2)$ on a periodic interval, $dim V = 4$ on a square-lattice critical star under $D_4$, and $dim V = 6$ on a hexagonal-lattice critical star under $D_6$). The fundamental selection principle is the Equivariant Branching Lemma of @Golubitsky1988, Theorem XIII.3.3, p. 83.

#theorem[
  Let $F : RR^n times RR -> RR^n$ be smooth and $Gamma$-equivariant with $F (0, lambda) = 0$ and $V = ker (D_u F (0, 0))$. Let $Sigma subset.eq Gamma$ be an isotropy subgroup whose fixed-point subspace $op("Fix") (Sigma) = {u in RR^n : gamma u = u "for all" gamma in Sigma}$ intersects the kernel in a one-dimensional line:
  $ dim (V inter op("Fix") (Sigma)) = 1, wide V inter op("Fix") (Sigma) = op("span") {v_0}. $ <eq-axial-cond>
  If the eigenvalue crossing condition $chevron.l psi_0, D_u D_lambda F (0, 0) v_0 chevron.r eq.not 0$ holds (where $psi_0 in ker (D_u F (0, 0)^T) inter op("Fix") (Sigma)$ satisfies $chevron.l psi_0, v_0 chevron.r = 1$), then a unique smooth branch of solutions $u (s) = s v_0 + O (s^2) in op("Fix") (Sigma)$ bifurcates from $(0, 0)$ with isotropy at least $Sigma$.
] <thm-ebl>

#proof[
  *Step 1 (Invariance of the fixed-point subspace).* For every $u in op("Fix") (Sigma)$ and every $gamma in Sigma$, equivariance gives $gamma F (u, lambda) = F (gamma u, lambda) = F (u, lambda)$, so $F (u, lambda) in op("Fix") (Sigma)$. Hence $F$ restricts to a smooth map $tilde(F) : op("Fix") (Sigma) times RR -> op("Fix") (Sigma)$.

  *Step 2 (Simple zero eigenvalue of the restriction).* Because $V inter op("Fix") (Sigma) = op("span") {v_0}$ is one-dimensional and $chevron.l psi_0, v_0 chevron.r = 1 eq.not 0$ (so $v_0 in.not op("range") (D_u tilde(F) (0, 0))$), zero is an algebraically simple eigenvalue of the restricted Jacobian $D_u tilde(F) (0, 0)$. Because $chevron.l psi_0, D_u D_lambda tilde(F) (0, 0) v_0 chevron.r eq.not 0$, the transversality hypothesis of the Crandall--Rabinowitz simple-eigenvalue bifurcation theorem (@Crandall1971, Theorem 1.7, p. 325) holds on $op("Fix") (Sigma)$.

  *Step 3 (Existence of the symmetry-preserving branch).* Applying the Crandall--Rabinowitz theorem to $tilde(F)$ yields a unique smooth nontrivial curve $(u (s), lambda (s))$ in $op("Fix") (Sigma) times RR$ passing through $(0, 0)$ with $u (s) = s v_0 + O (s^2)$. Because every point along the branch lies in $op("Fix") (Sigma)$, its isotropy subgroup contains $Sigma$.
]

To separate coexisting pattern branches (such as rolls versus transcritical hexagons $H^+$ and $H^-$ on a $D_6$ hexagonal lattice) and to compute emerging branch tangents automatically in general dimension, `algebraic_bifurcation_equations` constructs the truncated quadratic and cubic reduced bifurcation equations on $V = op("span") {phi_1, dots, phi_d}$ (@Uecker2014, Section 2.2) with biorthogonal adjoint basis ${psi_1, dots, psi_d}$ ($chevron.l psi_i, phi_j chevron.r = delta_(i j)$) and Taylor-jet projected tensors $m_(i j) = chevron.l psi_i, F_(u lambda) phi_j chevron.r$, $q_(i j k) = chevron.l psi_i, B (phi_j, phi_k) chevron.r$, and $c_(i j k l) = chevron.l psi_i, C (phi_j, phi_k, phi_l) chevron.r$:
$
  lambda sum_(j = 1)^d m_(i j) x_j + frac(1, 2) sum_(j, k = 1)^d q_(i j k) x_j x_k + frac(1, 6) sum_(j, k, l = 1)^d c_(i j k l) x_j x_k x_l & \
  quad + O (lambda^2 norm(x) + |lambda| norm(x)^2 + norm(x)^4) &= 0, wide i = 1, dots, d.
$ <eq-abe>
On the one-dimensional Swift--Hohenberg partial differential equation, `continue_snaking_1d` traces the intertwined localized branches across multiple folds inside the pinning window and detects symmetry-breaking pitchfork bifurcations that spawn asymmetric connecting rungs: for the cubic--quintic equation $0 = r u - (1 + partial_x^2)^2 u + b_3 u^3 - u^5$ (@Burke2007), $L_0$ and $L_pi$ are even and odd reflection-symmetric localized states, whereas for the quadratic--cubic equation $0 = r u - (1 + partial_x^2)^2 u + nu u^2 - u^3$ (@Swift1977; @Burke2006), $L_0$ and $L_pi$ are crest-centered and trough-centered even localized states. @fig-maps_snaking shows both benchmarks of this chapter: the Hénon period-doubling bifurcation and the localized periodic-domain $L_0$ states widening pair-by-pair along the one-dimensional snaking ladder (with pulses centered on the periodic boundary $x = 0 equiv L$).

#drawing("maps_snaking", placement: none, caption: [Left: Hénon map $(x, y) |-> (a - x^2 + b y, x)$ fixed-point and period-two branches bifurcating at the exact flip threshold $a = 3 (1 - b)^2 / 4$ for $b = 0.2$. Right: one-dimensional cubic--quintic Swift--Hohenberg localized states along the $L_0$ branch (centered at the periodic boundary $x = 0$) widening pair-by-pair as continuation climbs the homoclinic snaking ladder.]) <fig-maps_snaking>
