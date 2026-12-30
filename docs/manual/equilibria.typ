// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)

= Equilibria, bordered systems and Lyapunov--Schmidt reduction <equilibria>

One-parameter path following traces regular curves of equilibria $f (u, alpha) = 0$ until the state Jacobian $A = f_u (u, alpha)$ drops rank or sends a complex-conjugate eigenvalue pair across the imaginary axis. Tracing the resulting fold, Andronov--Hopf, or branch-point locus directly in two parameters without inflating the system dimension requires minimally augmented defining equations whose derivatives can be evaluated cleanly in arbitrary precision. When the kernel is one-dimensional, recursive bordered Lyapunov--Schmidt reduction extracts exact Taylor coefficients of the scalar reduced equation and classifies the contact-equivalence singularity automatically. This chapter keeps the first promise of @overview by proving the bordered fold identity, the spectrum of the bialternate Hopf test matrix, the squared-operator Hopf regularity across Bogdanov--Takens points, and the fourth-order Lyapunov--Schmidt reduction formulas.

== Minimally augmented fold defining system <sec-min-aug-fold>

Consider a smooth autonomous system $u' = f (u, alpha)$ with state $u in RR^n$ and parameter vector $alpha in RR^m$ ($m gt.eq.slant 2$). Classical extended fold systems solve $f (u, alpha) = 0$, $f_u (u, alpha) q = 0$, and $v^T q = 1$, doubling the state dimension from $n$ to $2 n$. Following the minimally augmented construction of @Govaerts2000, Chapter 3, pp. 49--70, and @Govaerts1997, one appends only a single scalar defining function $g (u, alpha) = 0$ determined by a bordered linear system whose coefficient matrix stays nonsingular even when $f_u$ has rank $n - 1$.

#definition[
  Let $A = f_u (u, alpha) in RR^(n times n)$ and choose bordering vectors $v, w in RR^n$ such that the $(n + 1) times (n + 1)$ bordered matrix
  $ M (u, alpha) = mat(A, w; v^T, 0) $ <eq-fold-border>
  is nonsingular. The minimally augmented fold defining function $g (u, alpha) in RR$ and associated right and left vectors $q, p in RR^n$ are defined uniquely by the primal and adjoint bordered equations
  $ mat(A, w; v^T, 0) vec(q, g) = vec(0, 1), wide mat(A^T, v; w^T, 0) vec(p, g^*) = vec(0, 1). $ <eq-fold-primal-adjoint>
] <def-min-aug-fold>

For any smooth matrix family, the scalar $g$ detects exact rank deficiency of $A$ and admits a closed-form directional derivative that avoids differentiating $q$ or $p$.

#theorem[
  Assume that the bordered matrix $M (u, alpha)$ in @eq-fold-border is nonsingular at $(u, alpha)$. Then the following three assertions hold:
  1. The primal and adjoint scalars coincide identically: $g = g^*$.
  2. The matrix $A = f_u (u, alpha)$ is singular if and only if $g (u, alpha) = 0$, in which case $q$ spans $ker (A)$ and $p$ spans $ker (A^T)$ with $v^T q = 1$ and $w^T p = 1$.
  3. Along any smooth direction $z = (delta u, delta alpha)$ in state and parameter space, the directional derivative $g_z = D_z g (u, alpha)$ satisfies the exact adjoint formula
  $ g_z = - p^T A_z q, $ <eq-fold-adjoint-deriv>
  where $A_z = D_z f_u (u, alpha)$ is the directional derivative of the state Jacobian.
] <thm-bordered-fold>

#proof[
  The argument proceeds in three algebraic steps: comparing the two bordered linear systems through a bilinear pairing, examining the rank condition when $g$ vanishes, and differentiating the primal system implicitly while annihilating the vector derivative with the adjoint vector $p$.

  *Step 1 (Equality of primal and adjoint scalars).* Writing out the block rows of @eq-fold-primal-adjoint gives
  $ A q + g w = 0, wide v^T q = 1, wide A^T p + g^* v = 0, wide w^T p = 1. $ <eq-fold-block-rows>
  Taking the Euclidean inner product of the first equation with $p$ yields
  $ 0 = p^T (A q + g w) = (A^T p)^T q + g (p^T w). $
  Substituting $A^T p = -g^* v$ and $p^T w = w^T p = 1$ into this identity gives
  $ 0 = -g^* (v^T q) + g dot 1 = -g^* dot 1 + g = g - g^*, $
  which proves $g = g^*$.

  *Step 2 (Equivalence with singularity).* If $g = 0$, then @eq-fold-block-rows reduces to $A q = 0$ with $v^T q = 1$ and $A^T p = 0$ with $w^T p = 1$. Because $v^T q = 1 eq.not 0$, the vector $q$ is nonzero and lies in $ker (A)$, so $A$ is singular. Furthermore, if $ker (A)$ had dimension at least two, then there would exist a nonzero vector $tilde(q) in ker (A)$ satisfying $v^T tilde(q) = 0$; this would make $(tilde(q), 0)^T$ a nontrivial null vector of $M (u, alpha)$, contradicting the nonsingularity of $M (u, alpha)$. Hence $dim ker (A) = 1$, spanned by $q$, and similarly $dim ker (A^T) = 1$, spanned by $p$. Conversely, suppose $A$ is singular and pick a nonzero vector $tilde(p) in ker (A^T)$. Pairing the first equation of @eq-fold-block-rows with $tilde(p)$ yields
  $ 0 = tilde(p)^T A q + g (tilde(p)^T w) = g (tilde(p)^T w). $
  Notice that $tilde(p)^T w$ cannot vanish: if $tilde(p)^T w = 0$ together with $A^T tilde(p) = 0$, then $(tilde(p), 0)^T$ would lie in $ker (M^T)$, contradicting nonsingularity of $M$. Dividing by the nonzero scalar $tilde(p)^T w$ forces $g = 0$.

  *Step 3 (Exact adjoint derivative).* Because $M (u, alpha)$ is nonsingular and $f$ is smooth, the solution pair $(q, g)$ is differentiable along any direction $z$. Differentiating the first two equations of @eq-fold-block-rows with respect to $z$ while holding the bordering vectors $v$ and $w$ fixed produces
  $ A q_z + A_z q + g_z w = 0, wide v^T q_z = 0. $
  Taking the inner product of the first differentiated equation with $p$ yields
  $ p^T A q_z + p^T A_z q + g_z (p^T w) = 0. $
  Using $p^T A = (A^T p)^T = -g^* v^T = -g v^T$, together with $v^T q_z = 0$ and $p^T w = 1$, the first term vanishes identically:
  $ p^T A q_z = -g (v^T q_z) = 0. $
  The remaining terms read $p^T A_z q + g_z = 0$, establishing $g_z = -p^T A_z q$.
]

In `WaveBifurcations`, the directional Jacobian derivative $A_z q$ is never approximated by finite differences: for state perturbations $delta u$ it equals the exact Taylor-jet bilinear form $B (q, delta u)$ (`multilinear_B`), and for parameter perturbations $delta alpha_j$ it equals the exact mixed jet `mixed_df_du_dalpha`. Whenever the bordering condition degrades along a two-parameter curve, `continue_fold` refreshes $(v, w)$ cleanly to approximate right and left singular vectors between continuation steps, keeping $M (u, alpha)$ uniformly well conditioned as proved in @Govaerts2000, Section 3.3, pp. 55--60.

== Bialternate products and squared-operator Hopf continuation <sec-hopf-bordered>

Locating an Andronov--Hopf bifurcation requires detecting a purely imaginary eigenvalue pair $plus.minus i omega$ ($omega > 0$) without mistaking it for a real neutral saddle $plus.minus sigma$ ($sigma > 0$). For small and moderate systems, the bialternate matrix product of @Govaerts2000, Section 4.4.4, pp. 82--85, and @Kuznetsov2023a, Section 10.2.2, captures every pairwise eigenvalue sum simultaneously.

#definition[
  For two $n times n$ matrices $A$ and $B$ with $n gt.eq.slant 2$, let $m = n (n - 1) / 2$ and order the index pairs $(i, j)$ with $2 lt.eq.slant i lt.eq.slant n$ and $1 lt.eq.slant j lt.eq.slant i - 1$ lexicographically. The bialternate product $A dot.o B in RR^(m times m)$ has entries
  $ (A dot.o B)_((i, j), (r, s)) = frac(1, 2) ( A_(i r) B_(j s) - A_(i s) B_(j r) + B_(i r) A_(j s) - B_(i s) A_(j r) ). $ <eq-bialternate>
  In particular, the Hopf test matrix is $2 A dot.o I$, and the discrete-map Neimark--Sacker test matrix is $A dot.o A$.
] <def-bialternate>

#theorem[
  Let $A in CC^(n times n)$ have eigenvalues $lambda_1, dots, lambda_n$ counted with algebraic multiplicity. Then:
  1. The eigenvalues of $2 A dot.o I$ are the $n (n - 1) / 2$ pairwise sums $lambda_i + lambda_j$ ($1 lt.eq.slant j < i lt.eq.slant n$).
  2. The eigenvalues of $A dot.o A$ are the $n (n - 1) / 2$ pairwise products $lambda_i lambda_j$ ($1 lt.eq.slant j < i lt.eq.slant n$).
] <thm-bialternate-spectrum>

#proof[
  The proof reduces $A$ to upper-triangular Schur form and identifies $2 A dot.o I$ and $A dot.o A$ with the induced actions of $A$ on the second exterior power $Lambda^2 CC^n$.

  *Step 1 (Exterior-power representation).* Let $e_1, dots, e_n$ be the canonical basis of $CC^n$. The wedge vectors $e_i and e_j$ ($1 lt.eq.slant j < i lt.eq.slant n$) form a basis of the $m$-dimensional alternating tensor space $Lambda^2 CC^n$. For any $x, y in CC^n$, expanding $(A x) and (B y) + (B x) and (A y)$ in this basis yields, for each basis element $e_r and e_s$ ($r > s$),
  $ (A e_r) and (B e_s) + (B e_r) and (A e_s) = sum_(i > j) ( A_(i r) B_(j s) - A_(i s) B_(j r) + B_(i r) A_(j s) - B_(i s) A_(j r) ) (e_i and e_j). $
  Dividing by two matches @eq-bialternate entry by entry. Therefore $2 A dot.o I$ is the matrix of the linear derivation $cal(D)_A (x and y) = (A x) and y + x and (A y)$ on $Lambda^2 CC^n$, while $A dot.o A$ is the matrix of the exterior square $Lambda^2 A (x and y) = (A x) and (A y)$.

  *Step 2 (Similarity invariance and Schur triangularization).* If $A = Q T Q^(-1)$ is an invertible similarity transformation (in particular, the unitary Schur factorization $A = Q T Q^H$ with upper-triangular $T$ whose diagonal entries are $lambda_1, dots, lambda_n$), then the induced invertible operator $Lambda^2 Q$ on $Lambda^2 CC^n$ conjugates both operators:
  $ (Lambda^2 Q)^(-1) cal(D)_A (Lambda^2 Q) = cal(D)_T, wide (Lambda^2 Q)^(-1) (Lambda^2 A) (Lambda^2 Q) = Lambda^2 T. $
  Consequently, $2 A dot.o I$ is similar to $2 T dot.o I$ and $A dot.o A$ is similar to $T dot.o T$.

  *Step 3 (Triangular diagonal entries).* Because $T$ is upper triangular ($T_(i r) = 0$ whenever $i > r$), examining @eq-bialternate for $T$ when $(i, j)$ exceeds $(r, s)$ lexicographically shows two cases. If $i > r$, then $i > r > s$, so both $T_(i r) = 0$ and $T_(i s) = 0$, making every term zero. If $i = r$ and $j > s$, then $T_(j s) = 0$, while $i = r > s$ implies $T_(i s) = 0$ and $j < i = r$ still allows $T_(j r)$ only multiplied by $T_(i s) = 0$; hence every entry strictly below the diagonal vanishes. On the diagonal $(i, j) = (r, s)$ with $i > j$, we have $T_(i j) = 0$, leaving
  $ (2 T dot.o I)_((i, j), (i, j)) = T_(i i) + T_(j j) = lambda_i + lambda_j, wide (T dot.o T)_((i, j), (i, j)) = T_(i i) T_(j j) = lambda_i lambda_j. $
  Because the eigenvalues of an upper-triangular matrix are its diagonal entries, the theorem follows.
]

Although $det (2 A dot.o I) = 0$ detects Hopf points cleanly, a real neutral saddle with eigenvalues $+sigma$ and $-sigma$ also satisfies $lambda_1 + lambda_2 = 0$. Therefore `detect_equilibrium_bifurcations` inspects the critical eigenvalues at every sign change of $det (2 A dot.o I)$ and distinguishes genuine Andronov--Hopf points ($omega > 0$) from `:neutral_saddle` crossings. For large partial-differential-equation Jacobians where forming an $n (n - 1) / 2$ matrix is impractical, `hopf_test_function` switches automatically for $n > 25$ to a shift-invert Krylov--Schur monitor (@Stewart2002a) returning the minimum absolute Ritz pair sum, while `detect_equilibrium_bifurcations` tracks matched leading eigenvalues at every continuation step.

For two-parameter Hopf continuation, representing the imaginary pair through the real squared operator $A^2 + kappa I$ with $kappa = omega^2$ (following @GRIEWANK1983 and @Govaerts2000, Section 4.4.5, pp. 86--95) avoids complex arithmetic and remains smooth right through Bogdanov--Takens points ($kappa -> 0^+$).

#theorem[
  Let $A in RR^(n times n)$ have a simple complex-conjugate eigenvalue pair $plus.minus i omega$ with $omega > 0$, or a non-semisimple double zero eigenvalue (Jordan block of size two) at $kappa = 0$. Then the real matrix $A^2 + kappa I$ has a two-dimensional kernel at $kappa = omega^2 gt.eq.slant 0$. Choosing two-column bordering matrices $V, W in RR^(n times 2)$ so that the $(n + 2) times (n + 2)$ matrix
  $ M_H (u, alpha, kappa) = mat(A^2 + kappa I, W; V^T, 0) $ <eq-hopf-squared-border>
  is nonsingular, the $2 times 2$ matrix $G (u, alpha, kappa)$ solving $M_H mat(Q; G) = mat(0; I_2)$ satisfies $G = 0$ at the Hopf or Bogdanov--Takens point, and its directional derivative along any direction $z$ obeys the exact adjoint identity
  $ G_z = - P^T (A^2 + kappa I)_z Q, $ <eq-hopf-squared-deriv>
  where $M_H^T mat(P; G^T) = mat(0; I_2)$. Choosing $d in {(1, 0), (0, 1), (1, plus.minus 1)}$ to maximize the sine of the angle between $v = Q d$ and $A v$, namely $sqrt(1 - (v^T A v)^2 / (norm(v)_2^2 norm(A v)_2^2))$ (avoiding trace degeneracies that can occur at generic Bogdanov--Takens points for special border choices), closes $(u, alpha_1, alpha_2, kappa)$ with the two smooth scalar defining equations $G d = 0$ whose regularity across $kappa = 0$ follows from the transversality of the Bogdanov--Takens unfolding (@Govaerts2000, pp. 86--95).
] <thm-hopf-squared>

#proof[
  *Step 1 (Two-dimensional kernel across $kappa gt.eq.slant 0$).* When $A q = i omega q$ with $q = x + i y$ ($x, y in RR^n$ linearly independent), applying $A$ twice yields $A x = -omega y$, $A y = omega x$, so $A^2 x = -omega^2 x$ and $A^2 y = -omega^2 y$. Hence $op("span") {x, y} subset.eq ker (A^2 + omega^2 I)$, and simplicity of $plus.minus i omega$ ensures $dim ker (A^2 + omega^2 I) = 2$. At a Bogdanov--Takens point where $A q_0 = 0$ and $A q_1 = q_0$ with no further Jordan chain, we have $A^2 q_0 = 0$ and $A^2 q_1 = A q_0 = 0$, so $ker (A^2) = op("span") {q_0, q_1}$ is again two-dimensional, ensuring that $M_H$ stays nonsingular across $kappa = 0$.

  *Step 2 (Block adjoint derivative).* Writing the block equations of the primal and transposed systems gives
  $ (A^2 + kappa I) Q + W G = 0, wide V^T Q = I_2, wide (A^2 + kappa I)^T P + V G^* = 0, wide W^T P = I_2. $
  Multiplying the first equation on the left by $P^T$ gives $0 = ((A^2 + kappa I)^T P)^T Q + (P^T W) G = -(G^*)^T (V^T Q) + G$, so $G^* = G^T$. Differentiating the primal block equations along $z$ with fixed $V$ and $W$ yields
  $ (A^2 + kappa I) Q_z + (A^2 + kappa I)_z Q + W G_z = 0, wide V^T Q_z = 0. $
  Multiplying on the left by $P^T$ gives $P^T (A^2 + kappa I) Q_z = -G (V^T Q_z) = 0$ and $P^T W G_z = G_z$, establishing $G_z = -P^T (A^2 + kappa I)_z Q$. Moreover, $(A^2 + kappa I)_z = A A_z + A_z A + kappa_z I$ is evaluated exactly from $A$ and Taylor-jet derivatives $A_z$.
]

== Numerical Lyapunov--Schmidt reduction and singularity classification <sec-lyapunov-schmidt>

At a steady-state singularity $f (u_0, lambda_0) = 0$ where $A = f_u (u_0, lambda_0)$ has a simple zero eigenvalue ($ker (A) = op("span") {q}$, $ker (A^T) = op("span") {p}$, $p^T q = 1$), the classical Lyapunov--Schmidt procedure of @Golubitsky1985, Chapter I, Section 3, pp. 25--38, splits the domain and codomain as $RR^n = op("span") {q} plus.o cal(M)$ and $RR^n = op("span") {q} plus.o cal(R)$ (with $cal(M) = cal(R) = op("range") (A) = ker (p^T) = {y : p^T y = 0}$ and skew projector $Q_R = I - q p^T$ onto $cal(R)$ along $op("span") {q}$, which satisfies $Q_R^2 = Q_R$ identically because $p^T q = 1$). Decomposing $u - u_0 = x q + w (x, lambda)$ with $p^T w = 0$ solves the complementary equation $Q_R f (u_0 + x q + w (x, lambda), lambda_0 + lambda) = 0$ uniquely by the implicit function theorem and substitutes $w (x, lambda)$ into the scalar reduced bifurcation equation
$ g (x, lambda) = p^T f (u_0 + x q + w (x, lambda), lambda_0 + lambda) = 0. $ <eq-ls-reduced>

#theorem[
  Under the normalization $p^T q = 1$, $A q = 0$, $A^T p = 0$, let $w_(i j) = (partial^(i + j) w) / (partial x^i partial lambda^j) (0, 0)$ satisfy $p^T w_(i j) = 0$ and define the linear operator inverse on $cal(R)$ via the nonsingular bordered system
  $ mat(A, q; p^T, 0) vec(w, s) = vec(-r, 0) wide <==> wide A w = -Q_R r, quad p^T w = 0, quad s = -p^T r. $ <eq-ls-bordered>
  Then the low-order derivatives of @eq-ls-reduced at $(0, 0)$ are given explicitly by
  $ g_x = 0, wide g_lambda = p^T f_lambda, wide g_(x x) = p^T B (q, q), $ <eq-ls-order2a>
  $ g_(x lambda) = p^T (f_(u lambda) q + B (q, w_(0 1))), wide g_(lambda lambda) = p^T (f_(lambda lambda) + 2 f_(u lambda) w_(0 1) + B (w_(0 1), w_(0 1))), $ <eq-ls-order2b>
  $ g_(x x x) = p^T (C (q, q, q) + 3 B (q, w_(2 0))), $ <eq-ls-order3a>
  $ g_(x x lambda) = p^T (f_(u u lambda) (q, q) + C (q, q, w_(0 1)) + 2 B (q, w_(1 1)) + B (w_(2 0), w_(0 1)) + f_(u lambda) w_(2 0)), $ <eq-ls-order3b>
  $ g_(x x x x) = p^T (D (q, q, q, q) + 6 C (q, q, w_(2 0)) + 3 B (w_(2 0), w_(2 0)) + 4 B (q, w_(3 0))), $ <eq-ls-order4>
  where the complementary Taylor vectors solve the bordered systems @eq-ls-bordered with right-hand sides
  $
    r_(0 1) &= f_lambda, wide r_(2 0) = B (q, q), \
    r_(1 1) &= f_(u lambda) q + B (q, w_(0 1)), wide r_(3 0) = C (q, q, q) + 3 B (q, w_(2 0)).
  $ <eq-ls-rhs>
  Moreover, when $g_x = g_lambda = 0$, $g_(x x) eq.not 0$, and the Hessian $H_g = mat(g_(x x), g_(x lambda); g_(x lambda), g_(lambda lambda))$ has rank one with null direction $v = (v_x, v_lambda)^T$, evaluating the exact univariate Taylor jet of $g (t v_x, t v_lambda)$ yields the third directional derivative $g_(v v v) = D^3 g (0, 0)[v, v, v]$ required by Table 2.3 of @Golubitsky1985, pp. 196--198, to separate the asymmetric cusp ($g_(v v v) eq.not 0$, codimension two) from higher-order quartic degeneracies (when $g_(x x) = 0$ or $H_g$ is nonsingular, `lyapunov_schmidt` stores zero in `g_vvv`).
] <thm-lyapunov-schmidt>

#proof[
  *Step 1 (Bordered equivalence).* Taking the inner product of the top row $A w + s q = -r$ of @eq-ls-bordered with $p$ and using $p^T A = 0$ together with $p^T q = 1$ gives $s = -p^T r$ directly, independent of $norm(p)_2$ and even when $A$ is non-normal. Substituting $s = -p^T r$ back yields $A w = -(r - (p^T r) q) = -Q_R r$, while the bottom row enforces $p^T w = 0$. Because $ker (A) = op("span") {q}$ and $p^T q = 1$, the matrix $mat(A, q; p^T, 0)$ is nonsingular by @thm-bordered-fold.

  *Step 2 (Implicit differentiation of the complementary equation).* Let $Phi (x, lambda) = f (u_0 + x q + w (x, lambda), lambda_0 + lambda)$. At $(0, 0)$, $w_(0 0) = 0$ and $u_x = q + w_(1 0)$. Differentiating $Q_R Phi = 0$ with respect to $x$ yields $Q_R A (q + w_(1 0)) = A w_(1 0) = 0$ with $p^T w_(1 0) = 0$, forcing $w_(1 0) = 0$ and $g_x = p^T A q = 0$. Differentiating with respect to $lambda$ gives $Q_R (A w_(0 1) + f_lambda) = 0$, which is @eq-ls-bordered with $r_(0 1) = f_lambda$, and projecting onto $p$ gives $g_lambda = p^T f_lambda$.

  *Step 3 (Second through fourth derivatives).* Applying Faà di Bruno's chain rule to $Phi (x, lambda)$ using $u_x = q$, $u_lambda = w_(0 1)$, $u_(x x) = w_(2 0)$, $u_(x lambda) = w_(1 1)$, $u_(x x x) = w_(3 0)$ gives:
  $ Phi_(x x) = A w_(2 0) + B (q, q), $
  $ Phi_(x lambda) = A w_(1 1) + f_(u lambda) q + B (q, w_(0 1)), $
  $ Phi_(lambda lambda) = A w_(0 2) + f_(lambda lambda) + 2 f_(u lambda) w_(0 1) + B (w_(0 1), w_(0 1)), $
  $ Phi_(x x x) = A w_(3 0) + 3 B (q, w_(2 0)) + C (q, q, q), $
  $ Phi_(x x lambda) = A w_(2 1) + f_(u u lambda) (q, q) + C (q, q, w_(0 1)) + 2 B (q, w_(1 1)) + B (w_(2 0), w_(0 1)) + f_(u lambda) w_(2 0), $
  $ Phi_(x x x x) = A w_(4 0) + 4 B (q, w_(3 0)) + 3 B (w_(2 0), w_(2 0)) + 6 C (q, q, w_(2 0)) + D (q, q, q, q). $
  Because $p^T A = 0$, projecting each identity onto $p$ eliminates the highest unknown $w_(i j)$ immediately and produces @eq-ls-order2a through @eq-ls-order4, while the differentiated complementary equations $Q_R Phi_(x x) = 0$, $Q_R Phi_(x lambda) = 0$, and $Q_R Phi_(x x x) = 0$ yield the bordered equations @eq-ls-rhs for $w_(2 0)$, $w_(1 1)$, and $w_(3 0)$.

  *Step 4 (Hessian kernel directional derivative).* For the directional third derivative along $v = (v_x, v_lambda)^T in ker (H_g)$, expanding $g (t v_x, t v_lambda)$ gives
  $ g_(v v v) = v_x^3 g_(x x x) + 3 v_x^2 v_lambda g_(x x lambda) + 3 v_x v_lambda^2 g_(x lambda lambda) + v_lambda^3 g_(lambda lambda lambda), $
  where $g_(x lambda lambda)$ and $g_(lambda lambda lambda)$ are obtained from the identical third-order chain rule with $w_(0 2)$ solved from $r_(0 2) = f_(lambda lambda) + 2 f_(u lambda) w_(0 1) + B (w_(0 1), w_(0 1))$. According to Table 2.3 of @Golubitsky1985, pp. 196--198, a germ with $g_x = g_lambda = det (H_g) = 0$ and $g_(x x) eq.not 0$ is contact-equivalent to the asymmetric cusp $x^2 + lambda^3$ if and only if $g_(v v v) eq.not 0$.
]

From the computed derivatives of @thm-lyapunov-schmidt, `classify_singularity` applies the contact-equivalence recognition criteria of @Golubitsky1985, Tables 2.1 and 2.3, pp. 196--198: a nondegenerate fold (`codim 0`) has $g_lambda eq.not 0, g_(x x) eq.not 0$; hysteresis (`codim 1`, $x^3 + lambda$) has $g_lambda eq.not 0, g_(x x) = 0, g_(x x x) eq.not 0$; quartic fold (`codim 2`, $x^4 plus.minus lambda$) has $g_lambda eq.not 0, g_(x x) = g_(x x x) = 0, g_(x x x x) eq.not 0$; when $g_lambda = 0$ and $g_(x x) eq.not 0$, the Hessian determinant $Delta = g_(x x) g_(lambda lambda) - g_(x lambda)^2$ separates transcritical ($Delta < 0$, `codim 1`), isola center ($Delta > 0$, `codim 1`), and asymmetric cusp ($Delta = 0, g_(v v v) eq.not 0$, `codim 2`); when $g_lambda = g_(x x) = 0$, $g_(x lambda) eq.not 0, g_(x x x) eq.not 0$ gives supercritical or subcritical pitchfork (`codim 2`), while $g_(x lambda) = 0, g_(x x x) eq.not 0, g_(lambda lambda) eq.not 0$ gives winged cusp (`codim 3`, $x^3 + lambda^2$).

@fig-equilibria_diagram illustrates minimally augmented two-parameter continuation on two canonical benchmarks: tracing the exact semicubical cusp fold curve $alpha_1 + alpha_2 u - u^3 = 0$ through `CP`, and continuing the squared Hopf operator $f_u^2 + kappa I$ on the Bogdanov--Takens unfolding $dot(u)_1 = u_2$, $dot(u)_2 = alpha_1 + alpha_2 u_1 + u_1^2 - u_1 u_2$ smoothly across $kappa = 0$ from genuine Hopf points into real neutral saddles.

#drawing("equilibria_diagram", caption: [Left: exact semicubical cusp fold curve traced through the cusp (`CP`) at $(alpha_1, alpha_2) = (0, 0)$ by minimally augmented continuation. Right: squared Hopf frequency $kappa = omega^2$ passing smoothly through zero at a Bogdanov--Takens point from genuine Hopf crossings ($kappa > 0$) into real neutral saddles ($kappa < 0$).]) <fig-equilibria_diagram>
