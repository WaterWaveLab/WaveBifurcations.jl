// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)

= Exact Taylor-jet differentiation and Kuznetsov normal forms <normal-forms>

Every codimension-one and codimension-two bifurcation of an equilibrium is governed locally on its center manifold by a low-dimensional polynomial normal form whose leading scalar coefficients decide supercriticality, stability of emerging limit cycles, and the local geometry of secondary bifurcation curves. Computing those coefficients accurately in $RR^n$ without transforming the full vector field into Jordan form requires evaluating symmetric multilinear derivatives up to fifth order. This chapter keeps the second promise of @overview by proving exact dyadic signed-polarization formulas over univariate Taylor jets, proving real-split complex-conjugate identities that keep all callbacks real-valued, and deriving the dimension-independent projection formulas of @Kuznetsov1999b, @Kuznetsov2023a, and @Bosschaert2024.

== Exact dyadic polarization over univariate Taylor jets <sec-polarization>

Let $f : RR^n -> RR^n$ be smooth of class $C^k$ near $u in RR^n$, and let $M_k (v_1, dots, v_k) = D^k f (u)[v_1, dots, v_k]$ denote its symmetric $k$-linear directional derivative. Evaluating $f$ once on the univariate truncated Taylor-series vector $u + epsilon s$ of degree $k$ (`WaveContinuation.ContinuationJet`, implementing the elementary series recurrences of @Hairer1993a, pp. 47--49) returns the exact diagonal form
$ g_k (s) := k! [epsilon^k] f (u + epsilon s) = M_k (s, s, dots, s) $ <eq-jet-diagonal>
to full floating-point precision in `Float32`, `Float64`, `Double64`, and `BigFloat`, with zero step-size truncation error. Recovering $M_k (v_1, dots, v_k)$ for arbitrary distinct directions $v_1, dots, v_k in RR^n$ relies on signed dyadic polarization.

#theorem[
  For any integer $k gt.eq.slant 2$ and any vectors $v_1, dots, v_k in RR^n$, the symmetric $k$-linear derivative $M_k (v_1, dots, v_k)$ is recovered identically from $2^(k - 1)$ univariate Taylor-jet evaluations of @eq-jet-diagonal by
  $ M_k (v_1, dots, v_k) = frac(1, 2^(k - 1) k!) sum_(s_2, dots, s_k in {plus.minus 1}) (s_2 dots.c s_k) g_k (v_1 + sum_(j = 2)^k s_j v_j). $ <eq-dyadic-polarization>
  For repeated arguments of degree three, the identity simplifies further to three evaluations:
  $ M_3 (a, a, b) = frac(1, 6) ( g_3 (a + b) - g_3 (a - b) - 2 g_3 (b) ). $ <eq-polar-c-aab>
] <thm-dyadic-polarization>

#proof[
  *Step 1 (Multinomial expansion of the signed sum).* Set $s_1 = 1$. By the $k$-linearity and full symmetry of $M_k$, expanding $g_k (sum_(j = 1)^k s_j v_j)$ produces a sum over all nonnegative integer multi-indices $e = (e_1, dots, e_k)$ with $e_1 + dots.c + e_k = k$:
  $ g_k (sum_(j = 1)^k s_j v_j) = sum_(|e| = k) frac(k!, e_1! dots.c e_k!) ( product_(j = 1)^k s_j^(e_j) ) M_k (v_1^(e_1), dots, v_k^(e_k)), $
  where $v_j^(e_j)$ denotes $v_j$ repeated $e_j$ times. Multiplying by $s_2 dots.c s_k$ and summing independently over each $s_j in {-1, +1}$ for $j = 2, dots, k$ factors the scalar weight of each multi-index $e$ as
  $ W (e) = product_(j = 2)^k ( sum_(s_j in {-1, +1}) s_j^(e_j + 1) ) = product_(j = 2)^k ( 1 + (-1)^(e_j + 1) ). $

  *Step 2 (Isolation of the multilinear term).* The factor $1 + (-1)^(e_j + 1)$ vanishes whenever $e_j$ is even and equals $2$ whenever $e_j$ is odd. Therefore $W (e)$ is nonzero if and only if every exponent $e_2, dots, e_k$ is an odd positive integer, which implies $e_j gt.eq.slant 1$ for each $j = 2, dots, k$. Because $e_1 gt.eq.slant 0$ and $e_1 + e_2 + dots.c + e_k = k$, the sum $e_2 + dots.c + e_k$ lies between $k - 1$ and $k$. If any $e_j$ ($j gt.eq.slant 2$) were at least $3$, then $e_2 + dots.c + e_k gt.eq.slant (k - 2) + 3 = k + 1 > k$, which is impossible. Consequently, the unique surviving multi-index is $e = (1, 1, dots, 1)$, for which $e_1! dots.c e_k! = 1$ and $W (1, dots, 1) = 2^(k - 1)$. Dividing by $2^(k - 1) k!$ yields @eq-dyadic-polarization identically.

  *Step 3 (Three-call reduction for $M_3 (a, a, b)$).* Expanding $g_3 (a plus.minus b)$ by symmetry of $M_3$ gives
  $ g_3 (a + b) = M_3 (a, a, a) + 3 M_3 (a, a, b) + 3 M_3 (a, b, b) + M_3 (b, b, b), $
  $ g_3 (a - b) = M_3 (a, a, a) - 3 M_3 (a, a, b) + 3 M_3 (a, b, b) - M_3 (b, b, b). $
  Subtracting the second equation from the first cancels $M_3 (a, a, a)$ and $3 M_3 (a, b, b)$, leaving $6 M_3 (a, a, b) + 2 M_3 (b, b, b)$. Subtracting $2 g_3 (b) = 2 M_3 (b, b, b)$ and dividing by $6$ proves @eq-polar-c-aab.
]

To keep user vector fields strictly real-valued even when computing complex Hopf and Bautin coefficients on a complex eigenvector $q = x + i y$ ($x, y in RR^n$), `WaveBifurcations` expands all complex-conjugate combinations analytically into real symmetric forms.

#proposition[
  Let $q = x + i y in CC^n$ with $x, y in RR^n$, and let $B, C, D, E$ be the complex-multilinear extensions of the real symmetric derivatives $D^2 f, D^3 f, D^4 f, D^5 f$ at $u in RR^n$. Then the following five exact real-split identities hold:
  $ B (q, macron(q)) = B (x, x) + B (y, y), wide B (q, q) = (B (x, x) - B (y, y)) + 2 i B (x, y), $ <eq-complex-split-B>
  $ C (q, q, macron(q)) = (C (x, x, x) + C (x, y, y)) + i (C (x, x, y) + C (y, y, y)), $ <eq-complex-split-C>
  $ D (q, q, q, macron(q)) = (D (x^4) - D (y^4)) + 2 i (D (x^3, y) + D (x, y^3)), $ <eq-complex-split-D>
  $
    E (q, q, q, macron(q), macron(q)) &= (E (x^5) + 2 E (x^3, y^2) + E (x, y^4)) \
    &quad + i (E (x^4, y) + 2 E (x^2, y^3) + E (y^5)),
  $ <eq-complex-split-E>
  where $D (x^3, y)$ abbreviates $D (x, x, x, y)$ and analogously for $E$.
] <prop-complex-split>

#proof[
  Because each multilinear form $M_k$ is symmetric and complex-multilinear, the coefficients of $M_k (x^(p), y^(k - p))$ in $M_k (q^r, macron(q)^(k - r))$ coincide exactly with the coefficients of $X^p Y^(k - p)$ in the commutative polynomial product $(X + i Y)^r (X - i Y)^(k - r)$. Computing each polynomial product directly yields:
  1. The quadratic products $(X + i Y)(X - i Y) = X^2 + Y^2$ and $(X + i Y)^2 = (X^2 - Y^2) + 2 i X Y$ give @eq-complex-split-B.
  2. The cubic product $(X + i Y)^2 (X - i Y) = (X + i Y)(X^2 + Y^2) = (X^3 + X Y^2) + i (X^2 Y + Y^3)$ gives @eq-complex-split-C.
  3. The quartic product $(X + i Y)^3 (X - i Y) = (X + i Y)^2 (X^2 + Y^2) = ((X^2 - Y^2) + 2 i X Y)(X^2 + Y^2) = (X^4 - Y^4) + 2 i (X^3 Y + X Y^3)$ gives @eq-complex-split-D.
  4. The quintic product $(X + i Y)^3 (X - i Y)^2 = (X + i Y)(X^2 + Y^2)^2 = (X + i Y)(X^4 + 2 X^2 Y^2 + Y^4) = (X^5 + 2 X^3 Y^2 + X Y^4) + i (X^4 Y + 2 X^2 Y^3 + Y^5)$ gives @eq-complex-split-E.
  Replacing each monomial $X^p Y^(k - p)$ by $M_k (x^p, y^(k - p))$ completes the proof.
]

== First and second Lyapunov coefficients (`H` and `GH`) <sec-hopf-bautin>

At an Andronov--Hopf equilibrium $f (u_0, alpha_0) = 0$ where $A = f_u (u_0, alpha_0)$ has a simple imaginary pair $plus.minus i omega_0$ ($omega_0 > 0$) and no other eigenvalues on the imaginary axis, fix the Hermitian inner product $chevron.l u, v chevron.r = macron(u)^T v$ (linear in the second argument, matching Julia's `LinearAlgebra.dot`) and normalize the critical right and left eigenvectors by
$ A q = i omega_0 q, wide A^T p = - i omega_0 p, wide chevron.l p, q chevron.r = 1. $ <eq-hopf-biorth>
Notice that because $A$ is real, $A^T p = -i omega_0 p$ implies $macron(p)^T A = i omega_0 macron(p)^T$, so $chevron.l p, A v chevron.r = i omega_0 chevron.l p, v chevron.r$ for every $v in CC^n$.

#theorem[
  Under @eq-hopf-biorth, restricting $u' = f (u, alpha_0)$ to its two-dimensional center manifold $u = u_0 + z q + macron(z) macron(q) + sum_(2 lt.eq.slant j + k lt.eq.slant 5) (1 / (j! k!)) h_(j k) z^j macron(z)^k$ puts the reduced complex amplitude equation into Poincaré normal form
  $ dot(z) = i omega_0 z + c_1 z |z|^2 + c_2 z |z|^4 + O (|z|^6), $ <eq-hopf-poincare>
  where the first and second Lyapunov coefficients $ell_1 = op("Re") (c_1) / omega_0$ and $ell_2 = op("Re") (c_2) / omega_0$ are given by the exact projection formulas of @Kuznetsov1999b and @Kuznetsov2023a, Sections 5.4 and 8.3:
  $ c_1 = frac(1, 2) chevron.l p, C (q, q, macron(q)) + 2 B (q, h_(1 1)) + B (macron(q), h_(2 0)) chevron.r, $ <eq-c1-formula>
  with quadratic center-manifold vectors solving the nonsingular linear systems
  $ (2 i omega_0 I - A) h_(2 0) = B (q, q), wide -A h_(1 1) = B (q, macron(q)). $ <eq-h20-h11>
  When $op("Re") (c_1) = 0$ (a Bautin or generalized Hopf point `GH`), let $h_(3 0)$, $h_(2 1)$, $h_(3 1)$, $h_(2 2)$ solve the homological equations
  $ (3 i omega_0 I - A) h_(3 0) = C (q, q, q) + 3 B (q, h_(2 0)), $ <eq-h30>
  $ mat(i omega_0 I - A, q; macron(p)^T, 0) vec(h_(2 1), 2 c_1) = vec(C (q, q, macron(q)) + B (macron(q), h_(2 0)) + 2 B (q, h_(1 1)), 0), $ <eq-h21>
  $
    (2 i omega_0 I - A) h_(3 1) &= D (q, q, q, macron(q)) + 3 C (q, q, h_(1 1)) + 3 C (q, macron(q), h_(2 0)) \
    &quad + 3 B (h_(2 0), h_(1 1)) + B (macron(q), h_(3 0)) + 3 B (q, h_(2 1)) - 6 c_1 h_(2 0),
  $ <eq-h31>
  $
    -A h_(2 2) &= D (q, q, macron(q), macron(q)) + 4 C (q, macron(q), h_(1 1)) + C (macron(q), macron(q), h_(2 0)) + C (q, q, overline(h_(2 0))) \
    &quad + 2 B (h_(1 1), h_(1 1)) + 2 B (q, overline(h_(2 1))) + 2 B (macron(q), h_(2 1)) + B (h_(2 0), overline(h_(2 0))) - 4 (c_1 + overline(c_1)) h_(1 1).
  $ <eq-h22>
  Then the resonant quintic coefficient $c_2 = G_(3 2) / 12$ is given by
  $
    G_(3 2) &= chevron.l p, E (q, q, q, macron(q), macron(q)) + D (q, q, q, overline(h_(2 0))) + 3 D (q, macron(q), macron(q), h_(2 0)) + 6 D (q, q, macron(q), h_(1 1)) \
    &quad + C (macron(q), macron(q), h_(3 0)) + 3 C (q, q, overline(h_(2 1))) + 6 C (q, macron(q), h_(2 1)) + 3 C (q, h_(2 0), overline(h_(2 0))) \
    &quad + 6 C (q, h_(1 1), h_(1 1)) + 6 C (macron(q), h_(2 0), h_(1 1)) + B (overline(h_(2 0)), h_(3 0)) + 3 B (h_(2 0), overline(h_(2 1))) \
    &quad + 6 B (h_(1 1), h_(2 1)) + 3 B (q, h_(2 2)) + 2 B (macron(q), h_(3 1)) chevron.r,
  $ <eq-G32>
  and $ell_2 = op("Re") (G_(3 2)) / (12 omega_0)$ (note that when $op("Re") (c_1) = 0$, $c_1 + overline(c_1) = 0$ identically in @eq-h22).
] <thm-hopf-bautin>

#proof[
  *Step 1 (Homological matching of the center-manifold invariance equation).* Let $H (z, macron(z)) = sum_(j + k gt.eq.slant 2) (1 / (j! k!)) h_(j k) z^j macron(z)^k$ with $h_(k j) = overline(h_(j k))$. Substituting $u = u_0 + z q + macron(z) macron(q) + H (z, macron(z))$ into $dot(u) = f (u, alpha_0)$ and using @eq-hopf-poincare yields the invariance identity
  $
    &(i omega_0 z + c_1 z^2 macron(z) + c_2 z^3 macron(z)^2) (q + H_z) \
    &quad + (-i omega_0 macron(z) + overline(c_1) z macron(z)^2 + overline(c_2) z^2 macron(z)^3) (macron(q) + H_(macron(z))) \
    &quad = A (z q + macron(z) macron(q) + H) + sum_(r = 2)^5 frac(1, r!) M_r (z q + macron(z) macron(q) + H)^r + O (|z|^6).
  $
  Because $A q = i omega_0 q$ and $A macron(q) = -i omega_0 macron(q)$, the linear terms cancel identically.

  *Step 2 (Quadratic terms $z^2$ and $z macron(z)$).* Equating coefficients of $z^2 / 2!$ and $z macron(z)$ gives $2 i omega_0 h_(2 0) = A h_(2 0) + B (q, q)$ and $0 = A h_(1 1) + B (q, macron(q))$. Because $0$ and $2 i omega_0$ do not lie in the spectrum of $A$, both matrices $-A$ and $2 i omega_0 I - A$ are invertible, giving @eq-h20-h11 uniquely.

  *Step 3 (Cubic terms $z^3$ and $z^2 macron(z)$).* Collecting the coefficient of $z^3 / 3!$ produces $3 i omega_0 h_(3 0) = A h_(3 0) + C (q, q, q) + 3 B (q, h_(2 0))$, which is @eq-h30 (invertible because $3 i omega_0$ is not an eigenvalue of $A$). Collecting the resonant coefficient of $z^2 macron(z) / (2! 1!)$ yields
  $ i omega_0 h_(2 1) + 2 c_1 q = A h_(2 1) + C (q, q, macron(q)) + B (macron(q), h_(2 0)) + 2 B (q, h_(1 1)). $
  Pairing with $p$ under $chevron.l p, (i omega_0 I - A) h_(2 1) chevron.r = 0$ and $chevron.l p, q chevron.r = 1$ isolates $2 c_1 = chevron.l p, C (q, q, macron(q)) + B (macron(q), h_(2 0)) + 2 B (q, h_(1 1)) chevron.r$, which proves @eq-c1-formula. Imposing the gauge condition $chevron.l p, h_(2 1) chevron.r = 0$ then determines $(h_(2 1), 2 c_1)$ uniquely from the nonsingular bordered system @eq-h21.

  *Step 4 (Quartic terms $z^3 macron(z)$ and $z^2 macron(z)^2$).* Collecting the coefficients of $z^3 macron(z) / (3! 1!)$ and $z^2 macron(z)^2 / (2! 2!)$ brings the $c_1$-induced left-hand-side terms $6 c_1 h_(2 0)$ (from $c_1 z^2 macron(z) dot (z h_(2 0))$) and $4 (c_1 + overline(c_1)) h_(1 1)$ (from $c_1 z^2 macron(z) dot (macron(z) h_(1 1)) + overline(c_1) z macron(z)^2 dot (z h_(1 1))$), matching @eq-h31 and @eq-h22. Both $2 i omega_0 I - A$ and $-A$ remain nonsingular.

  *Step 5 (Resonant quintic term $z^3 macron(z)^2$).* Collecting the coefficient of $z^3 macron(z)^2 / (3! 2!)$ yields
  $ (i omega_0 I - A) h_(3 2) + 12 c_2 q + (12 c_1 + 6 overline(c_1)) h_(2 1) = R_(3 2), $
  where $R_(3 2)$ is the multilinear sum inside the bracket of @eq-G32. Taking the inner product with $p$ annihilates $(i omega_0 I - A) h_(3 2)$ identically and annihilates $(12 c_1 + 6 overline(c_1)) h_(2 1)$ because $chevron.l p, h_(2 1) chevron.r = 0$. Therefore $12 c_2 = chevron.l p, R_(3 2) chevron.r = G_(3 2)$, proving $ell_2 = op("Re") (G_(3 2)) / (12 omega_0)$.
]

== Cusp, Bogdanov--Takens, Zero--Hopf, and Double--Hopf normal forms <sec-codim2-nf>

The identical exact Taylor-jet projection machinery evaluates every remaining codimension-one and codimension-two equilibrium normal form in @Kuznetsov2023a, Chapters 5, 8, and 10, and @Bosschaert2024, pp. 421--427:

1. *Fold (`LP`) and Cusp (`CP`).* At a simple zero eigenvalue ($A q = 0$, $A^T p = 0$, $p^T q = 1$), the fold coefficient is $a = (1 / 2) p^T B (q, q)$. When $a = 0$, solving the bordered system $mat(A, q; p^T, 0) vec(h_2, 0) = vec(-B (q, q), 0)$ gives the cubic cusp coefficient $c = (1 / 6) p^T (C (q, q, q) + 3 B (q, h_2))$.
2. *Bogdanov--Takens (`BT`) and parameter unfolding.* At a non-semisimple double zero eigenvalue, the biorthogonal Jordan basis obeys $A q_0 = 0$, $A q_1 = q_0$, $A^T p_1 = 0$, $A^T p_0 = p_1$, with $p_0^T q_0 = p_1^T q_1 = 1$ and $p_0^T q_1 = p_1^T q_0 = 0$. Projecting the quadratic center manifold $u = u_0 + w_0 q_0 + w_1 q_1 + (1 / 2) h_(2 0) w_0^2 + h_(1 1) w_0 w_1 + (1 / 2) h_(0 2) w_1^2$ yields $dot(w)_0 = w_1$, $dot(w)_1 = a w_0^2 + b w_0 w_1$ with
  $ a = frac(1, 2) p_1^T B (q_0, q_0), wide b = p_0^T B (q_0, q_0) + p_1^T B (q_0, q_1). $ <eq-bt-ab>
  For two parameters $alpha = (alpha_1, alpha_2)$, solving the exact parameter-dependent homological equations of @Bosschaert2024, pp. 421--427, using `evaluate_param_jacobian`, `mixed_df_du_dalpha`, `mixed_d2f_du2_dalpha`, and `mixed_d2f_dalpha2` yields all four first- and second-order unfolding vectors $K_(1 0), K_(0 1), K_(0 2), K_(1 1)$ (of which $K_(1 0), K_(0 1), K_(0 2)$ enter the third-order Bogdanov--Takens homoclinic predictor in @cycles, while $beta_1 beta_2 K_(1 1) = O (epsilon^6)$ enters at higher order).
3. *Zero--Hopf (`ZH`) and Double--Hopf (`HH`).* At a Zero--Hopf point ($A q_0 = 0$, $A q_1 = i omega_0 q_1$, $chevron.l p_0, q_0 chevron.r = chevron.l p_1, q_1 chevron.r = 1$), exact Taylor-jet evaluation produces the Poincaré normal-form coefficients $G_(2 0 0) = (1 / 2) p_0^T B (q_0, q_0)$, $G_(0 1 1) = p_0^T B (q_1, overline(q_1))$, and $H_(1 1 0) = chevron.l p_1, B (q_0, q_1) chevron.r$ (stored in `ZeroHopfNormalForm` as `g200`, `g011`, `g110`), giving the sign $s = op("sgn") (G_(2 0 0) G_(0 1 1))$, the Gavrilov--Guckenheimer ratio $theta = op("Re") (H_(1 1 0)) / G_(2 0 0)$, and the cubic coefficient $e = E (0)$. At a nonresonant Double--Hopf point ($A q_1 = i omega_1 q_1$, $A q_2 = i omega_2 q_2$), solving the six quadratic center-manifold systems for $h_(2 0 0 0), h_(1 1 0 0), h_(0 0 2 0), h_(0 0 1 1), h_(1 0 1 0), h_(1 0 0 1)$ gives the exact cubic interaction matrix $p_(i j)$ and ratios $theta, delta$ separating the simple ($p_(1 1) p_(2 2) > 0$) and difficult ($p_(1 1) p_(2 2) < 0$) cases.

#remark[
  *Verified erratum in @Kuznetsov2023a, Theorem 8.6 (p. 372) and Example 8.4 (p. 417).* In Chapter 8 of the published fourth edition, Eq. (8.65) on p. 368 sets $G_(2 0 0) (0) = (1 / 2) g_(2 0 0) (0)$ and $H_(1 1 0) (0) = h_(1 1 0) (0)$, Lemma 8.10 on p. 370 sets $B (0) = G_(2 0 0) (0)$ and $op("Re") D (0) = op("Re") H_(1 1 0) (0)$, and Eq. (8.78) on p. 371 defines $theta (0) = op("Re") D (0) / B (0) = op("Re") H_(1 1 0) (0) / G_(2 0 0) (0) = 2 op("Re") h_(1 1 0) (0) / g_(2 0 0) (0)$. Theorem 8.6 on p. 372 omits the factor of $2$ by printing $theta (0) = op("Re") h_(1 1 0) (0) / g_(2 0 0) (0)$, and Example 8.4 (Lorenz-84) on p. 417 carries that extra division by $2$ into $theta (0) = op("Re") H_(1 1 0) (0) / (2 G_(2 0 0)) = -126065 / 62051$ instead of the true exact ratio $op("Re") H_(1 1 0) (0) / G_(2 0 0) = -252130 / 62051$. High-precision `BigFloat` evaluation of `zero_hopf_normal_form` on the Lorenz-84 equilibrium reproduces $-252130 / 62051$ to seventy-seven digits.
] <rem-kuznetsov-zh-erratum>

@fig-bautin_precision contrasts fifth-order finite-difference cancellation in `Float64` (stalling at #number("bautinL2FdBestErr")) against exact dyadic polarized Taylor jets across all four floating-point types on the irrational coupled three-dimensional Bautin benchmark ($ell_2 = -1 / sqrt(2)$, reproducing exact 256-bit `BigFloat` precision) and Bazykin's Bogdanov--Takens unfolding $K_(0 2) = (64 / 343, 60 / 343)$.

#drawing("bautin_precision", placement: none, caption: [Left: relative error of the $O (h^2)$ seven-point central fifth-order finite difference on $E (e_1, e_1, e_1, e_1, e_1)$ in `Float64` versus exact polarized Taylor-jet automatic differentiation. Right: monotonic absolute error in irrational Bautin $ell_2 = -1 / sqrt(2)$ and Bazykin Bogdanov--Takens unfolding $K_(0 2) = (64 / 343, 60 / 343)$ across `Float32`, `Float64`, `Double64`, and `BigFloat` (exact machine-zero differences plotted at the $10^(-77)$ floor).]) <fig-bautin_precision>
