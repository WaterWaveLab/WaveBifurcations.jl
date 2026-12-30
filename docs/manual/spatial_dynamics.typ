// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)

= Reversible spatial dynamics and Wilton ripples <spatial-dynamics>

Steady travelling water waves obey differential equations in the horizontal coordinate $x$ whose physical reflection invariance $x |-> -x$ induces a linear reversing involution $R$ on phase space satisfying $R^2 = I$ and $R F (u, mu) = - F (R u, mu)$. Viewing $x$ as the evolution variable, an idea introduced by @Kirchgassner1982 and developed systematically for capillary--gravity water waves by @Iooss1992, @Dias1993, @Dias2003a, and @Haragus2011, turns solitary waves into homoclinic orbits to the trivial equilibrium and periodic waves into spatial limit cycles. This chapter keeps the third promise of @overview by deriving the reversible $0^(2+)$, $0^(2-)$, $(i k_0)^2$ Hamiltonian--Hopf, and $0^2 (i k_0)$ center-manifold reductions, proving the exact focusing threshold of the fourth-order Kawahara--Swift--Hohenberg equation, and deriving the $O (2)$-equivariant capillary--gravity Wilton ripple resonance across finite and deep water.

== Reversible $0^(2+)$ and $0^(2-)$ bifurcations <sec-rev-02>

Let $u_x = F (u, mu)$ be reversible under $R$ ($R^2 = I$) with $F (0, mu) = 0$ and linear operator $L = D_u F (0, 0)$ satisfying $R L = - L R$. At a reversible double-zero bifurcation, $0$ is an algebraically double, geometrically simple eigenvalue with Jordan chain
$ L zeta_0 = 0, wide L zeta_1 = zeta_0, $ <eq-rev02-jordan>
and no other eigenvalues on the imaginary axis. Because $R L = -L R$, applying $R$ to $L zeta_0 = 0$ yields $L (R zeta_0) = 0$, so $R zeta_0 = sigma zeta_0$ with $sigma in {+1, -1}$. The case $sigma = +1$ is the $0^(2+)$ bifurcation (governing classical Korteweg--de Vries solitary waves of @Korteweg1895 in water of finite depth at depth Bond number $B_d = sigma / (rho g d^2) > 1 / 3$ and Froude number $F = 1$); the case $sigma = -1$ is the $0^(2-)$ bifurcation.

#theorem[
  Consider a reversible system $u_x = F (u, mu)$ with $L zeta_0 = 0$, $L zeta_1 = zeta_0$, $R zeta_0 = sigma zeta_0$, and $R zeta_1 = -sigma zeta_1$ ($sigma in {+1, -1}$), together with the biorthogonal dual basis $L^T eta_1 = 0$, $L^T eta_0 = eta_1$ satisfying $chevron.l eta_i, zeta_j chevron.r = delta_(i j)$. Expanding the two-dimensional reversible center manifold in ordinary monomials $u = A zeta_0 + B zeta_1 + A^2 h_(2 0) + A B h_(1 1) + B^2 h_(0 2) + mu A h_(1 0 1) + dots.c$ with $R Phi (A, B, mu) = Phi (sigma A, -sigma B, mu)$ puts the reduced spatial dynamics into the normal form (@Haragus2011, Section 4.1, Exercises 1.12 and 1.14)
  $
    A_x &= B, \
    B_x &= c_1 mu A + c_2 A^2 + d A B + c_3 A^3 + O (|mu|^2 |A| + |mu| |A|^2 + |A|^4 + |B|^2),
  $ <eq-rev02-nf>
  where $d = 0$ identically when $sigma = +1$ and $c_2 = 0$ identically when $sigma = -1$ (for $sigma = -1$, a nonzero reversible drift $d A B$ is permitted). Defining the bordered inverse $w = L^dagger r$ via $mat(L, zeta_1; eta_0^T, 0) vec(w, s) = vec(r, 0)$ (so $L w = r$ whenever $chevron.l eta_1, r chevron.r = 0$, with $chevron.l eta_0, w chevron.r = 0$), the quadratic and linear unfolding coefficients are
  $ c_1 = chevron.l eta_1, F_(u mu) (zeta_0) chevron.r, wide c_2 = frac(1, 2) chevron.l eta_1, B (zeta_0, zeta_0) chevron.r, $ <eq-rev02-c12>
  and solving $h_(2 0)^0 = L^dagger (c_2 zeta_1 - (1 / 2) B (zeta_0, zeta_0))$, $d = chevron.l eta_1, B (zeta_0, zeta_1) - 2 h_(2 0)^0 chevron.r$, $h_(1 1)^0 = L^dagger (2 h_(2 0)^0 + d zeta_1 - B (zeta_0, zeta_1))$, shifting along the free kernel component by $s = chevron.l eta_1, (1 / 2) B (zeta_1, zeta_1) - h_(1 1)^0 chevron.r$ via $h_(2 0) = h_(2 0)^0 + (s / 2) zeta_0$ and $h_(1 1) = h_(1 1)^0 + s zeta_1$ (enforcing the $B^2$ solvability condition for $h_(0 2)$), yields the exact cubic coefficient
  $ c_3 = chevron.l eta_1, frac(1, 6) C (zeta_0, zeta_0, zeta_0) + B (zeta_0, h_(2 0)) - c_2 h_(1 1) chevron.r. $ <eq-rev02-c3>
  Whenever $c_1 mu > 0$ and $c_2 eq.not 0$, the quadratic truncation $A'' = c_1 mu A + c_2 A^2$ admits the exact reversible solitary-wave homoclinic orbit
  $ A (x) = - frac(3 c_1 mu, 2 c_2) op("sech")^2 ( frac(sqrt(c_1 mu), 2) x ), wide B (x) = A'(x). $ <eq-rev02-sech2>
] <thm-rev02>

#proof[
  *Step 1 (Parity constraints from reversibility).* In center coordinates, $R (A zeta_0 + B zeta_1) = (sigma A) zeta_0 + (-sigma B) zeta_1$. Reversibility of the reduced vector field $G (A, B, mu) = (G_1, G_2)$ requires $G_1 (sigma A, -sigma B, mu) = -sigma G_1 (A, B, mu)$ and $G_2 (sigma A, -sigma B, mu) = sigma G_2 (A, B, mu)$. Setting $B = 0$ forces $G_2 (sigma A, 0, mu) = sigma G_2 (A, 0, mu)$, so $c_2 = 0$ when $sigma = -1$, while the cross-term $d A B$ transforms as $d (sigma A) (-sigma B) = -d A B$, forcing $d = 0$ when $sigma = +1$ and permitting $d eq.not 0$ when $sigma = -1$.

  *Step 2 (Homological center-manifold matching).* Substituting $u = A zeta_0 + B zeta_1 + A^2 h_(2 0) + A B h_(1 1) + B^2 h_(0 2) + mu A h_(1 0 1) + dots.c$ into $u_x = F (u, mu)$ and collecting monomials gives:
  - At order $mu A$: $L h_(1 0 1) + F_(u mu) (zeta_0) = c_1 zeta_1$. Pairing with $eta_1$ yields $c_1 = chevron.l eta_1, F_(u mu) (zeta_0) chevron.r$.
  - At order $A^2$: $L h_(2 0) + (1 / 2) B (zeta_0, zeta_0) = c_2 zeta_1$. Pairing with $eta_1$ gives @eq-rev02-c12; the solution $h_(2 0) = h_(2 0)^0 + (s / 2) zeta_0$ retains one free $ker (L)$ scalar $s / 2$.
  - At order $A B$: $2 h_(2 0) + d zeta_1 = L h_(1 1) + B (zeta_0, zeta_1)$. Pairing with $eta_1$ determines $d = chevron.l eta_1, B (zeta_0, zeta_1) - 2 h_(2 0)^0 chevron.r$ (independent of $s$ because $chevron.l eta_1, zeta_0 chevron.r = 0$) and shifts $h_(1 1) = h_(1 1)^0 + s zeta_1$ because $L zeta_1 = zeta_0$.
  - At order $B^2$: $h_(1 1) = L h_(0 2) + (1 / 2) B (zeta_1, zeta_1)$. Solvability against $eta_1$ fixes $s = chevron.l eta_1, (1 / 2) B (zeta_1, zeta_1) - h_(1 1)^0 chevron.r$ uniquely so $h_(0 2)$ exists without requiring $chevron.l eta_1, h_(2 0) chevron.r = 0$.
  - At order $A^3$: differentiating $A B h_(1 1)$ brings $c_2 A^3 h_(1 1)$ to the left-hand side, leaving $L h_(3 0) + (1 / 6) C (zeta_0, zeta_0, zeta_0) + B (zeta_0, h_(2 0)) = c_3 zeta_1 + c_2 h_(1 1)$. Pairing with $eta_1$ establishes @eq-rev02-c3 identically.

  *Step 3 (Exact homoclinic integration of the quadratic truncation).* Multiplying $A'' = c_1 mu A + c_2 A^2$ by $A'$ and integrating with zero decay energy at infinity ($A, A' -> 0$ as $|x| -> oo$) yields $(A')^2 = c_1 mu A^2 + (2 / 3) c_2 A^3$. Substituting $A (x) = alpha op("sech")^2 (beta x)$ gives $(A')^2 = 4 beta^2 A^2 (1 - A / alpha)$. Matching coefficients of $A^2$ and $A^3$ forces $4 beta^2 = c_1 mu$ (so $beta = sqrt(c_1 mu) / 2$) and $-4 beta^2 / alpha = 2 c_2 / 3$ (so $alpha = -3 c_1 mu / (2 c_2)$), verifying @eq-rev02-sech2 identically.
]

== Reversible $(i k_0)^2$ Hamiltonian--Hopf bifurcation <sec-ham-hopf>

In finite-depth capillary--gravity water waves, the critical point $(F, B_d) = (1, 1 / 3)$ is a quadruple-zero ($0^4$) degeneracy because the shifted dispersion residual $(1 + (k d)^2 / 3) tanh (k d) / (k d) - 1 = (k d)^4 / 45 + O ((k d)^6)$ vanishes to fourth order at $k d = 0$. Emanating from this point into $B_d < 1 / 3$ lies the curve of minimum phase speed where two pairs of purely imaginary spatial eigenvalues collide at nonzero $plus.minus i k_0$ ($k_0 > 0$) in a non-semisimple $1:1$ resonance (modeled directly at $P = +2$, $k_0 = 1$ by $u'''' + P u'' + u - nu u^2 + gamma u^3 = 0$ in @Dias2003a, Section 3.4):
$ L zeta_0 = i k_0 zeta_0, wide L zeta_1 = i k_0 zeta_1 + zeta_0, wide R zeta_0 = overline(zeta_0), wide R zeta_1 = - overline(zeta_1). $ <eq-hh-jordan>
Let $eta_0, eta_1 in CC^n$ be the biorthogonal dual basis satisfying $L^T eta_1 = -i k_0 eta_1$, $L^T eta_0 = -i k_0 eta_0 + eta_1$, and $chevron.l eta_i, zeta_j chevron.r = delta_(i j)$ (under the Hermitian pairing $chevron.l u, v chevron.r = macron(u)^T v$). Following @Iooss1993 and @Haragus2011, Section 4.3.3, Theorem 4.3.13, pp. 199--218, the four-dimensional center manifold $u = A zeta_0 + B zeta_1 + macron(A) overline(zeta_0) + macron(B) overline(zeta_1) + Phi (A, B, macron(A), macron(B), mu)$ transforms to the Iooss--Pérouème normal form
$ A_x = i k_0 A + B + i A (p_1 mu + p_2 |A|^2 + p_3 K), $ <eq-hh-nf-A>
$ B_x = i k_0 B + i B (p_1 mu + p_2 |A|^2 + p_3 K) + A (q_1 mu + q_2 |A|^2 + q_3 K), $ <eq-hh-nf-B>
where $K = (i / 2) (A macron(B) - macron(A) B)$ is real and every coefficient $p_1, p_2, p_3, q_1, q_2, q_3$ is real by reversibility. The single sign of $q_2$ decides the existence of small-amplitude symmetric bright envelope solitary waves: when $q_2 < 0$ (focusing), two families of homoclinic wave packets (crest-centered and trough-centered, differing by phase $pi$) bifurcate into the region $q_1 mu > 0$, whereas when $q_2 > 0$ (defocusing), no small bright pulse bifurcates from zero.

#theorem[
  Consider the fourth-order reversible Kawahara--Swift--Hohenberg spatial equation
  $ u'''' + P u'' + u - nu u^2 + gamma u^3 = 0 $ <eq-kawahara-4d>
  written as a first-order system for $U = (u, u', u'', u''')^T$ with reversing involution $R = op("diag") (1, -1, 1, -1)$ and unfolding parameter $P = 2 + mu$. At $mu = 0$, the origin undergoes a reversible $(i k_0)^2$ Hamiltonian--Hopf bifurcation with $k_0 = 1$ (whereas $P = -2$ is the real Belyakov collision $lambda = plus.minus 1$, matching @Dias2003a, Section 3.4). In the canonical basis normalized by $zeta_0 = (1, i, -1, -i)^T$ and $zeta_1 = (0, 1, 2 i, -3)^T$, the exact leading coefficients of @eq-hh-nf-A and @eq-hh-nf-B are
  $ q_1 = -frac(1, 4), wide q_2 = frac(3, 4) gamma - frac(19, 18) nu^2. $ <eq-kawahara-q2>
  In particular, for the quadratic fifth-order Korteweg--de Vries model $(nu, gamma) = (1, 0)$ we obtain $q_2 = -19 / 18 < 0$ (strictly focusing), and for the quadratic--cubic Swift--Hohenberg model $gamma = 1$ the focusing--defocusing transition occurs at the exact critical threshold $nu_c = sqrt(27 / 38)$.
] <thm-kawahara-q2>

#proof[
  *Step 1 (Spectral and Jordan verification).* Substituting $u = e^(lambda x)$ into the linear part $u'''' + P u'' + u = 0$ yields the characteristic equation $lambda^4 + P lambda^2 + 1 = 0$, with roots $lambda^2 = (-P plus.minus sqrt(P^2 - 4)) / 2$. At $P = +2$, $lambda^2 = -1$ is a double root, giving $lambda = plus.minus i$ ($k_0 = 1$). Checking the companion matrix $L$ of $U' = L U + N (U, mu)$ directly on $zeta_0 = (1, i, -1, -i)^T$ and $zeta_1 = (0, 1, 2 i, -3)^T$ gives $L zeta_0 = (i, -1, -i, 1)^T = i zeta_0$ and $L zeta_1 = (1, 2 i, -3, -4 i)^T = i zeta_1 + zeta_0$, with $R zeta_0 = (1, -i, -1, i)^T = overline(zeta_0)$ and $R zeta_1 = (0, -1, 2 i, 3)^T = -overline(zeta_1)$. The unique dual eigenvector $eta_1$ satisfying $L^T eta_1 = -i eta_1$, $chevron.l eta_1, zeta_0 chevron.r = 0$, and $chevron.l eta_1, zeta_1 chevron.r = 1$ has fourth component $eta_(1, 4) = -1 / 4$, pairing directly with the nonlinear scalar forcing $f_4 (u) = -mu u'' + nu u^2 - gamma u^3$.

  *Step 2 (Linear unfolding coefficient $q_1$).* Evaluating the linear parameter perturbation $F_(u mu) (zeta_0) = (0, 0, 0, -zeta_(0, 3))^T = (0, 0, 0, 1)^T$ and pairing with $eta_1$ yields $q_1 = op("Re") (chevron.l eta_1, F_(u mu) (zeta_0) chevron.r) = -1 / 4$. Checking the dispersion relation directly at $P = 2 + mu$ and $lambda = i + delta$ confirms $(i + delta)^4 + (2 + mu)(i + delta)^2 + 1 = -4 delta^2 - mu + O (delta^3) = 0$, so $delta^2 = -mu / 4 + O (delta^3) = q_1 mu + O (delta^3)$. Real splitting into a hyperbolic quartet therefore occurs for $P < 2$ ($mu < 0$, where $q_1 mu > 0$).

  *Step 3 (Exact quadratic center-manifold harmonics and cubic projection $q_2$).* Insert the stationary-envelope expansion $u (x) = u_1 (x) + u_2 (x) + dots.c$ with first-order carrier $u_1 = A e^(i x) + macron(A) e^(-i x)$ and quadratic harmonics $u_2 = Phi_(2 0) A^2 e^(2 i x) + Phi_(1 1) |A|^2 + overline(Phi_(2 0)) macron(A)^2 e^(-2 i x)$ into @eq-kawahara-4d at $P = 2$. At quadratic order, $nu u_1^2$ produces harmonics $e^(2 i x)$ with coefficient $nu A^2$ and $e^0$ with coefficient $2 nu |A|^2$. Applying the linear operator $cal(L) = partial_x^4 + 2 partial_x^2 + 1$ to $e^(i m x)$ multiplies it by $(m^2 - 1)^2$:
  - For $m = 0$: $(0 - 1)^2 = 1$, hence $Phi_(1 1) = 2 nu$.
  - For $m = 2$: $(4 - 1)^2 = 9$, hence $Phi_(2 0) = nu / 9$.
  At cubic order on the resonant harmonic $e^(i x)$, writing $A (x) = tilde(A) (x) e^(i x)$ with slowly varying envelope $tilde(A)$ reduces @eq-hh-nf-A and @eq-hh-nf-B at $mu = 0, K = 0$ to $tilde(A)'' = q_2 tilde(A) |tilde(A)|^2 + O (|tilde(A)|^5)$, while $cal(L) (tilde(A) (x) e^(i x)) = (-4 tilde(A)'' + O (tilde(A)''')) e^(i x)$ balances the nonlinear coefficient of $tilde(A) |tilde(A)|^2 e^(i x)$ coming from $2 nu u_1 u_2 - gamma u_1^3$:
  $ -4 tilde(A)'' = 2 nu (Phi_(1 1) + Phi_(2 0)) tilde(A) |tilde(A)|^2 - 3 gamma tilde(A) |tilde(A)|^2 = ( 2 nu (2 nu + frac(nu, 9)) - 3 gamma ) tilde(A) |tilde(A)|^2 = ( frac(38, 9) nu^2 - 3 gamma ) tilde(A) |tilde(A)|^2. $
  Dividing by $-4$ gives $tilde(A)'' = ( (3 / 4) gamma - (19 / 18) nu^2 ) tilde(A) |tilde(A)|^2$, proving $q_2 = (3 / 4) gamma - (19 / 18) nu^2$ identically. Setting $(nu, gamma) = (1, 0)$ yields $q_2 = -19 / 18$, and setting $gamma = 1$ yields $q_2 = 0 <==> nu^2 = 27 / 38$.
]

Because both `hamiltonian_hopf_normal_form` and `hamiltonian_hopf_envelope_predictor` compute $q_1$ directly from the supplied system Jacobian, the focusing criterion $q_1 mu > 0$ and $q_2 < 0$ holds automatically under any sign convention for the unfolding parameter.

== Reversible $0^2 (i k_0)$ bifurcation (generalized solitary waves) <sec-rev-02-hopf>

When $B_d < 1 / 3$ and $F$ crosses $1$ in finite-depth capillary--gravity flow, a reversible double zero eigenvalue $L zeta_0 = 0, L zeta_1 = zeta_0$ ($R zeta_0 = zeta_0$, $R zeta_1 = -zeta_1$) coexists with a simple purely imaginary pair $L zeta_2 = i k_0 zeta_2$ ($k_0 > 0$, $R zeta_2 = overline(zeta_2)$). Following @Haragus2011, Section 4.3.1, pp. 180--195, projecting onto the four-dimensional center manifold $u = A zeta_0 + B zeta_1 + C zeta_2 + macron(C) overline(zeta_2) + Phi (A, B, C, macron(C), mu)$ yields the coupled normal form
$
  A_x &= B, wide B_x = c_1 mu A + c_2 A^2 + c_3 |C|^2 + O (|mu|^2 |A| + |A|^3 + |A| |C|^2), \
  C_x &= i C (k_0 + d_1 mu + d_2 A + d_3 |C|^2) + O (|C| (|mu|^2 + |A|^2 + |C|^4)),
$ <eq-rev02-hopf-nf>
where $c_1, c_2, c_3, d_1, d_2, d_3 in RR$ are computed from the biorthogonal dual basis $(eta_0, eta_1, eta_2)$ by exact Taylor-jet projections in `reversible_02_hopf_normal_form`. Setting $C = 0$ recovers the $0^(2+)$ Korteweg--de Vries homoclinic core, while nonzero $C$ excites non-decaying capillary ripples of wavenumber $k_0$ at infinity, producing generalized solitary waves (@Iooss1992).

== Capillary--gravity Wilton ripples (`1:2` and `1:m` resonance) <sec-wilton>

In inviscid irrotational capillary--gravity flow over a horizontal bed of depth $d$, linear periodic waves of wavenumber $k$ travel at squared phase speed
$ c^2 (k) = frac(g, k) (1 + tau) tanh (k d), wide c^2 (m k) = frac(g, m k) (1 + m^2 tau) tanh (m k d), $ <eq-cg-dispersion>
where $tau = sigma k^2 / (rho g)$ is the wavenumber Bond number (related to the depth-based Bond number $B_d = sigma / (rho g d^2)$ by $tau = (k d)^2 B_d$). Resonance between the fundamental harmonic $k$ and its $m$-th harmonic $m k$ ($m gt.eq.slant 2$) occurs precisely when $c^2 (k) = c^2 (m k)$ (@Wilton1915; @McGoldrick1970; @Trichtchenko2016; @Langer2024).

#proposition[
  For any integer $m gt.eq.slant 2$ and dimensionless depth $theta = k d > 0$, the exact finite-depth critical wavenumber Bond number returned by `wilton_critical_bond(m; kd = theta)` and satisfying $c^2 (k) = c^2 (m k)$ is
  $ tau_c (m, theta) = frac(m tanh (theta) - tanh (m theta), m (m tanh (m theta) - tanh (theta))). $ <eq-wilton-bond>
  As $theta -> oo$ (deep water), $tau_c (m, theta)$ converges monotonically to the exact deep-water Wilton threshold $tau_c^"deep" (m) = 1 / m$ ($1 / 2$ for $1:2$ ripples and $1 / 3$ for $1:3$ ripples). As $theta -> 0^+$ (shallow water), the depth-based Bond number $B_c (m, theta) = tau_c (m, theta) / theta^2$ converges to $1 / 3$ identically for every $m gt.eq.slant 2$, matching the classical Korteweg--de Vries critical Bond number.
] <prop-wilton-bond>

#proof[
  *Step 1 (Algebraic solution for $tau_c$).* Equating @eq-cg-dispersion at $k$ and $m k$ gives
  $ (1 + tau) tanh (theta) = frac(1, m) (1 + m^2 tau) tanh (m theta). $
  Multiplying by $m$ and collecting terms in $tau$ yields
  $ tau (m^2 tanh (m theta) - m tanh (theta)) = m tanh (theta) - tanh (m theta). $
  Dividing by $m (m tanh (m theta) - tanh (theta))$ (which is strictly positive because $m gt.eq.slant 2$ and $tanh (m theta) > tanh (theta) > 0$) establishes @eq-wilton-bond.

  *Step 2 (Strict monotonicity, deep-water, and shallow-water limits).* Writing $r (theta) = tanh (m theta) / tanh (theta) in (1, m)$ rewrites @eq-wilton-bond as $tau_c (m, theta) = (m - r) / (m (m r - 1))$. Differentiating $ln r (theta)$ gives $(ln r)' = 2 m / sinh (2 m theta) - 2 / sinh (2 theta) < 0$ for every $theta > 0$ because $sinh (x) / x$ is strictly increasing on $(0, oo)$, while $d tau_c / d r = (1 - m^2) / (m (m r - 1)^2) < 0$. By the chain rule, $d tau_c / d theta = (d tau_c / d r) (d r / d theta) > 0$, proving that $tau_c (m, theta)$ increases strictly with $theta$. As $theta -> oo$, $r (theta) -> 1$ exponentially, so $lim_(theta -> oo) tau_c (m, theta) = (m - 1) / (m (m - 1)) = 1 / m$. As $theta -> 0^+$, expanding $tanh (x) = x - x^3 / 3 + O (x^5)$ gives
  $ m tanh (theta) - tanh (m theta) = m (theta - frac(theta^3, 3)) - (m theta - frac(m^3 theta^3, 3)) + O (theta^5) = frac(m (m^2 - 1), 3) theta^3 + O (theta^5), $
  $ m theta^2 (m tanh (m theta) - tanh (theta)) = m theta^2 (m^2 theta - theta + O (theta^3)) = m (m^2 - 1) theta^3 + O (theta^5). $
  Dividing @eq-wilton-bond by $theta^2$ and letting $theta -> 0^+$ cancels $m (m^2 - 1) theta^3$ identically and yields $B_c (m, theta) = tau_c (m, theta) / theta^2 -> 1 / 3$ for every integer $m gt.eq.slant 2$.
]

At $1:2$ resonance, `wilton_ripple_normal_form` computes the exact $O (2)$-equivariant two-mode normal form of @Haragus2011, Section 4.2, pp. 166--180, and @Trichtchenko2016, resolving both coexisting symmetric branches (the elevation-crested and dimpled-crested Wilton ripples) whose second-harmonic amplitudes lock with opposite signs ($a_2 = plus.minus a_1 / 2$ in deep water at leading order). @fig-spatial_wilton summarizes both quantitative benchmarks of this chapter: the exact focusing transition $q_2 (nu)$ of @thm-kawahara-q2 and the finite-depth Wilton critical Bond numbers of @prop-wilton-bond.

#drawing("spatial_wilton", placement: none, caption: [Left: exact cubic Hamiltonian--Hopf focusing coefficient $q_2 (nu) = 3 / 4 - (19 / 18) nu^2$ of the fourth-order Swift--Hohenberg equation computed by polarized Taylor jets across $nu$, crossing zero at $nu_c = sqrt(27 / 38)$ into the shaded focusing wedge. Right: finite-depth Wilton critical wavenumber Bond number $tau_c (m, k d) = sigma k^2 / (rho g)$ for $m = 2, 3, 4$ rising from $(k d)^2 / 3$ in shallow water to the exact deep-water limits $1 / m$.]) <fig-spatial_wilton>
