// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)

= Limit-cycle bifurcations, phase response curves and homoclinic startup <cycles>

Periodic orbits computed by adaptive Gauss--Legendre collocation in `WaveOrbits.jl` lose stability when a nontrivial Floquet multiplier crosses the unit circle at $+1$ (`LPC`, fold of cycles), $-1$ (`PD`, period doubling), or $e^(plus.minus i theta)$ (`NS`, Neimark--Sacker torus bifurcation). Classifying supercriticality, switching onto period-doubled cycles, continuing codimension-one cycle curves in two parameters through all eleven codimension-two organizing centers, computing continuous adjoint Phase Response Curves (`PRC` and `dPRC`), and seeding homoclinic connecting orbits from Bogdanov--Takens points all rest on bordered periodic collocation and exact Taylor-jet multilinear integrals. This chapter keeps the fourth promise of @overview.

== Periodic normalization on Gauss--Legendre collocation meshes <sec-periodic-nf>

Let $u (tau)$ ($tau in [0, 1]$) be a smooth autonomous periodic orbit of period $T > 0$ solving $u'(tau) = T f (u (tau), alpha)$ with $u (0) = u (1)$, discretized on a Gauss--Legendre collocation mesh of $M$ subintervals and degree $m$. Let $A (tau) = f_u (u (tau), alpha)$ denote the periodic variational matrix along the cycle. Following @Witte2013, pp. 722--788, and @Kuznetsov2023a, Section 10.3, pp. 575--600, the periodic critical right eigenfunction $v (tau)$ and biorthogonal adjoint eigenfunction $psi (tau)$ corresponding to a critical multiplier $mu in {+1, -1, e^(i theta)}$ satisfy the coupled linear boundary-value problems
$ v'(tau) - T A (tau) v (tau) = 0, wide v (1) = mu v (0), $ <eq-floquet-right>
$ psi'(tau) + T A (tau)^T psi (tau) = 0, wide psi (1) = macron(mu)^(-1) psi (0), $ <eq-floquet-left>
normalized by the $L^2 ([0, 1])$ pairing $integral_0^1 chevron.l psi (tau), v (tau) chevron.r d tau = 1$.

#theorem[
  Assume that $u (tau)$ is an autonomous periodic orbit at a simple period-doubling (`PD`, $mu = -1$) or nonresonant Neimark--Sacker (`NS`, $mu = e^(i theta)$ with $e^(i k theta) eq.not 1$ for $k = 1, 2, 3, 4$) bifurcation. Let $v (tau) = V (T tau)$ and $psi (tau) = T L (T tau)$ solve @eq-floquet-right and @eq-floquet-left with $integral_0^1 chevron.l psi, v chevron.r d tau = 1$ (corresponding to the physical-time normalization $integral_0^T norm(V (t))_2^2 d t = integral_0^T chevron.l L (t), V (t) chevron.r d t = 1$).
  1. At a period-doubling point ($mu = -1$), let $h_2 (tau)$ be the unique periodic solution ($h_2 (0) = h_2 (1)$) of the bordered linear boundary-value problem
  $
    h'_2 (tau) - T A (tau) h_2 (tau) &= T B (tau)[v (tau), v (tau)] - 2 a T f (u (tau), alpha), \
    integral_0^1 chevron.l Z (tau), h_2 (tau) chevron.r d tau &= 0,
  $ <eq-pd-h2>
  where $Z (tau)$ is the unique periodic unit-multiplier adjoint (the Phase Response Curve proved in @sec-prc, solving @eq-malkin-bvp with $chevron.l Z (tau), f (u (tau), alpha) chevron.r = 1$) and $2 a = integral_0^1 chevron.l Z (tau), B (tau)[v, v] chevron.r d tau$. Then the physical-time cubic period-doubling flow normal-form coefficient is
  $ c_"PD" = frac(1, 6) integral_0^1 chevron.l psi (tau), C (tau)[v, v, v] + 3 B (tau)[v, h_2] - 6 a A (tau) v chevron.r d tau, $ <eq-pd-coeff>
  whose sign distinguishes supercritical ($c_"PD" < 0$) from subcritical ($c_"PD" > 0$) period doubling (on the Poincaré return map, the corresponding cubic coefficient scales as $-T c_"PD"$).
  2. At a Neimark--Sacker point ($mu = e^(i theta)$ with $e^(2 i theta)$ outside the entire Floquet spectrum), pass to the periodic gauge $v (tau) = e^(-i theta tau) V (T tau)$ and $psi (tau) = T e^(-i theta tau) L (T tau)$ solving $v' - T A v + i theta v = 0$ and $psi' + T A^T psi + i theta psi = 0$ with $v (0) = v (1)$, $psi (0) = psi (1)$, and $integral_0^1 chevron.l psi, v chevron.r d tau = 1$. Solve the periodic ($h_(1 1) (1) = h_(1 1) (0)$ with phase constraint $integral_0^1 chevron.l Z (tau), h_(1 1) (tau) chevron.r d tau = 0$) and doubled-angle ($h'_(2 0) - T A h_(2 0) + 2 i theta h_(2 0) = T B[v, v]$) linear collocation problems
  $ h'_(1 1) - T A h_(1 1) = T B[v, macron(v)] - a T f, wide h'_(2 0) - T A h_(2 0) + 2 i theta h_(2 0) = T B[v, v], $ <eq-ns-h>
  with $a = integral_0^1 chevron.l Z (tau), B[v, macron(v)] chevron.r d tau$, yields the physical-time complex normal-form coefficient $c_1$ and first Lyapunov coefficient $d_"NS" = op("Re") (c_1)$:
  $
    c_1 &= frac(1, 2) integral_0^1 chevron.l psi (tau), C[v, v, macron(v)] + 2 B[v, h_(1 1)] + B[macron(v), h_(2 0)] chevron.r d tau \
    &quad - a integral_0^1 chevron.l psi (tau), A (tau) v (tau) chevron.r d tau + frac(i a theta, T).
  $ <eq-ns-coeff>
] <thm-cycle-nf>

#remark[
  *Verified errata in @Kuznetsov2023a, Section 5.6 (Appendix A).* Inspection of the published fourth edition confirms two missing numerical factors in the printed periodic normal-form equations. First, on p. 219, Eq. (A.29) prints the period-doubling coefficient with prefactor $1 / 3$ instead of $1 / 6$, even though the Fredholm solvability integral directly above Eq. (A.29) contains $-6 c v (tau)$ and Eq. (A.23) on p. 217 normalizes $integral_0^(T_0) chevron.l v^* (tau), v (tau) chevron.r d tau = 1$. Second, on p. 221, Eq. (A.40) prints $B (tau; h_(1 1) (tau), v (tau))$ without its factor of $2$, even though the singular $h_(2 1)$ equation directly above Eq. (A.40) on the same page carries $2 B (tau; h_(1 1), v)$. Both corrected factors appear in @eq-pd-coeff and @eq-ns-coeff and are verified quantitatively against analytical limit-cycle normal forms (in addition, the $h_(2 0)$ differential equation on p. 220 above Eq. (A.35) is misnumbered as Eq. (A.43)).
] <rem-kuznetsov-errata>

#proof[
  *Step 1 (Fredholm solvability of periodic linear BVPs).* Define the linear differential operator $cal(L)_mu w = w' - T A w$ acting on smooth functions satisfying $w (1) = mu w (0)$. Integrating by parts on $[0, 1]$ for any smooth $phi$ gives
  $ integral_0^1 chevron.l phi, w' - T A w chevron.r d tau = [ chevron.l phi, w chevron.r ]_0^1 - integral_0^1 chevron.l phi' + T A^T phi, w chevron.r d tau. $
  The boundary term vanishes for all $w$ with $w (1) = mu w (0)$ if and only if $overline(phi (1))^T mu = overline(phi (0))^T$, i.e., $phi (1) = macron(mu)^(-1) phi (0)$. Hence $ker (cal(L)_mu^*)$ is spanned by the adjoint eigenfunction $psi$ solving @eq-floquet-left, and an inhomogeneous problem $cal(L)_mu w = r$ is solvable if and only if $integral_0^1 chevron.l psi, r chevron.r d tau = 0$.

  *Step 2 (Center-manifold expansion in periodic coordinates).* Expand a trajectory near the cycle in terms of the periodic time shift and transverse amplitude $xi$ as $u (tau) + xi v (tau) + (1 / 2) xi^2 h_2 (tau) + (1 / 6) xi^3 h_3 (tau) + dots.c$ with rescaled period $T (1 + s_2 xi^2 + dots.c)$. Substituting into $u' = T (1 + s_2 xi^2 + dots.c) f (u, alpha)$ and matching powers of $xi$ yields:
  - At order $xi$: $cal(L)_(-1) v = 0$, satisfied identically by @eq-floquet-right.
  - At order $xi^2$: because $v (1) = -v (0)$, the quadratic forcing $B[v, v]$ satisfies $B[v (1), v (1)] = B[-v (0), -v (0)] = B[v (0), v (0)]$ and is periodic ($mu = +1$). Fredholm solvability against the unique periodic adjoint $Z (tau)$ of $cal(L)_1$ fixes the period shift $s_2 = -a$ with $2 a = integral_0^1 chevron.l Z, B[v, v] chevron.r d tau$, making @eq-pd-h2 uniquely solvable under the orthogonal gauge $integral_0^1 chevron.l Z, h_2 chevron.r d tau = 0$.
  - At order $xi^3$: the forcing is anti-periodic ($mu = -1$), and the Fredholm solvability projection onto $psi (tau)$ isolates the physical-time double-cover cubic flow coefficient @eq-pd-coeff identically (dividing by $T$ converts from normalized-time phase derivatives back to physical time).

  *Step 3 (Neimark--Sacker extension).* Repeating Step 2 in the periodic gauge with complex center coordinate $z v (tau) + macron(z) overline(v (tau))$ separates quadratic forcing into the periodic $|z|^2$ term $B[v, macron(v)]$ (solved with period shift $-a$ against $Z$ under the phase constraint $integral_0^1 chevron.l Z, h_(1 1) chevron.r d tau = 0$) and the nonresonant $z^2$ term $B[v, v]$ (whose linear operator is invertible whenever $e^(2 i theta)$ lies outside the entire Floquet spectrum). Projecting the resonant $z^2 macron(z)$ equation onto $psi (tau)$ and dividing by $T$ produces @eq-ns-coeff.
]

All eleven codimension-two bifurcations of periodic orbits catalogued in @Witte2013 (`CP_LC`, `GPD`, `CH`, `R1`, `R2`, `R3`, `R4`, `LPPD`, `LPNS`, `PDNS`, `NSNS`) are monitored cleanly along two-parameter `continue_lpc`, `continue_pd`, and `continue_ns` curves via `cycle_codim2_monitors`.

== Continuous adjoint Phase Response Curves (`PRC` and `dPRC`) <sec-prc>

When a small instantaneous perturbation $delta u$ strikes an autonomous limit cycle at normalized phase $tau in [0, 1]$, the asymptotic timing shift $Delta t = chevron.l Z (tau), delta u chevron.r + O (norm(delta u)^2)$ is governed by the periodic Malkin adjoint $Z (tau)$ (@Ermentrout1996; @Govaerts2006; @Dhooge2008).

#theorem[
  Let $u (tau)$ be a smooth autonomous periodic orbit of $u' = T f (u, alpha)$ with period $T > 0$ and algebraically simple unit Floquet multiplier $mu = 1$. Then the periodic adjoint problem
  $ Z'(tau) = - T f_u (u (tau), alpha)^T Z (tau), wide Z (0) = Z (1), wide integral_0^1 chevron.l Z (tau), f (u (tau), alpha) chevron.r d tau = 1 $ <eq-malkin-bvp>
  has a unique smooth solution $Z (tau)$, which satisfies the pointwise conservation identity
  $ chevron.l Z (tau), f (u (tau), alpha) chevron.r = 1 wide "for every" tau in [0, 1]. $ <eq-prc-identity>
  Moreover, the derivative Phase Response Curve (`dPRC`) $Z'(tau)$ obeys $chevron.l Z'(tau), f (u (tau), alpha) chevron.r = - T chevron.l Z (tau), f_u (u (tau), alpha) f (u (tau), alpha) chevron.r$.
] <thm-prc-invariance>

#proof[
  *Step 1 (Pointwise constancy of the pairing).* Differentiating the real scalar $phi (tau) = chevron.l Z (tau), f (u (tau), alpha) chevron.r$ along the periodic orbit using the chain rule and $u'(tau) = T f (u (tau), alpha)$ yields
  $ phi'(tau) = chevron.l Z'(tau), f (u (tau), alpha) chevron.r + chevron.l Z (tau), f_u (u (tau), alpha) u'(tau) chevron.r $
  $ = chevron.l -T f_u (u (tau), alpha)^T Z (tau), f (u (tau), alpha) chevron.r + T chevron.l Z (tau), f_u (u (tau), alpha) f (u (tau), alpha) chevron.r. $
  By the definition of matrix transpose, $chevron.l f_u^T Z, f chevron.r = chevron.l Z, f_u f chevron.r$, so the two terms cancel identically and $phi'(tau) = 0$ on $[0, 1]$.

  *Step 2 (Uniqueness and pointwise unit value).* Because $phi (tau)$ is constant on $[0, 1]$, its integral over $[0, 1]$ equals its value at every point: $phi (tau) = integral_0^1 phi (s) d s = 1$, proving @eq-prc-identity. Simplicity of the unit Floquet multiplier ensures $dim ker (cal(L)_1^*) = 1$, so the integral normalization fixes $Z (tau)$ uniquely. Replacing the normalization constant by $2 pi / T$ yields the angular Phase Response Curve $Z_"ang" (tau) = (2 pi / T) Z (tau)$ giving phase shift $Delta phi = chevron.l Z_"ang" (tau), delta u chevron.r$.
]

Because @eq-prc-identity holds pointwise on the exact solution, `compute_prc` reports `normalization_error = max_tau |⟨Z(tau), f(u(tau))⟩ - scale|` alongside `adjoint_residual` as an immediate mesh-quality diagnostic.

== Third-order Bogdanov--Takens homoclinic startup <sec-bt-homoclinic>

Initializing a homoclinic continuation branch in `WaveOrbits.jl` from a converged `BogdanovTakensNormalForm` avoids manual shooting completely. Following @BEYN1994, @Al-Hdaibat2016, pp. 952--980, and @Bosschaert2024, pp. 410--439, the velocity-unfolded Bogdanov--Takens normal form $dot(w)_0 = w_1$, $dot(w)_1 = beta_1 + beta_2 w_1 + a w_0^2 + b w_0 w_1$ ($a b eq.not 0$) admits a smooth homoclinic curve parameterized by a small scale $epsilon > 0$.

#proposition[
  Consider the position-unfolded Bogdanov--Takens test family $tilde(w)'_0 = tilde(w)_1$, $tilde(w)'_1 = alpha_1 + alpha_2 tilde(w)_0 + tilde(w)_0^2 - tilde(w)_0 tilde(w)_1$. This family is related to the velocity-unfolded normal form $w'_0 = w_1$, $w'_1 = beta_1 + beta_2 w_1 + w_0^2 - w_0 w_1$ used internally by `bt_homoclinic_predictor` via the horizontal shift $w_0 = tilde(w)_0 + beta_2$, which maps $beta_2 w_1 - w_0 w_1 = -tilde(w)_0 w_1$ and gives $alpha_1 = beta_1 + beta_2^2$ and $alpha_2 = 2 beta_2$. Introduce a small scale $epsilon > 0$ measuring the saddle splitting ($alpha_2 + 2 w_s = epsilon^2$, with $epsilon = 2 epsilon_"code"$ and $epsilon^2 = 4 epsilon_"code"^2$ relative to the argument of `bt_homoclinic_predictor`). To leading order in the Melnikov energy balance, a homoclinic orbit emanates from the Bogdanov--Takens point along the parameter curve
  $ alpha_1 (epsilon) = - frac(6, 49) epsilon^4 + O (epsilon^6), wide alpha_2 (epsilon) = - frac(5, 7) epsilon^2 + O (epsilon^4), wide alpha_1 = - frac(6, 25) alpha_2^2 + O (|alpha_2|^3) $ <eq-bt-parabola>
  (equivalently $beta_1 = -(49 / 25) beta_2^2 + O (|beta_2|^3)$ in the velocity-unfolded coordinates), approaching the saddle equilibrium $w_s (epsilon) = (6 / 7) epsilon^2 + O (epsilon^4)$ with leading homoclinic profile
  $ tilde(w)_0 (t) = frac(6, 7) epsilon^2 - frac(3, 2) epsilon^2 op("sech")^2 ( frac(epsilon t, 2) ) + O (epsilon^3). $ <eq-bt-profile>
] <prop-bt-melnikov>

#proof[
  *Step 1 (Shifting to the saddle and blowing up).* Write $tilde(w)_0 = w_s + y$ where the saddle satisfies $alpha_1 + alpha_2 w_s + w_s^2 = 0$, giving
  $ y'' = (alpha_2 + 2 w_s) y + y^2 - (w_s + y) y'. $
  Set $alpha_2 + 2 w_s = epsilon^2 > 0$ and rescale $y (t) = epsilon^2 Y (tau)$ with $tau = epsilon t$ and $w_s = c_s epsilon^2$:
  $ Y'' = Y + Y^2 - epsilon (c_s + Y) Y'. $ <eq-bt-blowup>

  *Step 2 (Unperturbed Hamiltonian homoclinic orbit).* At $epsilon = 0$, multiplying $Y''_0 = Y_0 + Y_0^2$ by $Y'_0$ and integrating with zero decay energy at infinity gives $(Y'_0)^2 = Y_0^2 + (2 / 3) Y_0^3$. Direct differentiation confirms that $Y_0 (tau) = -(3 / 2) op("sech")^2 (tau / 2)$ satisfies $Y'_0 (tau) = (3 / 2) op("sech")^2 (tau / 2) tanh (tau / 2)$ and $(Y'_0)^2 = Y_0^2 (1 + (2 / 3) Y_0)$, yielding the leading profile @eq-bt-profile.

  *Step 3 (Exact Melnikov balance).* Multiplying @eq-bt-blowup by $Y'$ and integrating over $tau in (-oo, oo)$ requires the order-$epsilon$ dissipation integral to vanish:
  $ integral_(-oo)^(oo) (c_s + Y_0 (tau)) (Y'_0 (tau))^2 d tau = 0. $ <eq-bt-melnikov>
  Substituting $s = tanh (tau / 2) in (-1, 1)$ (so $op("sech")^2 (tau / 2) = 1 - s^2$ and $d tau = 2 (1 - s^2)^(-1) d s$) evaluates both integrals exactly:
  $ I_1 = integral_(-oo)^(oo) (Y'_0)^2 d tau = frac(9, 2) integral_(-1)^1 (s^2 - s^4) d s = frac(9, 2) ( frac(2, 3) - frac(2, 5) ) = frac(6, 5), $
  $ I_2 = integral_(-oo)^(oo) Y_0 (Y'_0)^2 d tau = - frac(27, 4) integral_(-1)^1 (s^2 - 2 s^4 + s^6) d s = - frac(27, 4) ( frac(2, 3) - frac(4, 5) + frac(2, 7) ) = - frac(36, 35). $
  Setting $c_s I_1 + I_2 = 0$ fixes $c_s = - I_2 / I_1 = (36 / 35) / (6 / 5) = 6 / 7$. Substituting $w_s = (6 / 7) epsilon^2$ back into $alpha_2 = epsilon^2 - 2 w_s$ gives $alpha_2 = -(5 / 7) epsilon^2$, and substituting into $alpha_1 = -alpha_2 w_s - w_s^2$ yields $alpha_1 = (30 / 49 - 36 / 49) epsilon^4 = -(6 / 49) epsilon^4$. Eliminating $epsilon^2 = -(7 / 5) alpha_2$ gives $alpha_1 = -(6 / 49)(49 / 25) alpha_2^2 = -(6 / 25) alpha_2^2$, proving @eq-bt-parabola. In the velocity-unfolded normal form, $beta_2 = alpha_2 / 2 = -(5 / 14) epsilon^2$ and $beta_1 = alpha_1 - beta_2^2 = -(6 / 49 + 25 / 196) epsilon^4 = -(49 / 196) epsilon^4 = -(49 / 25) beta_2^2$.
]

@fig-cycles_prc_bt verifies both engines quantitatively on their benchmark problems: the continuous Stuart--Landau Phase Response Curve against exact sinusoidal curves (left, with hollow markers showing collocation values), and the converged `WaveOrbits` homoclinic parameter curve launched by `bt_homoclinic_predictor` against the quadratic Melnikov parabola of @prop-bt-melnikov (right).

#drawing("cycles_prc_bt", placement: none, caption: [Left: continuous adjoint Phase Response Curve components $Z_1 (tau)$ and $Z_2 (tau)$ on the Stuart--Landau cycle ($r_0 = 1 / 2, T = 2 pi$; solid and dashed exact curves with hollow circle and square collocation samples, pointwise invariance error #number("prcMaxIdentityErr")). Right: converged `WaveOrbits` homoclinic locus in the $(alpha_2, alpha_1)$ parameter plane launched from `bt_homoclinic_predictor` against the Melnikov asymptote $alpha_1 = -(6 / 25) alpha_2^2$.]) <fig-cycles_prc_bt>
