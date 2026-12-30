<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Exact Taylor-jet differentiation and normal forms

Evaluate third- through fifth-order directional derivatives and every codimension-one and codimension-two equilibrium normal form to full floating-point precision.

The [normal-form precision tutorial](tutorial-normal-forms.md) compares exact Taylor-jet automatic differentiation against central finite differences on the Bautin second Lyapunov coefficient across four precisions. See [normal-forms](@manual) for the polarization proofs and projection derivations.

## Exact multilinear Taylor-jet differentiation

Higher-order normal forms such as cusp ``c``, Bautin ``l_2`` and Bogdanov–Takens parameter unfoldings depend on symmetric multilinear forms ``B, C, D, E`` up to fifth order. Finite-difference approximations suffer severe cancellation on fourth and fifth derivatives, losing more than half of machine digits even in `Float64`. Instead, `WaveBifurcations` propagates univariate `WaveContinuation.ContinuationJet` series ([Hairer1993a](@cite), pp. 47–49) and recovers every distinct mixed direction by exact dyadic signed polarization,

```math
M_k(v_1, \ldots, v_k) = \frac{1}{2^{k-1} k!} \sum_{s} (s_2 \cdots s_k)\, D^k f(u)(v_1 + \sum_{j=2}^k s_j v_j)^k,
```

extending to complex eigenvectors solely through real multilinearity so standard real-valued Julia callbacks run unchanged in `Float32`, `Float64`, `Double64` and `BigFloat`.

```@docs
evaluate_rhs
evaluate_state_jacobian
evaluate_param_jacobian
evaluate_jvp_state
evaluate_adjoint_state
exact_directional_derivative
multilinear_B
multilinear_C
multilinear_D
multilinear_E
mixed_df_du_dalpha
mixed_d2f_du2_dalpha
mixed_d2f_dalpha2
```

## Codimension-one and codimension-two Kuznetsov normal forms

Following [Kuznetsov1999b](@cite) and [Kuznetsov2023a](@cite), Chapters 5, 8 and 10, every critical normal-form coefficient is computed directly in the original ``\mathbb{R}^n`` coordinates using biorthogonal eigenvectors ``\langle p, q \rangle = \bar{p}^T q = 1``. At an Andronov–Hopf point with ``A q = i\omega_0 q`` and ``A^T p = -i\omega_0 p``, the first Lyapunov coefficient is

```math
l_1 = \frac{1}{2\omega_0} \mathrm{Re}\left( \langle p, C(q, q, \bar{q}) \rangle - 2 \langle p, B(q, A^{-1} B(q, \bar{q})) \rangle + \langle p, B(\bar{q}, (2 i\omega_0 I - A)^{-1} B(q, q)) \rangle \right),
```

with ``l_1 < 0`` selecting a supercritical stable limit cycle and ``l_1 > 0`` a subcritical unstable cycle. Calling `switch_hopf_to_cycle` constructs a ready-to-solve `WaveOrbits.PeriodicOrbitProblem` and `OrbitSegment` directly from the critical eigenpair.

At codimension-two organizing centers, `cusp_normal_form`, `bogdanov_takens_normal_form` (including exact second-order unfolding vectors ``K_{10}, K_{01}, K_{02}, K_{11}`` from [Bosschaert2024](@cite), pp. 421–427), `bautin_normal_form` (exact second Lyapunov coefficient ``l_2``), `zero_hopf_normal_form` and `double_hopf_normal_form` classify the local unfolding completely.

```@docs
FoldNormalForm
HopfNormalForm
CuspNormalForm
BogdanovTakensNormalForm
BautinNormalForm
ZeroHopfNormalForm
DoubleHopfNormalForm
fold_normal_form
hopf_normal_form
switch_hopf_to_cycle
cusp_normal_form
bogdanov_takens_normal_form
bautin_normal_form
zero_hopf_normal_form
double_hopf_normal_form
```
