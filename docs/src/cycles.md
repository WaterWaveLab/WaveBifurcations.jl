<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Limit-cycle bifurcations, phase response curves and homoclinic startup

Locate, normalize and continue codimension-one and codimension-two bifurcations of periodic orbits on `WaveOrbits` collocation meshes, compute continuous adjoint phase response curves and initialize homoclinic orbits from Bogdanov–Takens points.

The [limit-cycle and homoclinic startup tutorial](tutorial-cycles-bt.md) verifies an exact Phase Response Curve, switches across a supercritical period-doubling bifurcation and seeds a homoclinic solitary wave directly from a Bogdanov–Takens organizing center. See [cycles](@manual) for the derivations.

## Periodic-orbit bifurcation detection and normal forms

Along a `WaveOrbits.OrbitBranch`, stability changes when a nontrivial Floquet multiplier crosses ``+1`` (`LPC` fold of cycles), ``-1`` (`PD` period doubling) or the unit circle at ``e^{\pm i\theta}`` (`NS` Neimark–Sacker torus bifurcation). Following [Witte2013](@cite) and [Kuznetsov2023a](@cite), Section 10.3, `lpc_normal_form`, `pd_normal_form` and `ns_normal_form` solve bordered periodic collocation systems for the critical eigenfunction ``v(\tau)`` and biorthogonal adjoint ``\psi(\tau)`` and evaluate the exact multilinear integrals using Taylor-jet AD at the Gauss–Legendre stages. Calling `switch_period_doubling` doubles the period to ``2T`` with the anti-periodic eigenmode ready for `WaveOrbits.solve_orbit`.

```@docs
CycleBifurcationPoint
FoldCycleNormalForm
PeriodDoublingNormalForm
NeimarkSackerNormalForm
detect_cycle_bifurcations
locate_cycle_bifurcation
lpc_normal_form
pd_normal_form
ns_normal_form
switch_period_doubling
```

## Two-parameter cycle curves and codimension-two monitors

Minimally augmented collocation continuation in two parameters traces `LPC`, `PD` and `NS` curves via `continue_lpc`, `continue_pd` and `continue_ns` following [Govaerts2005](@cite) and [Dhooge2008](@cite). At any cycle bifurcation point, `cycle_codim2_monitors` evaluates the test functions for all eleven codimension-two cycle singularities (`CP_LC`, `GPD`, `CH`, `R1`, `R2`, `R3`, `R4`, `LPPD`, `LPNS`, `PDNS` and `NSNS`).

```@docs
continue_lpc
continue_pd
continue_ns
cycle_codim2_monitors
```

## Continuous adjoint phase response curves

The Phase Response Curve ``Z(\tau)`` measures the infinitesimal asymptotic phase shift produced by a perturbation at phase ``\tau`` along a limit cycle, solving the periodic Malkin adjoint boundary-value problem ([Ermentrout1996](@cite); [Govaerts2006](@cite))

```math
Z'(\tau) = -T f_u(u(\tau), \alpha)^T Z(\tau), \quad Z(0) = Z(1), \quad \langle Z(\tau), f(u(\tau), \alpha) \rangle = 1.
```

Computing `compute_prc` solves the bordered collocation adjoint directly, returns both `prc` and its derivative `dprc`, and monitors the constant-inner-product identity `normalization_error` at every collocation node.

```@docs
PRCResult
compute_prc
```

## Bogdanov–Takens homoclinic startup

Every nondegenerate Bogdanov–Takens organizing center emits a curve of homoclinic orbits tangent to a quadratic parameter parabola. Following [BEYN1994](@cite), [Al-Hdaibat2016](@cite) and [Bosschaert2024](@cite), `bt_homoclinic_predictor` constructs a third-order asymptotic homoclinic profile, perturbed saddle and parameter pair directly from a `BogdanovTakensNormalForm`, and `bt_to_homoclinic_problem` packages the result for immediate refinement in `WaveOrbits.solve_connecting_orbit`.

```@docs
BTHomoclinicPredictor
bt_homoclinic_predictor
bt_to_homoclinic_problem
```
