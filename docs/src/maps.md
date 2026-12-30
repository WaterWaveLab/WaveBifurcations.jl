<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Discrete and Poincaré return-map bifurcations

Continue fixed points and period-`k` cycles of discrete dynamical systems and Poincaré maps, compute exact Taylor-jet normal forms and classify all eleven codimension-two map organizing centers including strong resonances.

The [discrete maps and snaking tutorial](tutorial-maps-snaking.md) tracks a period-doubling cascade, verifies a strong `1:4` resonance Arnol'd parameter and continues a two-parameter Neimark–Sacker boundary. See [maps-and-pde](@manual) for the derivations.

## Iterated maps and Poincaré sections

Wrap any smooth map ``x_{n+1} = G(x_n, \alpha)`` in `DiscreteMapSystem`, or build a Poincaré return map from an autonomous `BifurcationSystem` with `poincare_map_system`. Because `iterate_map` and `iterated_map_system` compose `G` transparently through `ContinuationJet` arithmetic, Jacobians and fifth-order multilinear derivatives of arbitrary iterates ``G^{(k)}`` stay exact without symbolic expansion.

```@docs
DiscreteMapSystem
MapBifurcationPoint
iterate_map
iterated_map_system
map_fixed_point_problem
poincare_map_system
```

## Codimension-one detection and two-parameter curves

Along a branch of period-`k` fixed points, `detect_map_bifurcations` monitors ``\mathrm{det}(A - I)`` for fold (`LP_map`), ``\mathrm{det}(A + I)`` for flip (`PD_map`), and the bialternate determinant ``\mathrm{det}(A \star A - I)`` for Neimark–Sacker (`NS_map`) while filtering out real neutral saddles satisfying ``\mu_1 \mu_2 = 1``. Minimally augmented two-parameter curves are traced with `continue_map_fold`, `continue_map_flip` and `continue_map_neimark_sacker` following [Krauskopf2007](@cite), Chapter 2, and [Kuznetsov2023a](@cite), Section 10.4.

```@docs
detect_map_bifurcations
locate_map_bifurcation
continue_map_fold
continue_map_flip
continue_map_neimark_sacker
```

## Exact map normal forms and strong resonances

Following [Kuznetsov2005a](@cite) and [Kuznetsov2023a](@cite), Chapters 4 and 9, `map_fold_normal_form`, `map_flip_normal_form`, `map_neimark_sacker_normal_form` and `map_resonance_normal_form` evaluate every critical coefficient (`a`, cusp `c_cusp`, flip `b`, generalized flip `c_gpd`, Neimark–Sacker `d`, Chenciner second Lyapunov coefficient `l2_chenciner`, and the strong resonances `R1`, `R2`, `R3` and `R4` with complex Arnol'd parameter `A`) in full generic precision. Calling `switch_map_period_doubling` initializes the emerging period-`2k` cycle directly from a located flip point.

```@docs
MapFoldNormalForm
MapFlipNormalForm
MapNeimarkSackerNormalForm
MapResonanceNormalForm
map_fold_normal_form
map_flip_normal_form
switch_map_period_doubling
map_neimark_sacker_normal_form
map_resonance_normal_form
```
