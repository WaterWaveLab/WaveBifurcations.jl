<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Changelog

All notable changes to `WaveBifurcations.jl` are recorded here in reverse chronological order.

## v0.1.0 (2026-12-30)

First public release under `AGPL-3.0-only` with an optional commercial licence through Eudaemonic Enterprises Inc. (`COMMERCIAL.md`).

This release introduces five cohesive generic-precision (`Float32`, `Float64`, `Double64`, and `BigFloat`) local bifurcation modules built cleanly on `WaterWaveBase.jl`, `WaveContinuation.jl`, and `WaveOrbits.jl` over one exact higher-order directional Taylor-jet automatic-differentiation core (`multilinear_B`, `multilinear_C`, `multilinear_D`, `multilinear_E`, and mixed state–parameter jets): minimally augmented bordered defining systems (`Govaerts` fold, squared-operator and bialternate Hopf, and branch-point continuation), all six codimension-two equilibrium organizing centers (`CP`, `BT`, `GH`, `ZH`, `HH`, `DH`), and numerical Lyapunov–Schmidt `(λ − 𝒦)` singularity classification; dimension-independent Kuznetsov projection normal forms (`a`, `ℓ₁`, `c`, `(a, b)`, `ℓ₂`, Zero–Hopf, and Double–Hopf) with Hopf-to-cycle branch switching; Haragus–Iooss reversible and Hamiltonian spatial-dynamics center-manifold reductions (`0²⁺`, `0²⁻`, `(i k₀)²`, `0²(i k₀)`) and capillary–gravity Wilton ripple resonances; limit-cycle bifurcation detection, periodic normalization (`LPC`, `PD`, `NS`), two-parameter continuation with all eleven codimension-two cycle monitors, continuous adjoint Phase Response Curves (`PRC` and `dPRC`), and third-order Bogdanov–Takens homoclinic startup into `WaveOrbits.jl`; discrete and Poincaré return-map bifurcations including strong `1:1` through `1:4` resonances; and equivariant PDE branching (`Z₂`, `O(2)`, `D_n`, `D₄`, `D₆`), reduced algebraic bifurcation equations, and 1D/2D Swift–Hohenberg homoclinic snaking with asymmetric rung switching. Complete synchronized two-form documentation ships with the release: a printable Typst mathematical manual, searchable online pages with plain-text copies for software agents, a nine-formulation model catalogue, and five illustrated and animated five-act tutorials.
