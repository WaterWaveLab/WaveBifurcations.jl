# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

"""
    WaveBifurcations

Local singularity theory, codimension-one and codimension-two bifurcation
detection and continuation, center-manifold reduction, exact higher-order
automatic-differentiation normal forms, limit-cycle and discrete-map
bifurcations, phase response curves, Bogdanov–Takens homoclinic startup,
reversible and Hamiltonian spatial-dynamics reductions, and equivariant
symmetry-breaking branching for nonlinear water waves and partial differential
equations.

`WaveBifurcations` sits in Layer 3 directly above `WaterWaveBase`,
`WaveContinuation`, and `WaveOrbits`, uniting five clean-room mathematical
modules over one generic-precision (`Float32`, `Float64`, `Double64`,
`BigFloat`) Taylor-jet automatic-differentiation core:

- Minimally augmented bordered defining systems, bialternate matrix products
  and matrix-free Krylov spectral monitors, two-parameter fold, Hopf, and
  branch-point continuation, all six codimension-two equilibrium organizing
  centers (`CP`, `BT`, `GH`, `ZH`, `HH`, `DH`), and numerical Lyapunov–Schmidt
  singularity classification ([Govaerts (2000)](@cite:Govaerts2000);
  [Golubitsky and Schaeffer (1985)](@cite:Golubitsky1985)).
- Exact directional Taylor-jet projection normal forms (`a`, `ℓ₁`, `c`,
  `(a, b)`, `ℓ₂`, Zero–Hopf, and Double–Hopf) with branch switching
  ([Kuznetsov (2023)](@cite:Kuznetsov2023a), Chapters 5, 8, and 10).
- Reversible and Hamiltonian spatial-dynamics center-manifold reductions
  (`0²⁺`, `0²⁻`, `(i ω)²` Hamiltonian–Hopf, `0²(i ω)`) and resonant
  capillary–gravity Wilton ripples ([Haragus and Iooss (2011)](@cite:Haragus2011);
  [Dias and Iooss (2003)](@cite:Dias2003a);
  [Langer, Trichtchenko and Akers (2024)](@cite:Langer2024)).
- Limit-cycle and time-periodic PDE bifurcations (`LPC`, `PD`, `NS`, `BPC`,
  all eleven codimension-two cycle singularities), continuous adjoint phase
  response curves (`PRC` and `dPRC`), Bogdanov–Takens homoclinic startup into
  `WaveOrbits`, and discrete Poincaré return-map bifurcations
  ([Dhooge et al. (2008)](@cite:Dhooge2008);
  [Kuznetsov (2023)](@cite:Kuznetsov2023a), Chapters 4, 9, and 10;
  [Al-Hdaibat et al. (2016)](@cite:Al-Hdaibat2016)).
- Equivariant symmetry-breaking branching (`Z₂`, `O(2)`, `D_n`, `D_4`, `D_6`),
  reduced algebraic bifurcation equations, and 1D/2D homoclinic snaking
  ([Golubitsky, Stewart and Schaeffer (1988)](@cite:Golubitsky1988);
  [Uecker, Wetzel and Rademacher (2014)](@cite:Uecker2014);
  [Lloyd et al. (2008)](@cite:Lloyd2008)).

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem(
           (u, α) -> [α[1] * u[1] - u[2] - u[1] * (u[1]^2 + u[2]^2),
                      u[1] + α[1] * u[2] - u[2] * (u[1]^2 + u[2]^2)];
           state_dim = 2, param_dim = 1,
       );

julia> nf = hopf_normal_form(sys, [0.0, 0.0], [0.0]);

julia> abs(nf.l1 + 1.0) < 1e-13
true
```
"""
module WaveBifurcations

using LinearAlgebra: Diagonal, I, dot, eigen, eigvals,
                     issuccess, logabsdet, lu, norm, opnorm, qr, schur, svd
using WaterWaveBase: SpatialReflection, Translation1D, Translation2D
using WaveContinuation: BranchPoint, ContinuationJet, DirectBordered, PALC,
                        SpecialPoint, WaveBranch, ZeroProblem, continue_branch,
                        evaluate_jacobian, evaluate_residual, jet_coeff
using WaveOrbits: CollocationDiscretization, CollocationMesh,
                  HomoclinicProblem, OrbitBranch, OrbitSegment, PeriodicOrbit,
                  PeriodicOrbitProblem, ReversibleSymmetry,
                  build_integral_phase_condition, build_zero_problem,
                  collocation_jacobian, collocation_matrices,
                  collocation_residual, mesh_base_grid,
                  monodromy_matrix, n_intervals, state_dimension

import WaterWaveBase
import WaveContinuation
import WaveOrbits

export state_dimension

include("types.jl")
include("multilinear_ad.jl")
include("equilibrium_bordered.jl")
include("normal_forms.jl")
include("spatial_dynamics.jl")
include("cycle_bifurcations.jl")
include("discrete_maps.jl")
include("equivariant_pde.jl")

end
