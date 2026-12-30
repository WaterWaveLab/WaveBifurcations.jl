# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Core problem containers, result types, validation helpers, and generic-precision
# linear algebra (Schur, eigen, left/right eigenvectors, nullspace, bordered solves).

export AbstractBifurcationSystem, AbstractNormalFormResult,
       BifurcationConvergenceError,
       BifurcationSystem, DiscreteMapSystem, SpatialDynamicsSystem,
       EquivariantPDESystem,
       param_dimension,
       Codim1Point, Codim2Point, BifurcationCurve,
       LyapunovSchmidtResult, SingularityClassification,
       FoldNormalForm, HopfNormalForm, CuspNormalForm,
       BogdanovTakensNormalForm, BautinNormalForm,
       ZeroHopfNormalForm, DoubleHopfNormalForm,
       Reversible02NormalForm, HamiltonianHopfNormalForm,
       Reversible02HopfNormalForm, WiltonRippleNormalForm,
       CycleBifurcationPoint, FoldCycleNormalForm,
       PeriodDoublingNormalForm, NeimarkSackerNormalForm,
       PRCResult, BTHomoclinicPredictor,
       MapBifurcationPoint, MapFoldNormalForm,
       MapFlipNormalForm, MapNeimarkSackerNormalForm,
       MapResonanceNormalForm,
       SymmetryGroupSpec, IsotropySubgroup, EquivariantBranchSeed,
       SnakingBranchResult,
       generic_schur, generic_eigen, generic_nullspace,
       refine_eigenpair, bordered_complex_solve,
       bialternate_product, bialternate_identity_product,
       bialternate_square_product

# --- Abstract supertypes and exceptions ---

"""
    AbstractBifurcationSystem

Supertype of smooth dynamical, spatial-dynamics, discrete-map, and equivariant
PDE bifurcation systems analyzed by `WaveBifurcations.jl`.

```jldoctest
julia> using WaveBifurcations

julia> BifurcationSystem((u, α) -> u; state_dim = 1) isa AbstractBifurcationSystem
true
```
"""
abstract type AbstractBifurcationSystem end

"""
    AbstractNormalFormResult

Supertype of critical normal-form reduction records returned by
`WaveBifurcations.jl`.

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((u, α) -> [α[1] + u[1]^2]; state_dim = 1);

julia> fold_normal_form(s, [0.0], [0.0]) isa AbstractNormalFormResult
true
```
"""
abstract type AbstractNormalFormResult end

"""
    BifurcationConvergenceError{T} <: Exception

Structured error raised when an iterative bifurcation locator, bordered
eigensolver, or generic-precision Schur decomposition fails to converge or
encounters a singular defining system.

```jldoctest
julia> using WaveBifurcations

julia> err = BifurcationConvergenceError(:locate_hopf, :maxiter, "stalled", 20, 1e-3);

julia> err isa Exception && err.iterations == 20
true
```
"""
struct BifurcationConvergenceError{T<:AbstractFloat} <: Exception
    routine::Symbol
    reason::Symbol
    message::String
    iterations::Int
    residual::T
end

function Base.showerror(io::IO, e::BifurcationConvergenceError)
    print(io, "BifurcationConvergenceError in ", e.routine, " (", e.reason,
          ", iterations=", e.iterations, ", residual=", e.residual, "): ", e.message)
end

# --- Internal validation helpers ---

function _check_pos_int(name::AbstractString, value::Integer; min_val::Integer = 1)
    value isa Bool && throw(ArgumentError("$name must be an integer, got Bool."))
    v = Int(value)
    v >= min_val || throw(ArgumentError("$name must be at least $min_val, got $v."))
    return v
end

function _check_pos_real(::Type{T}, name::AbstractString, value::Real) where {T<:AbstractFloat}
    v = T(value)
    (isfinite(v) && v > zero(T)) ||
        throw(ArgumentError("$name must be finite and strictly positive, got $value."))
    return v
end

function _check_param_index(pdim::Int, idx::Integer, name::AbstractString = "param_index")
    i = _check_pos_int(name, idx; min_val = 1)
    i <= pdim || throw(ArgumentError("$name = $i exceeds parameter dimension $pdim."))
    return i
end

function _check_param_pair(pdim::Int, idx::Tuple{Integer,Integer})
    i1 = _check_param_index(pdim, idx[1], "param_indices[1]")
    i2 = _check_param_index(pdim, idx[2], "param_indices[2]")
    i1 == i2 && throw(ArgumentError("Two-parameter continuation requires distinct parameter indices, got ($i1, $i2)."))
    return (i1, i2)
end

function _real_float_type(x)
    E = x isa Type ? x : eltype(x)
    E <: AbstractFloat && return E
    E <: Complex && return real(E)
    return Float64
end

function _promote_float_type(args...)
    T = Float64
    found = false
    for a in args
        a === nothing && continue
        E = a isa Type ? a : (a isa Number ? typeof(a) : eltype(a))
        R = E <: AbstractFloat ? E : (E <: Complex ? real(E) : nothing)
        R === nothing && continue
        T = found ? promote_type(T, R) : R
        found = true
    end
    return T
end

function _as_float_vec(::Type{T}, v::AbstractVector) where {T<:AbstractFloat}
    return T[T(x) for x in v]
end

function _as_float_vec(::Type{T}, v::Real) where {T<:AbstractFloat}
    return T[T(v)]
end

function _default_tol(::Type{T}) where {T<:AbstractFloat}
    return T(64) * eps(T)^(T(3) / T(4))
end

function _tight_tol(::Type{T}) where {T<:AbstractFloat}
    return T(64) * eps(T)
end

# --- System containers ---

"""
    BifurcationSystem(rhs; state_dim, param_dim = 1, jacobian = nothing,
                      param_jacobian = nothing, jvp = nothing, adjoint = nothing,
                      B = nothing, C = nothing, D = nothing, E = nothing,
                      param_names = nothing, symmetries = (),
                      reversibility = nothing)

Represent a smooth autonomous dynamical or equilibrium system `u' = f(u, α)`
(or steady equation `f(u, α) = 0`) with state vector `u ∈ ℝ^n` and parameter
vector `α ∈ ℝ^m`, as in [Govaerts (2000)](@cite:Govaerts2000), Chapter 2, and
[Kuznetsov (2023)](@cite:Kuznetsov2023a), Chapter 10.

The callback `rhs(u, α)` must accept generic number vectors `u` and `α`
(including `WaveContinuation.ContinuationJet`) so that all Jacobians,
parameter derivatives, and multilinear forms `B, C, D, E` are evaluated to
full precision in `Float32`, `Float64`, `Double64`, and `BigFloat` without
finite-difference truncation error. Optional analytical callbacks `jacobian`,
`param_jacobian`, `jvp`, `adjoint`, `B`, `C`, `D`, and `E` override automatic
Taylor-jet differentiation when provided.

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [α[1] - u[1]^2]; state_dim = 1, param_dim = 1);

julia> (state_dimension(sys), param_dimension(sys))
(1, 1)
```
"""
struct BifurcationSystem{F,J,JP,JVP,ADJ,BF,CF,DF,EF,SYM,REV} <: AbstractBifurcationSystem
    rhs::F
    state_dim::Int
    param_dim::Int
    jacobian::J
    param_jacobian::JP
    jvp::JVP
    adjoint::ADJ
    B::BF
    C::CF
    D::DF
    E::EF
    param_names::Vector{Symbol}
    symmetries::SYM
    reversibility::REV
end

function BifurcationSystem(
    rhs;
    state_dim::Integer,
    param_dim::Integer = 1,
    jacobian = nothing,
    param_jacobian = nothing,
    jvp = nothing,
    adjoint = nothing,
    B = nothing,
    C = nothing,
    D = nothing,
    E = nothing,
    param_names = nothing,
    symmetries = (),
    reversibility = nothing,
)
    n = _check_pos_int("state_dim", state_dim)
    m = _check_pos_int("param_dim", param_dim)
    pnames = if param_names === nothing
        [Symbol("p", i) for i in 1:m]
    else
        length(param_names) == m ||
            throw(ArgumentError("Expected $m parameter names, got $(length(param_names))."))
        Symbol[Symbol(s) for s in param_names]
    end
    return BifurcationSystem(rhs, n, m, jacobian, param_jacobian, jvp, adjoint,
                             B, C, D, E, pnames, symmetries, reversibility)
end

"""
    state_dimension(sys::AbstractBifurcationSystem) -> Int

Return the state-space dimension `n` of a bifurcation, discrete-map,
spatial-dynamics, or equivariant PDE system.

```jldoctest
julia> using WaveBifurcations

julia> state_dimension(kawahara_spatial_system())
4
```
"""
WaveOrbits.state_dimension(sys::BifurcationSystem) = sys.state_dim

"""
    param_dimension(sys)

Return the number of real parameters in `sys`.

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [α[1] + α[2] * u[1] - u[1]^3]; state_dim = 1, param_dim = 2);

julia> param_dimension(sys)
2
```
"""
param_dimension(sys::BifurcationSystem) = sys.param_dim

function Base.show(io::IO, sys::BifurcationSystem)
    print(io, "BifurcationSystem(state_dim=", sys.state_dim,
          ", param_dim=", sys.param_dim,
          ", params=", Tuple(sys.param_names), ")")
end

"""
    DiscreteMapSystem(map; state_dim, param_dim = 1, jacobian = nothing,
                      param_jacobian = nothing, B = nothing, C = nothing,
                      D = nothing, E = nothing, param_names = nothing)

Represent a smooth discrete dynamical system or Poincaré return map
`xₙ₊₁ = G(xₙ, α)` with `x ∈ ℝⁿ` and `α ∈ ℝᵐ`, as in
[Kuznetsov (2023)](@cite:Kuznetsov2023a), Chapters 4 and 9, and
[Govaerts et al. (2007)](@cite:Krauskopf2007), Chapter 2.

```jldoctest
julia> using WaveBifurcations

julia> m = DiscreteMapSystem((x, α) -> [α[1] * x[1] * (1 - x[1])]; state_dim = 1, param_dim = 1);

julia> (state_dimension(m), param_dimension(m))
(1, 1)
```
"""
struct DiscreteMapSystem{F,J,JP,BF,CF,DF,EF} <: AbstractBifurcationSystem
    map::F
    state_dim::Int
    param_dim::Int
    jacobian::J
    param_jacobian::JP
    B::BF
    C::CF
    D::DF
    E::EF
    param_names::Vector{Symbol}
end

function DiscreteMapSystem(
    map;
    state_dim::Integer,
    param_dim::Integer = 1,
    jacobian = nothing,
    param_jacobian = nothing,
    B = nothing,
    C = nothing,
    D = nothing,
    E = nothing,
    param_names = nothing,
)
    n = _check_pos_int("state_dim", state_dim)
    m = _check_pos_int("param_dim", param_dim)
    pnames = if param_names === nothing
        [Symbol("p", i) for i in 1:m]
    else
        length(param_names) == m ||
            throw(ArgumentError("Expected $m parameter names, got $(length(param_names))."))
        Symbol[Symbol(s) for s in param_names]
    end
    return DiscreteMapSystem(map, n, m, jacobian, param_jacobian, B, C, D, E, pnames)
end

WaveOrbits.state_dimension(sys::DiscreteMapSystem) = sys.state_dim
param_dimension(sys::DiscreteMapSystem) = sys.param_dim

function Base.show(io::IO, sys::DiscreteMapSystem)
    print(io, "DiscreteMapSystem(state_dim=", sys.state_dim,
          ", param_dim=", sys.param_dim,
          ", params=", Tuple(sys.param_names), ")")
end

"""
    SpatialDynamicsSystem(rhs, involution; state_dim, param_dim = 1,
                          jacobian = nothing, param_jacobian = nothing,
                          symplectic = nothing, hamiltonian = nothing,
                          param_names = nothing)

Represent a reversible (and optionally Hamiltonian) spatial-dynamics system
`u_x = F(u, μ)` satisfying `R F(u, μ) = −F(R u, μ)` with linear involution
`R² = I`, following [Haragus and Iooss (2011)](@cite:Haragus2011), Chapter 4,
and [Dias and Iooss (2003)](@cite:Dias2003a).

```jldoctest
julia> using WaveBifurcations

julia> R = [1.0 0.0; 0.0 -1.0];

julia> s = SpatialDynamicsSystem((u, μ) -> [u[2], μ[1] * u[1] - u[1]^2], R; state_dim = 2, param_dim = 1);

julia> state_dimension(s)
2
```
"""
struct SpatialDynamicsSystem{F,J,JP,T<:AbstractFloat,S,H} <: AbstractBifurcationSystem
    rhs::F
    involution::Matrix{T}
    state_dim::Int
    param_dim::Int
    jacobian::J
    param_jacobian::JP
    symplectic::S
    hamiltonian::H
    param_names::Vector{Symbol}
end

function SpatialDynamicsSystem(
    rhs,
    involution::AbstractMatrix{<:Real};
    state_dim::Integer = size(involution, 1),
    param_dim::Integer = 1,
    jacobian = nothing,
    param_jacobian = nothing,
    symplectic = nothing,
    hamiltonian = nothing,
    param_names = nothing,
)
    n = _check_pos_int("state_dim", state_dim)
    m = _check_pos_int("param_dim", param_dim)
    size(involution) == (n, n) ||
        throw(DimensionMismatch("Reversing involution must be $n × $n, got $(size(involution))."))
    T = _real_float_type(involution)
    R = Matrix{T}(involution)
    err = opnorm(R * R - Matrix{T}(I, n, n), Inf)
    err <= T(1024) * eps(T) ||
        throw(ArgumentError("Reversing matrix R must satisfy R² = I (got ‖R² − I‖_∞ = $err)."))
    Smat = if symplectic === nothing
        nothing
    else
        size(symplectic) == (n, n) ||
            throw(DimensionMismatch("Symplectic matrix must be $n × $n, got $(size(symplectic))."))
        Matrix{T}(symplectic)
    end
    pnames = if param_names === nothing
        [Symbol("mu", i) for i in 1:m]
    else
        length(param_names) == m ||
            throw(ArgumentError("Expected $m parameter names, got $(length(param_names))."))
        Symbol[Symbol(s) for s in param_names]
    end
    return SpatialDynamicsSystem(rhs, R, n, m, jacobian, param_jacobian, Smat, hamiltonian, pnames)
end

function SpatialDynamicsSystem(
    rhs,
    rev::ReversibleSymmetry;
    kwargs...,
)
    return SpatialDynamicsSystem(rhs, rev.involution; kwargs...)
end

WaveOrbits.state_dimension(sys::SpatialDynamicsSystem) = sys.state_dim
param_dimension(sys::SpatialDynamicsSystem) = sys.param_dim

function Base.show(io::IO, sys::SpatialDynamicsSystem)
    print(io, "SpatialDynamicsSystem(state_dim=", sys.state_dim,
          ", param_dim=", sys.param_dim,
          ", hamiltonian=", sys.hamiltonian !== nothing || sys.symplectic !== nothing, ")")
end

"""
    SymmetryGroupSpec(kind, generators; order = nothing, continuous_generators = nothing,
                      description = "")

Describe the symmetry group `Γ` acting on a discretized PDE state space `ℝ^n`
for equivariant bifurcation analysis following
[Golubitsky, Stewart and Schaeffer (1988)](@cite:Golubitsky1988), Chapter XIII,
and [Uecker, Wetzel and Rademacher (2014)](@cite:Uecker2014).

Supported `kind` symbols include `:Z2`, `:O2`, `:Dn`, `:D4`, `:D6`, and `:custom`.
Each entry of `generators` is a named pair `name => action` where `action` is
either a linear matrix or a callable `u -> g u`.

```jldoctest
julia> using WaveBifurcations

julia> g = z2_group(2);

julia> g isa SymmetryGroupSpec && g.order == 2
true
```
"""
struct SymmetryGroupSpec{G,C}
    kind::Symbol
    generators::G
    order::Union{Nothing,Int}
    continuous_generators::C
    description::String
end

function SymmetryGroupSpec(
    kind::Symbol,
    generators;
    order::Union{Nothing,Integer} = nothing,
    continuous_generators = nothing,
    description::AbstractString = "",
)
    ord = order === nothing ? nothing : _check_pos_int("order", order)
    return SymmetryGroupSpec(kind, generators, ord, continuous_generators, String(description))
end

function Base.show(io::IO, g::SymmetryGroupSpec)
    print(io, "SymmetryGroupSpec(:", g.kind, ", n_generators=", length(g.generators), ")")
end

"""
    EquivariantPDESystem(rhs, group; state_dim, param_dim = 1, jacobian = nothing,
                         param_jacobian = nothing, jvp = nothing,
                         waterwave_symmetries = (), param_names = nothing,
                         metadata = Dict{Symbol,Any}())

Represent a spatially discretized equivariant PDE equilibrium problem
`F(u, α) = 0` commuting with the symmetry group `group::SymmetryGroupSpec`
(`F(γ u, α) = γ F(u, α)` for every `γ ∈ Γ`), supporting equivariant branch
switching and 1D/2D homoclinic snaking ([Golubitsky, Stewart and Schaeffer
(1988)](@cite:Golubitsky1988); [Uecker, Wetzel and Rademacher (2014)](@cite:Uecker2014);
[Lloyd et al. (2008)](@cite:Lloyd2008)).

```jldoctest
julia> using WaveBifurcations

julia> sys = swift_hohenberg_1d_system(17);

julia> sys isa EquivariantPDESystem && state_dimension(sys) == 17
true
```
"""
struct EquivariantPDESystem{F,J,JP,JVP,G,W} <: AbstractBifurcationSystem
    rhs::F
    group::G
    state_dim::Int
    param_dim::Int
    jacobian::J
    param_jacobian::JP
    jvp::JVP
    waterwave_symmetries::W
    param_names::Vector{Symbol}
    metadata::Dict{Symbol,Any}
end

function EquivariantPDESystem(
    rhs,
    group::SymmetryGroupSpec;
    state_dim::Integer,
    param_dim::Integer = 1,
    jacobian = nothing,
    param_jacobian = nothing,
    jvp = nothing,
    waterwave_symmetries = (),
    param_names = nothing,
    metadata::Dict{Symbol,Any} = Dict{Symbol,Any}(),
)
    n = _check_pos_int("state_dim", state_dim)
    m = _check_pos_int("param_dim", param_dim)
    pnames = if param_names === nothing
        [Symbol("p", i) for i in 1:m]
    else
        length(param_names) == m ||
            throw(ArgumentError("Expected $m parameter names, got $(length(param_names))."))
        Symbol[Symbol(s) for s in param_names]
    end
    return EquivariantPDESystem(rhs, group, n, m, jacobian, param_jacobian, jvp,
                                waterwave_symmetries, pnames, metadata)
end

WaveOrbits.state_dimension(sys::EquivariantPDESystem) = sys.state_dim
param_dimension(sys::EquivariantPDESystem) = sys.param_dim
WaterWaveBase.symmetries(sys::EquivariantPDESystem) = sys.waterwave_symmetries

function Base.show(io::IO, sys::EquivariantPDESystem)
    print(io, "EquivariantPDESystem(state_dim=", sys.state_dim,
          ", param_dim=", sys.param_dim, ", group=:", sys.group.kind, ")")
end

# --- Result structs ---

"""
    Codim1Point{T}

Located codimension-one equilibrium bifurcation point (`:LP`, `:H`, `:BP`, or
`:neutral_saddle`) carrying state `u`, full parameter vector `params`, active
parameter index, critical eigenvalues, left/right eigenvectors, residual norm,
convergence flag, and optional normal-form record.

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((u, α) -> [α[1] - u[1]^2]; state_dim = 1);

julia> locate_equilibrium_fold(s, [0.1], [0.05], 1) isa Codim1Point{Float64}
true
```
"""
struct Codim1Point{T<:AbstractFloat}
    kind::Symbol
    u::Vector{T}
    params::Vector{T}
    param_index::Int
    omega::T
    eigenvalues::Vector{Complex{T}}
    right_vec::Vector{Complex{T}}
    left_vec::Vector{Complex{T}}
    residual_norm::T
    converged::Bool
    normal_form::Union{Nothing,AbstractNormalFormResult}
    metadata::Dict{Symbol,Any}
end

function Base.show(io::IO, pt::Codim1Point{T}) where {T}
    print(io, "Codim1Point{", T, "}(:", pt.kind, ", params=", pt.params,
          ", omega=", pt.omega, ", residual=", pt.residual_norm,
          ", converged=", pt.converged, ")")
end

"""
    Codim2Point{T}

Located codimension-two equilibrium organizing center (`:CP`, `:BT`, `:GH`,
`:ZH`, `:HH`, or `:DH`) with state `u`, two-parameter location `params`,
critical eigenvalues, residual norm, convergence flag, and normal-form record.

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((u, α) -> [α[1] + α[2] * u[1] - u[1]^3]; state_dim = 1, param_dim = 2);

julia> locate_codim2(s, :CP, [0.05], [0.01, 0.02], (1, 2)) isa Codim2Point{Float64}
true
```
"""
struct Codim2Point{T<:AbstractFloat}
    kind::Symbol
    u::Vector{T}
    params::Vector{T}
    param_indices::Tuple{Int,Int}
    omega::Tuple{T,T}
    eigenvalues::Vector{Complex{T}}
    residual_norm::T
    converged::Bool
    normal_form::Union{Nothing,AbstractNormalFormResult}
    metadata::Dict{Symbol,Any}
end

function Base.show(io::IO, pt::Codim2Point{T}) where {T}
    print(io, "Codim2Point{", T, "}(:", pt.kind, ", params=", pt.params,
          ", residual=", pt.residual_norm, ", converged=", pt.converged, ")")
end

"""
    BifurcationCurve{T}

Two-parameter codimension-one bifurcation curve (`:LP`, `:H`, `:BP`, `:LPC`,
`:PD`, `:NS`, `:LP_map`, `:PD_map`, `:NS_map`) holding the traced states,
parameter pairs, auxiliary scalars (such as `κ = ω²` along Hopf curves),
detected codimension-two points, and the underlying `WaveContinuation.WaveBranch`.

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((u, α) -> [α[1] + α[2] * u[1] - u[1]^3]; state_dim = 1, param_dim = 2);

julia> continue_fold(s, [0.2], [-0.016, 0.12], (1, 2); max_steps = 2) isa BifurcationCurve{Float64}
true
```
"""
struct BifurcationCurve{T<:AbstractFloat}
    kind::Symbol
    param_indices::Tuple{Int,Int}
    states::Vector{Vector{T}}
    params::Vector{Vector{T}}
    aux::Vector{Vector{T}}
    codim2_points::Vector{Codim2Point{T}}
    branch::WaveBranch{T}
    metadata::Dict{Symbol,Any}
end

function Base.show(io::IO, c::BifurcationCurve{T}) where {T}
    print(io, "BifurcationCurve{", T, "}(:", c.kind, ", points=", length(c.states),
          ", codim2=", length(c.codim2_points), ")")
end

"""
    LyapunovSchmidtResult{T}

Numerical Lyapunov–Schmidt reduction of `F(u, λ) = 0` at a simple zero
eigenvalue (`dim ker F_u = 1`), storing the scalar reduced derivatives in
ASCII fields `g_x`, `g_lambda`, `g_xx`, `g_xlambda`, `g_lambdalambda`,
`g_xxx`, `g_xxlambda`, `g_xxxx`, `residual_norm`, and the directional third
derivative `g_vvv` along the Hessian kernel vector (needed to distinguish
asymmetric cusp `x² + λ³` from `x² + λ⁴` in Table 2.3 of
[Golubitsky and Schaeffer (1985)](@cite:Golubitsky1985), pp. 196–198).

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((u, α) -> [u[1]^2 - α[1]]; state_dim = 1);

julia> lyapunov_schmidt(s, [0.0], [0.0]) isa LyapunovSchmidtResult{Float64}
true
```
"""
struct LyapunovSchmidtResult{T<:AbstractFloat} <: AbstractNormalFormResult
    u::Vector{T}
    params::Vector{T}
    param_index::Int
    q::Vector{T}
    p::Vector{T}
    g_x::T
    g_lambda::T
    g_xx::T
    g_xlambda::T
    g_lambdalambda::T
    g_xxx::T
    g_xxlambda::T
    g_xxxx::T
    hessian_det::T
    residual_norm::T
    g_vvv::T
end

function LyapunovSchmidtResult(
    u::Vector{T}, params::Vector{T}, param_index::Int, q::Vector{T}, p::Vector{T},
    g_x::T, g_lambda::T, g_xx::T, g_xlambda::T, g_lambdalambda::T,
    g_xxx::T, g_xxlambda::T, g_xxxx::T, hessian_det::T, residual_norm::T,
) where {T<:AbstractFloat}
    return LyapunovSchmidtResult{T}(
        u, params, param_index, q, p, g_x, g_lambda, g_xx, g_xlambda,
        g_lambdalambda, g_xxx, g_xxlambda, g_xxxx, hessian_det, residual_norm, zero(T),
    )
end

function Base.show(io::IO, r::LyapunovSchmidtResult{T}) where {T}
    print(io, "LyapunovSchmidtResult{", T, "}(g_λ=", r.g_lambda,
          ", g_xx=", r.g_xx, ", g_xλ=", r.g_xlambda, ", g_xxx=", r.g_xxx, ")")
end

"""
    SingularityClassification{T}

Classification of a one-state-variable bifurcation germ `g(x, λ) = 0` under
contact equivalence ([Golubitsky and Schaeffer (1985)](@cite:Golubitsky1985),
Chapters II–IV), reporting `singularity`, `codimension`,
`normal_form_string`, and the underlying `LyapunovSchmidtResult`.

Recognized `singularity` symbols are `:fold`, `:transcritical`,
`:isola_center`, `:pitchfork_supercritical`, `:pitchfork_subcritical`,
`:hysteresis`, `:asymmetric_cusp`, `:winged_cusp`, `:quartic_fold`, and
`:higher_degenerate`.

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((u, α) -> [u[1]^2 - α[1]]; state_dim = 1);

julia> classify_singularity(s, [0.0], [0.0]) isa SingularityClassification{Float64}
true
```
"""
struct SingularityClassification{T<:AbstractFloat} <: AbstractNormalFormResult
    singularity::Symbol
    codimension::Int
    normal_form_string::String
    ls::LyapunovSchmidtResult{T}
    nondegeneracy::Dict{Symbol,T}
end

function Base.show(io::IO, sc::SingularityClassification{T}) where {T}
    print(io, "SingularityClassification{", T, "}(:", sc.singularity,
          ", codim=", sc.codimension, ", form=\"", sc.normal_form_string, "\")")
end

# --- Equilibrium normal forms (Pillar 2) ---

"""
    FoldNormalForm{T}

Quadratic fold normal form `w' = a w²` at a simple zero eigenvalue
([Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 5.4), storing `u`,
`params`, quadratic coefficient `a`, biorthogonal vectors `q`, `p`, and
`nondegenerate`.

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((u, α) -> [α[1] + u[1]^2]; state_dim = 1);

julia> fold_normal_form(s, [0.0], [0.0]) isa FoldNormalForm{Float64}
true
```
"""
struct FoldNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    u::Vector{T}
    params::Vector{T}
    a::T
    q::Vector{T}
    p::Vector{T}
    nondegenerate::Bool
end

"""
    HopfNormalForm{T}

Critical Andronov–Hopf normal form `z' = i ω z + c₁ z |z|²`
([Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 5.4), storing `u`,
`params`, frequency `omega`, first Lyapunov coefficient `l1`, complex
coefficient `c1`, biorthogonal vectors `q`, `p`, optional `transversality`,
and `supercritical`.

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((u, α) -> [(α[1] - u[1]^2 - u[2]^2)*u[1] - u[2], u[1] + (α[1] - u[1]^2 - u[2]^2)*u[2]]; state_dim = 2);

julia> hopf_normal_form(s, [0.0, 0.0], [0.0]) isa HopfNormalForm{Float64}
true
```
"""
struct HopfNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    u::Vector{T}
    params::Vector{T}
    omega::T
    l1::T
    c1::Complex{T}
    q::Vector{Complex{T}}
    p::Vector{Complex{T}}
    transversality::Union{Nothing,T}
    supercritical::Bool
end

"""
    CuspNormalForm{T}

Cubic cusp normal form `w' = a w² + c w³` at a degenerate fold (`a = 0`)
([Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 8.7.2), storing `u`,
`params`, `a`, `c`, `q`, `p`, quadratic center-manifold vector `h2`, and
`nondegenerate`.

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((u, α) -> [α[1] + α[2] * u[1] - u[1]^3]; state_dim = 1, param_dim = 2);

julia> cusp_normal_form(s, [0.0], [0.0, 0.0]) isa CuspNormalForm{Float64}
true
```
"""
struct CuspNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    u::Vector{T}
    params::Vector{T}
    a::T
    c::T
    q::Vector{T}
    p::Vector{T}
    h2::Vector{T}
    nondegenerate::Bool
end

"""
    BogdanovTakensNormalForm{T}

Bogdanov–Takens normal form `w₀' = w₁`, `w₁' = a w₀² + b w₀ w₁` together with
its Jordan chain `(q0, q1, p0, p1)`, quadratic center-manifold vectors
`(h20, h11, h02)`, and parameter-unfolding vectors `(K10, K01, K02, K11)`
([Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 8.7.3;
[Bosschaert and Kuznetsov (2024)](@cite:Bosschaert2024)).

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((u, α) -> [u[2], α[1] + u[1]^2 + (α[2] + u[1]) * u[2]]; state_dim = 2, param_dim = 2);

julia> bogdanov_takens_normal_form(s, [0.0, 0.0], [0.0, 0.0]) isa BogdanovTakensNormalForm{Float64}
true
```
"""
struct BogdanovTakensNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    u::Vector{T}
    params::Vector{T}
    param_indices::Tuple{Int,Int}
    a::T
    b::T
    q0::Vector{T}
    q1::Vector{T}
    p0::Vector{T}
    p1::Vector{T}
    h20::Vector{T}
    h11::Vector{T}
    h02::Vector{T}
    K10::Vector{T}
    K01::Vector{T}
    K02::Vector{T}
    K11::Vector{T}
    transversality_det::T
    nondegenerate::Bool
end

"""
    BautinNormalForm{T}

Generalized Hopf (Bautin) normal form `z' = i ω z + c₁ z |z|² + c₂ z |z|⁴`
([Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 8.7.4), storing first and
second Lyapunov coefficients `l1` and `l2`, complex coefficients `c1` and `c2`,
eigenvectors `q` and `p`, and `nondegenerate`.

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((u, α) -> begin r2 = u[1]^2 + u[2]^2; h = α[1] + r2*(α[2] - r2); [h*u[1] - u[2], u[1] + h*u[2]] end; state_dim = 2, param_dim = 2);

julia> bautin_normal_form(s, [0.0, 0.0], [0.0, 0.0]) isa BautinNormalForm{Float64}
true
```
"""
struct BautinNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    u::Vector{T}
    params::Vector{T}
    omega::T
    l1::T
    l2::T
    c1::Complex{T}
    c2::Complex{T}
    q::Vector{Complex{T}}
    p::Vector{Complex{T}}
    nondegenerate::Bool
end

"""
    ZeroHopfNormalForm{T}

Fold–Hopf (Zero–Hopf) Gavrilov–Guckenheimer normal form
([Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 8.7.5), storing `omega`,
sign `s`, ratio `theta = Re(g110) / g200`, cubic coefficient `e`, projection
coefficients `g200..g021`, eigenvectors `q0, p0, q1, p1`, and `gavrilov_case`.

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((u, α) -> [α[1] + u[1]^2 - 2*(u[2]^2 + u[3]^2), (α[2] - 3u[1])*u[2] - u[3], u[2] + (α[2] - 3u[1])*u[3]]; state_dim = 3, param_dim = 2);

julia> zero_hopf_normal_form(s, zeros(3), zeros(2)) isa ZeroHopfNormalForm{Float64}
true
```
"""
struct ZeroHopfNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    u::Vector{T}
    params::Vector{T}
    omega::T
    s::Int
    theta::T
    e::T
    g200::T
    g011::T
    g110::Complex{T}
    g300::T
    g111::T
    g210::Complex{T}
    g021::Complex{T}
    q0::Vector{T}
    p0::Vector{T}
    q1::Vector{Complex{T}}
    p1::Vector{Complex{T}}
    gavrilov_case::Symbol
end

"""
    DoubleHopfNormalForm{T}

Nonresonant Hopf–Hopf (Double–Hopf) normal form
([Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 8.7.6), storing frequencies
`omega1`, `omega2`, ratios `theta` and `delta`, real interaction matrix
`p11, p12, p21, p22`, complex cubic coefficients, eigenvectors, and
`case_kind` (`:simple` or `:difficult`).

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((u, α) -> [-2*(u[1]^2+u[2]^2)*u[1] - 5u[2], 5u[1] - 2*(u[1]^2+u[2]^2)*u[2], -5*(u[3]^2+u[4]^2)*u[3] - 3u[4], 3u[3] - 5*(u[3]^2+u[4]^2)*u[4]]; state_dim = 4, param_dim = 2);

julia> double_hopf_normal_form(s, zeros(4), zeros(2)) isa DoubleHopfNormalForm{Float64}
true
```
"""
struct DoubleHopfNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    u::Vector{T}
    params::Vector{T}
    omega1::T
    omega2::T
    theta::T
    delta::T
    p11::T
    p12::T
    p21::T
    p22::T
    g2100::Complex{T}
    g1011::Complex{T}
    g1110::Complex{T}
    g0021::Complex{T}
    q1::Vector{Complex{T}}
    p1::Vector{Complex{T}}
    q2::Vector{Complex{T}}
    p2::Vector{Complex{T}}
    case_kind::Symbol
end

for (Typ, field) in ((:FoldNormalForm, :a), (:HopfNormalForm, :l1),
                     (:CuspNormalForm, :c), (:BautinNormalForm, :l2))
    @eval function Base.show(io::IO, r::$Typ{T}) where {T}
        print(io, $(string(Typ)), "{", T, "}(", $(string(field)), "=", getfield(r, $(QuoteNode(field))), ")")
    end
end

function Base.show(io::IO, r::BogdanovTakensNormalForm{T}) where {T}
    print(io, "BogdanovTakensNormalForm{", T, "}(a=", r.a, ", b=", r.b,
          ", nondegenerate=", r.nondegenerate, ")")
end

function Base.show(io::IO, r::ZeroHopfNormalForm{T}) where {T}
    print(io, "ZeroHopfNormalForm{", T, "}(ω=", r.omega, ", s=", r.s,
          ", θ=", r.theta, ", case=:", r.gavrilov_case, ")")
end

function Base.show(io::IO, r::DoubleHopfNormalForm{T}) where {T}
    print(io, "DoubleHopfNormalForm{", T, "}(ω₁=", r.omega1, ", ω₂=", r.omega2,
          ", θ=", r.theta, ", δ=", r.delta, ", case=:", r.case_kind, ")")
end

# --- Spatial-dynamics normal forms (Pillar 3) ---

"""
    Reversible02NormalForm{T}

Reversible `0²⁺` or `0²⁻` spatial-dynamics center-manifold reduction
([Haragus and Iooss (2011)](@cite:Haragus2011), Section 4.1), storing `kind`
(`:plus`, `:minus`, or `:minus_drift`), coefficients `(c1, c2, c3)`, Jordan
and dual basis `(zeta0, zeta1, eta0, eta1)`, and quadratic coordinate maps.

```jldoctest
julia> using WaveBifurcations

julia> reversible_02_normal_form(kdv_spatial_system(), zeros(2), [0.0]) isa Reversible02NormalForm{Float64}
true
```
"""
struct Reversible02NormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    u::Vector{T}
    params::Vector{T}
    kind::Symbol
    c1::T
    c2::T
    c3::T
    zeta0::Vector{T}
    zeta1::Vector{T}
    eta0::Vector{T}
    eta1::Vector{T}
    phi20::Vector{T}
    phi11::Vector{T}
    phi02::Vector{T}
    phi101::Vector{T}
end

"""
    HamiltonianHopfNormalForm{T}

Reversible `(i k₀)²` Hamiltonian–Hopf normal form of Iooss and Pérouème
([Haragus and Iooss (2011)](@cite:Haragus2011), Section 4.3.3 and Appendix
D.2), storing critical wavenumber `k0`, polynomial coefficients
`(q1, q2, q3, p1, p2, p3)`, Jordan and dual basis, and `focusing` (`q2 < 0`).

```jldoctest
julia> using WaveBifurcations

julia> hamiltonian_hopf_normal_form(kawahara_spatial_system(), zeros(4), [2.0]) isa HamiltonianHopfNormalForm{Float64}
true
```
"""
struct HamiltonianHopfNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    u::Vector{T}
    params::Vector{T}
    k0::T
    q1::T
    q2::T
    q3::T
    p1::T
    p2::T
    p3::T
    zeta0::Vector{Complex{T}}
    zeta1::Vector{Complex{T}}
    eta0::Vector{Complex{T}}
    eta1::Vector{Complex{T}}
    focusing::Bool
end

"""
    Reversible02HopfNormalForm{T}

Reversible `0²(i k₀)` spatial-dynamics normal form coupling a double-zero
solitary mode with an oscillatory tail of wavenumber `k0`
([Haragus and Iooss (2011)](@cite:Haragus2011), Section 4.3.1).

```jldoctest
julia> using WaveBifurcations

julia> reversible_02_hopf_normal_form(water_wave_reversible_system(), zeros(4), [1.0, 0.3]) isa Reversible02HopfNormalForm{Float64}
true
```
"""
struct Reversible02HopfNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    u::Vector{T}
    params::Vector{T}
    k0::T
    c1::T
    c2::T
    c3::T
    d1::T
    d2::T
    zeta0::Vector{T}
    zeta1::Vector{T}
    xi0::Vector{Complex{T}}
end

"""
    WiltonRippleNormalForm{T}

Resonant `1:m` capillary–gravity Wilton ripple normal form
([Wilton (1915)](@cite:Wilton1915); [McGoldrick (1970)](@cite:McGoldrick1970);
[Trichtchenko, Deconinck and Wilkening (2016)](@cite:Trichtchenko2016)),
storing `resonance`, wavenumber Bond number `bond_critical`, `phase_speed`,
coupling coefficients `(alpha, beta, gamma1, gamma2)`, and coexisting
symmetric `branches`.

```jldoctest
julia> using WaveBifurcations

julia> wilton_ripple_normal_form() isa WiltonRippleNormalForm{Float64}
true
```
"""
struct WiltonRippleNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    resonance::Tuple{Int,Int}
    bond_critical::T
    phase_speed::T
    alpha::T
    beta::T
    gamma1::T
    gamma2::T
    detuning_slope::T
    branches::Vector{NamedTuple}
    metadata::Dict{Symbol,Any}
end

function Base.show(io::IO, r::Reversible02NormalForm{T}) where {T}
    print(io, "Reversible02NormalForm{", T, "}(:", r.kind, ", c₁=", r.c1,
          ", c₂=", r.c2, ", c₃=", r.c3, ")")
end

function Base.show(io::IO, r::HamiltonianHopfNormalForm{T}) where {T}
    print(io, "HamiltonianHopfNormalForm{", T, "}(k₀=", r.k0, ", q₁=", r.q1,
          ", q₂=", r.q2, ", focusing=", r.focusing, ")")
end

function Base.show(io::IO, r::Reversible02HopfNormalForm{T}) where {T}
    print(io, "Reversible02HopfNormalForm{", T, "}(k₀=", r.k0, ", c₁=", r.c1,
          ", c₂=", r.c2, ", d₁=", r.d1, ")")
end

function Base.show(io::IO, r::WiltonRippleNormalForm{T}) where {T}
    print(io, "WiltonRippleNormalForm{", T, "}(resonance=", r.resonance,
          ", τ_c=", r.bond_critical, ", branches=", length(r.branches), ")")
end

# --- Limit-cycle, PRC, BT-homoclinic, and discrete-map types (Pillar 4) ---

"""
    CycleBifurcationPoint{T}

Located codimension-one periodic-orbit bifurcation (`:LPC`, `:PD`, `:NS`, or
`:BPC`) carrying the `WaveOrbits.PeriodicOrbit`, parameter vector, critical
Floquet multiplier, rotation angle `theta`, residual norm, convergence flag,
and optional normal-form record.

```jldoctest
julia> using WaveBifurcations

julia> isconcretetype(CycleBifurcationPoint{Float64})
true
```
"""
struct CycleBifurcationPoint{T<:AbstractFloat}
    kind::Symbol
    orbit::PeriodicOrbit{T}
    params::Vector{T}
    param_index::Int
    critical_multiplier::Complex{T}
    theta::T
    residual_norm::T
    converged::Bool
    normal_form::Union{Nothing,AbstractNormalFormResult}
    metadata::Dict{Symbol,Any}
end

"""
    FoldCycleNormalForm{T}

Quadratic normal form of a fold of limit cycles (`LPC`) on a Gauss–Legendre
collocation mesh ([Kuznetsov (2023)](@cite:Kuznetsov2023a), Appendix A),
storing `b`, `nondegenerate`, and right/adjoint periodic eigenfunctions.

```jldoctest
julia> using WaveBifurcations

julia> isconcretetype(FoldCycleNormalForm{Float64})
true
```
"""
struct FoldCycleNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    b::T
    nondegenerate::Bool
    eigenfunction::Matrix{T}
    adjoint_eigenfunction::Matrix{T}
end

"""
    PeriodDoublingNormalForm{T}

Cubic normal form of a limit-cycle period-doubling bifurcation (`PD`) in
physical time ([De Witte et al. (2013)](@cite:Witte2013);
[Kuznetsov (2023)](@cite:Kuznetsov2023a), Appendix A), storing `c`,
`supercritical`, and anti-periodic right/adjoint eigenfunctions.

```jldoctest
julia> using WaveBifurcations

julia> isconcretetype(PeriodDoublingNormalForm{Float64})
true
```
"""
struct PeriodDoublingNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    c::T
    supercritical::Bool
    eigenfunction::Matrix{T}
    adjoint_eigenfunction::Matrix{T}
end

"""
    NeimarkSackerNormalForm{T}

Cubic normal form of a limit-cycle Neimark–Sacker torus bifurcation (`NS`) in
physical time ([Kuznetsov (2023)](@cite:Kuznetsov2023a), Appendix A), storing
rotation angle `theta`, first Lyapunov coefficient `d = Re(c1)`, complex `c1`,
`supercritical`, `resonance` tag, and periodic-gauge eigenfunctions.

```jldoctest
julia> using WaveBifurcations

julia> isconcretetype(NeimarkSackerNormalForm{Float64})
true
```
"""
struct NeimarkSackerNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    theta::T
    d::T
    c1::Complex{T}
    supercritical::Bool
    resonance::Symbol
    eigenfunction::Matrix{Complex{T}}
    adjoint_eigenfunction::Matrix{Complex{T}}
end

"""
    PRCResult{T}

Continuous Malkin adjoint Phase Response Curve `prc` and normalized-phase
derivative `dprc` along an autonomous periodic orbit
([Ermentrout (1996)](@cite:Ermentrout1996);
[Govaerts and Sautois (2006)](@cite:Govaerts2006)), reporting `tau`,
`period`, pointwise `normalization_error`, `adjoint_residual`, and `angular`.

```jldoctest
julia> using WaveBifurcations

julia> isconcretetype(PRCResult{Float64})
true
```
"""
struct PRCResult{T<:AbstractFloat}
    tau::Vector{T}
    prc::Matrix{T}
    dprc::Matrix{T}
    period::T
    normalization_error::T
    adjoint_residual::T
    angular::Bool
end

"""
    BTHomoclinicPredictor{T}

Asymptotic homoclinic orbit guess constructed from a converged
`BogdanovTakensNormalForm` ([Beyn (1994)](@cite:BEYN1994);
[Al-Hdaibat et al. (2016)](@cite:Al-Hdaibat2016);
[Bosschaert and Kuznetsov (2024)](@cite:Bosschaert2024)), carrying the
`WaveOrbits.OrbitSegment`, saddle equilibrium `u_saddle`, unfolded `params`,
scale `epsilon`, `half_period`, `order`, and originating `bt`.

```jldoctest
julia> using WaveBifurcations

julia> s = BifurcationSystem((x, p) -> [x[2], p[1] + p[2]*x[1] + x[1]^2 - x[1]*x[2]]; state_dim = 2, param_dim = 2);

julia> bt = bogdanov_takens_normal_form(s, zeros(2), zeros(2));

julia> bt_homoclinic_predictor(s, bt, 0.05) isa BTHomoclinicPredictor{Float64}
true
```
"""
struct BTHomoclinicPredictor{T<:AbstractFloat}
    segment::OrbitSegment{T}
    u_saddle::Vector{T}
    params::Vector{T}
    param_indices::Tuple{Int,Int}
    epsilon::T
    half_period::T
    order::Int
    bt::BogdanovTakensNormalForm{T}
end

"""
    MapBifurcationPoint{T}

Located codimension-one discrete-map bifurcation (`:LP_map`, `:PD_map`, or
`:NS_map`) for an `iterate`-th iterate of a `DiscreteMapSystem`, storing `x`,
`params`, critical multiplier, angle `theta`, eigenvalues, `residual_norm`,
`converged`, and optional normal-form record.

```jldoctest
julia> using WaveBifurcations

julia> g = DiscreteMapSystem((x, p) -> [p[1] * x[1] * (1 - x[1])]; state_dim = 1);

julia> locate_map_bifurcation(g, :PD_map, [0.64], [2.95]) isa MapBifurcationPoint{Float64}
true
```
"""
struct MapBifurcationPoint{T<:AbstractFloat}
    kind::Symbol
    x::Vector{T}
    params::Vector{T}
    param_index::Int
    iterate::Int
    critical_multiplier::Complex{T}
    theta::T
    eigenvalues::Vector{Complex{T}}
    residual_norm::T
    converged::Bool
    normal_form::Union{Nothing,AbstractNormalFormResult}
    metadata::Dict{Symbol,Any}
end

"""
    MapFoldNormalForm{T}

Discrete-map fold and cusp normal form ([Kuznetsov (2023)](@cite:Kuznetsov2023a),
Section 5.4), storing `x`, `params`, quadratic `a`, cubic `c_cusp`,
eigenvectors `q` and `p`, and `nondegenerate`.

```jldoctest
julia> using WaveBifurcations

julia> g = DiscreteMapSystem((x, p) -> [p[1] * x[1] * (1 - x[1])]; state_dim = 1);

julia> map_fold_normal_form(g, [0.0], [1.0]) isa MapFoldNormalForm{Float64}
true
```
"""
struct MapFoldNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    x::Vector{T}
    params::Vector{T}
    a::T
    c_cusp::T
    q::Vector{T}
    p::Vector{T}
    nondegenerate::Bool
end

"""
    MapFlipNormalForm{T}

Discrete-map period-doubling (flip) normal form
([Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 5.4), storing `x`,
`params`, cubic coefficient `b`, generalized flip coefficient `c_gpd`,
eigenvectors `q` and `p`, and `supercritical`.

```jldoctest
julia> using WaveBifurcations

julia> g = DiscreteMapSystem((x, p) -> [p[1] * x[1] * (1 - x[1])]; state_dim = 1);

julia> map_flip_normal_form(g, [2/3], [3.0]) isa MapFlipNormalForm{Float64}
true
```
"""
struct MapFlipNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    x::Vector{T}
    params::Vector{T}
    b::T
    c_gpd::T
    q::Vector{T}
    p::Vector{T}
    supercritical::Bool
end

"""
    MapNeimarkSackerNormalForm{T}

Discrete-map Neimark–Sacker normal form and optional Chenciner second Lyapunov
coefficient ([Kuznetsov and Meijer (2005)](@cite:Kuznetsov2005a);
[Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 5.4), storing `theta`, `d`,
`c1`, optional `l2_chenciner`, eigenvectors `q` and `p`, `supercritical`, and
`resonance`.

```jldoctest
julia> using WaveBifurcations

julia> g = DiscreteMapSystem((x, p) -> [(1 - x[1]^2 - x[2]^2)*(cos(p[1])*x[1] - sin(p[1])*x[2]), (1 - x[1]^2 - x[2]^2)*(sin(p[1])*x[1] + cos(p[1])*x[2])]; state_dim = 2);

julia> map_neimark_sacker_normal_form(g, zeros(2), [0.7]) isa MapNeimarkSackerNormalForm{Float64}
true
```
"""
struct MapNeimarkSackerNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    x::Vector{T}
    params::Vector{T}
    theta::T
    d::T
    c1::Complex{T}
    l2_chenciner::Union{Nothing,T}
    q::Vector{Complex{T}}
    p::Vector{Complex{T}}
    supercritical::Bool
    resonance::Symbol
end

"""
    MapResonanceNormalForm{T}

Discrete-map strong-resonance normal form for `:R1`, `:R2`, `:R3`, or `:R4`
([Kuznetsov and Meijer (2005)](@cite:Kuznetsov2005a);
[Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 9.5), storing `kind`, `x`,
`params`, `theta`, normal-form `coefficients`, complex `arnold_A` (for `:R4`),
and `classification`.

```jldoctest
julia> using WaveBifurcations

julia> r1 = DiscreteMapSystem((x, p) -> [x[1] + x[2], x[2] + 2x[1]^2 - 3x[1]*x[2]]; state_dim = 2);

julia> map_resonance_normal_form(r1, :R1, zeros(2), [0.0]) isa MapResonanceNormalForm{Float64}
true
```
"""
struct MapResonanceNormalForm{T<:AbstractFloat} <: AbstractNormalFormResult
    kind::Symbol
    x::Vector{T}
    params::Vector{T}
    theta::T
    coefficients::Dict{Symbol,Complex{T}}
    arnold_A::Union{Nothing,Complex{T}}
    classification::Symbol
end

function Base.show(io::IO, r::CycleBifurcationPoint{T}) where {T}
    print(io, "CycleBifurcationPoint{", T, "}(:", r.kind, ", μ=", r.critical_multiplier,
          ", T=", r.orbit.segment.period, ", converged=", r.converged, ")")
end

function Base.show(io::IO, r::PRCResult{T}) where {T}
    print(io, "PRCResult{", T, "}(T=", r.period, ", nodes=", length(r.tau),
          ", norm_err=", r.normalization_error, ")")
end

function Base.show(io::IO, r::BTHomoclinicPredictor{T}) where {T}
    print(io, "BTHomoclinicPredictor{", T, "}(ε=", r.epsilon,
          ", half_period=", r.half_period, ", params=", r.params, ")")
end

function Base.show(io::IO, r::MapBifurcationPoint{T}) where {T}
    print(io, "MapBifurcationPoint{", T, "}(:", r.kind, ", iterate=", r.iterate,
          ", μ=", r.critical_multiplier, ", converged=", r.converged, ")")
end

function Base.show(io::IO, r::MapResonanceNormalForm{T}) where {T}
    print(io, "MapResonanceNormalForm{", T, "}(:", r.kind,
          ", classification=:", r.classification, ")")
end

# --- Equivariant PDE branching and snaking types (Pillar 5) ---

"""
    IsotropySubgroup{T}

Isotropy subgroup of a symmetry group acting on a critical PDE kernel
([Golubitsky, Stewart and Schaeffer (1988)](@cite:Golubitsky1988), Chapter
XIII), storing `name`, `group_kind`, orthonormal `fixed_basis` of `V ∩ Fix(Σ)`,
`axial` flag (`size(fixed_basis, 2) == 1`), and `description`.

```jldoctest
julia> using WaveBifurcations

julia> s = swift_hohenberg_1d_system(17; L = 2π);

julia> first(kernel_isotropy_subgroups(s, zeros(17), [0.0, 2.0])) isa IsotropySubgroup{Float64}
true
```
"""
struct IsotropySubgroup{T<:AbstractFloat}
    name::Symbol
    group_kind::Symbol
    fixed_basis::Matrix{T}
    axial::Bool
    description::String
end

"""
    EquivariantBranchSeed{T}

Initial state, parameter vector, and symmetry direction launched from an
equivariant PDE bifurcation by `switch_equivariant_branch`
([Uecker, Wetzel and Rademacher (2014)](@cite:Uecker2014)).

```jldoctest
julia> using WaveBifurcations

julia> s = swift_hohenberg_1d_system(17; L = 2π);

julia> first(switch_equivariant_branch(s, zeros(17), [0.0, 2.0])) isa EquivariantBranchSeed{Float64}
true
```
"""
struct EquivariantBranchSeed{T<:AbstractFloat}
    subgroup::IsotropySubgroup{T}
    u0::Vector{T}
    params::Vector{T}
    param_index::Int
    direction::Vector{T}
    param_direction::T
    bifurcation_type::Symbol
    amplitude_coefficient::T
end

"""
    SnakingBranchResult{T}

Homoclinic snaking diagram returned by `continue_snaking_1d`
([Burke and Knobloch (2007)](@cite:Burke2007);
[Lloyd et al. (2008)](@cite:Lloyd2008)), storing localized `branches` (`:L0`,
`:Lpi`), located `folds`, asymmetric `rung_bifurcations`, `snaking_window`,
and `metadata`.

```jldoctest
julia> using WaveBifurcations

julia> isconcretetype(SnakingBranchResult{Float64})
true
```
"""
struct SnakingBranchResult{T<:AbstractFloat}
    branches::Dict{Symbol,WaveBranch{T}}
    folds::Dict{Symbol,Vector{SpecialPoint{T}}}
    rung_bifurcations::Vector{NamedTuple}
    snaking_window::Tuple{T,T}
    metadata::Dict{Symbol,Any}
end

function Base.show(io::IO, s::IsotropySubgroup{T}) where {T}
    print(io, "IsotropySubgroup{", T, "}(:", s.name, ", dim_fix=", size(s.fixed_basis, 2),
          ", axial=", s.axial, ")")
end

function Base.show(io::IO, s::EquivariantBranchSeed{T}) where {T}
    print(io, "EquivariantBranchSeed{", T, "}(:", s.subgroup.name,
          ", type=:", s.bifurcation_type, ")")
end

function Base.show(io::IO, s::SnakingBranchResult{T}) where {T}
    print(io, "SnakingBranchResult{", T, "}(branches=", Tuple(keys(s.branches)),
          ", window=", s.snaking_window, ")")
end

# ============================================================================
# Generic-precision linear algebra: Schur, eigen, nullspace, bordered solves,
# and bialternate matrix products (Float32, Float64, Double64, BigFloat)
# ============================================================================

function _givens_c(a::Complex{T}, b::Complex{T}) where {T<:AbstractFloat}
    if iszero(b)
        return one(T), zero(Complex{T}), a
    elseif iszero(a)
        nb = abs(b)
        return zero(T), conj(b) / nb, Complex{T}(nb, zero(T))
    end
    na = abs(a)
    nb = abs(b)
    sc = max(na, nb)
    ar = a / sc
    br = b / sc
    nr = hypot(abs(ar), abs(br))
    c = abs(ar) / nr
    ph = ar / abs(ar)
    s = ph * conj(br) / nr
    return c, s, sc * ph * nr
end

function _apply_givens_left!(A::Matrix{Complex{T}}, i::Int, j::Int, c::T, s::Complex{T},
                             c1::Int, c2::Int) where {T<:AbstractFloat}
    cs = conj(s)
    @inbounds for k in c1:c2
        ai = A[i, k]
        aj = A[j, k]
        A[i, k] = c * ai + s * aj
        A[j, k] = -cs * ai + c * aj
    end
    return A
end

function _apply_givens_right!(A::Matrix{Complex{T}}, i::Int, j::Int, c::T, s::Complex{T},
                              r1::Int, r2::Int) where {T<:AbstractFloat}
    cs = conj(s)
    @inbounds for k in r1:r2
        ai = A[k, i]
        aj = A[k, j]
        A[k, i] = c * ai + cs * aj
        A[k, j] = -s * ai + c * aj
    end
    return A
end

function _hessenberg_c(A::AbstractMatrix{Complex{T}}) where {T<:AbstractFloat}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Expected square matrix, got $(size(A))."))
    H = Matrix{Complex{T}}(A)
    Q = Matrix{Complex{T}}(I, n, n)
    n <= 2 && return H, Q
    for k in 1:(n - 2)
        x = @view H[(k + 1):n, k]
        nx = norm(x)
        iszero(nx) && continue
        alpha = x[1]
        na = abs(alpha)
        sigma = iszero(na) ? Complex{T}(nx, zero(T)) : (alpha / na) * nx
        v = collect(x)
        v[1] += sigma
        nv2 = real(dot(v, v))
        iszero(nv2) && continue
        tau = T(2) / nv2
        for j in k:n
            acc = zero(Complex{T})
            @inbounds for i in eachindex(v)
                acc += conj(v[i]) * H[k + i, j]
            end
            acc *= tau
            @inbounds for i in eachindex(v)
                H[k + i, j] -= v[i] * acc
            end
        end
        H[k + 1, k] = -sigma
        @inbounds for i in (k + 2):n
            H[i, k] = zero(Complex{T})
        end
        for i in 1:n
            acc = zero(Complex{T})
            @inbounds for j in eachindex(v)
                acc += H[i, k + j] * v[j]
            end
            acc *= tau
            @inbounds for j in eachindex(v)
                H[i, k + j] -= acc * conj(v[j])
            end
        end
        for i in 1:n
            acc = zero(Complex{T})
            @inbounds for j in eachindex(v)
                acc += Q[i, k + j] * v[j]
            end
            acc *= tau
            @inbounds for j in eachindex(v)
                Q[i, k + j] -= acc * conj(v[j])
            end
        end
    end
    return H, Q
end

function _wilkinson_2x2(a::Complex{T}, b::Complex{T}, c::Complex{T}, d::Complex{T}) where {T<:AbstractFloat}
    tr = a + d
    df = a - d
    disc = sqrt(df * df + T(4) * b * c)
    l1 = (tr + disc) / T(2)
    l2 = (tr - disc) / T(2)
    return abs(l1 - d) <= abs(l2 - d) ? l1 : l2
end

"""
    generic_schur(A::AbstractMatrix; max_sweeps = 100) -> (S, Q, values)

Compute the complex Schur decomposition `A = Q * S * Qᴴ` in arbitrary
floating-point precision (`Float32`, `Float64`, `Double64`, `BigFloat`).

```jldoctest
julia> using WaveBifurcations, LinearAlgebra

julia> S, Q, vals = generic_schur([0.0 -1.0; 1.0 0.0]);

julia> maximum(abs, Q * S * Q' - ComplexF64[0 -1; 1 0]) < 1e-14
true
```
"""
function generic_schur(A::AbstractMatrix{S}; max_sweeps::Integer = 100) where {S<:Number}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Expected square matrix, got $(size(A))."))
    T = _real_float_type(S)
    Ac = Matrix{Complex{T}}(A)
    n == 0 && return Ac, Matrix{Complex{T}}(I, 0, 0), Complex{T}[]
    n == 1 && return Ac, Matrix{Complex{T}}(I, 1, 1), Complex{T}[Ac[1, 1]]

    if T === Float32 || T === Float64
        F = schur(Ac)
        return Matrix{Complex{T}}(F.T), Matrix{Complex{T}}(F.Z), Vector{Complex{T}}(F.values)
    end

    H, Q = _hessenberg_c(Ac)
    tol = eps(T)
    max_iter = Int(max_sweeps) * max(n, 4)
    m = n
    iter = 0
    stag = 0
    while m > 1
        iter += 1
        if iter > max_iter
            throw(BifurcationConvergenceError{T}(
                :generic_schur, :maxiter,
                "Shifted QR Schur iteration exceeded $max_iter sweeps at active size $m.",
                iter, abs(H[m, m - 1]),
            ))
        end
        l = m
        while l > 1
            sc = abs(H[l - 1, l - 1]) + abs(H[l, l])
            iszero(sc) && (sc = norm(@view H[1:m, 1:m]))
            if abs(H[l, l - 1]) <= tol * sc
                H[l, l - 1] = zero(Complex{T})
                break
            end
            l -= 1
        end
        if l == m
            m -= 1
            stag = 0
            continue
        end
        stag += 1
        mu = if stag % 10 == 0
            sm = abs(H[m, m - 1]) + (m >= 3 ? abs(H[m - 1, m - 2]) : zero(T))
            H[m, m] + Complex{T}(T(0.75) * sm, T(0.4375) * sm)
        elseif stag % 17 == 0
            H[m, m] + Complex{T}(-T(0.31) * abs(H[m, m - 1]), T(0.87) * abs(H[m, m - 1]))
        else
            _wilkinson_2x2(H[m - 1, m - 1], H[m - 1, m], H[m, m - 1], H[m, m])
        end
        c, s, _ = _givens_c(H[l, l] - mu, H[l + 1, l])
        _apply_givens_left!(H, l, l + 1, c, s, l, n)
        _apply_givens_right!(H, l, l + 1, c, s, 1, min(l + 2, m))
        _apply_givens_right!(Q, l, l + 1, c, s, 1, n)
        for k in (l + 1):(m - 1)
            c, s, r = _givens_c(H[k, k - 1], H[k + 1, k - 1])
            H[k, k - 1] = r
            H[k + 1, k - 1] = zero(Complex{T})
            _apply_givens_left!(H, k, k + 1, c, s, k, n)
            _apply_givens_right!(H, k, k + 1, c, s, 1, min(k + 2, m))
            _apply_givens_right!(Q, k, k + 1, c, s, 1, n)
        end
    end
    @inbounds for j in 1:(n - 1), i in (j + 1):n
        H[i, j] = zero(Complex{T})
    end
    vals = Complex{T}[H[i, i] for i in 1:n]
    return H, Q, vals
end

function _schur_right_vecs(S::Matrix{Complex{T}}, Q::Matrix{Complex{T}}) where {T<:AbstractFloat}
    n = size(S, 1)
    V = Matrix{Complex{T}}(undef, n, n)
    snorm = norm(S)
    iszero(snorm) && return copy(Q)
    tiny = eps(T) * snorm
    y = zeros(Complex{T}, n)
    for j in 1:n
        fill!(y, zero(Complex{T}))
        lam = S[j, j]
        y[j] = one(Complex{T})
        for i in (j - 1):-1:1
            rhs = zero(Complex{T})
            @inbounds for k in (i + 1):j
                rhs -= S[i, k] * y[k]
            end
            dv = S[i, i] - lam
            if abs(dv) <= tiny
                abs(rhs) <= tiny && continue
                dv = Complex{T}(tiny, zero(T))
            end
            y[i] = rhs / dv
            ny = abs(y[i])
            if ny > T(1e10)
                inv_ny = inv(ny)
                @inbounds for k in i:j
                    y[k] *= inv_ny
                end
            end
        end
        v = Q * y
        nv = norm(v)
        nv > zero(T) && (v ./= nv)
        @inbounds V[:, j] .= v
    end
    return V
end

"""
    generic_eigen(A::AbstractMatrix; vectors = true) -> (; values, vectors)

Compute eigenvalues and right eigenvectors of `A` in `Float32`, `Float64`,
`Double64`, or `BigFloat`.

```jldoctest
julia> using WaveBifurcations

julia> res = generic_eigen([0.0 -2.0; 2.0 0.0]);

julia> sort(imag.(res.values)) ≈ [-2.0, 2.0]
true
```
"""
function generic_eigen(A::AbstractMatrix{S}; vectors::Bool = true) where {S<:Number}
    T = _real_float_type(S)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Expected square matrix, got $(size(A))."))
    if n == 0
        return (; values = Complex{T}[], vectors = vectors ? Matrix{Complex{T}}(undef, 0, 0) : nothing)
    end
    if T === Float32 || T === Float64
        Ac = Matrix{Complex{T}}(A)
        if vectors
            F = eigen(Ac)
            return (; values = Vector{Complex{T}}(F.values), vectors = Matrix{Complex{T}}(F.vectors))
        else
            return (; values = Vector{Complex{T}}(eigvals(Ac)), vectors = nothing)
        end
    end
    S_schur, Q, vals = generic_schur(A)
    vecs = vectors ? _schur_right_vecs(S_schur, Q) : nothing
    return (; values = vals, vectors = vecs)
end

"""
    refine_eigenpair(A, λ0, v0; tol = nothing, maxiter = 25)

Refine a simple eigenpair `(λ0, v0)` of `A v = λ v` in arbitrary precision via
bordered Newton iteration ([Govaerts (2000)](@cite:Govaerts2000), Section 3.2).
Returns `(; eigenvalue, eigenvector, residual, iterations, converged)`.

```jldoctest
julia> using WaveBifurcations

julia> r = refine_eigenpair([1.0 2.0; 3.0 4.0], 5.37, ComplexF64[0.4, 0.9]);

julia> r.converged && r.residual < 1e-14
true
```
"""
function refine_eigenpair(
    A::AbstractMatrix{SA},
    λ0::Number,
    v0::AbstractVector{SV};
    tol::Union{Nothing,Real} = nothing,
    maxiter::Integer = 25,
) where {SA<:Number,SV<:Number}
    T = promote_type(_real_float_type(SA), _real_float_type(SV), _real_float_type(typeof(λ0)))
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Matrix A must be square."))
    length(v0) == n || throw(DimensionMismatch("Eigenvector length must match A."))
    mi = _check_pos_int("maxiter", maxiter)
    tv = tol === nothing ? T(32) * eps(T) : _check_pos_real(T, "tol", tol)

    Ac = Matrix{Complex{T}}(A)
    v = Vector{Complex{T}}(v0)
    nv = norm(v)
    (isfinite(nv) && nv > zero(T)) || throw(ArgumentError("Initial vector must be finite and nonzero."))
    v ./= nv
    w = copy(v)
    lam = Complex{T}(λ0)
    anorm = norm(Ac)

    M = Matrix{Complex{T}}(undef, n + 1, n + 1)
    rhs = Vector{Complex{T}}(undef, n + 1)
    res_norm = T(Inf)
    converged = false
    iters = 0
    for it in 1:mi
        iters = it
        r = Ac * v .- lam .* v
        denom = (anorm + abs(lam)) * norm(v)
        res_norm = iszero(denom) ? norm(r) : norm(r) / denom
        if res_norm <= tv && abs(dot(w, v) - one(Complex{T})) <= tv
            converged = true
            break
        end
        @inbounds for j in 1:n, i in 1:n
            M[i, j] = Ac[i, j] - (i == j ? lam : zero(Complex{T}))
        end
        @inbounds for i in 1:n
            M[i, n + 1] = -v[i]
            M[n + 1, i] = conj(w[i])
            rhs[i] = -r[i]
        end
        M[n + 1, n + 1] = zero(Complex{T})
        rhs[n + 1] = one(Complex{T}) - dot(w, v)
        F = lu(M; check = false)
        issuccess(F) || break
        d = F \ rhs
        @inbounds for i in 1:n
            v[i] += d[i]
        end
        lam += d[n + 1]
        (isfinite(lam) && all(isfinite, v)) || (res_norm = T(NaN); break)
    end
    nv = norm(v)
    if nv > zero(T) && isfinite(nv)
        v ./= nv
        denom = anorm + abs(lam)
        res_norm = iszero(denom) ? norm(Ac * v .- lam .* v) : norm(Ac * v .- lam .* v) / denom
        converged = res_norm <= tv
    else
        res_norm = T(Inf)
        converged = false
    end
    return (; eigenvalue = lam, eigenvector = v, residual = res_norm, iterations = iters, converged = converged)
end

# Generic-precision nullspace (works for Float32, Float64, Double64, BigFloat!)
"""
    generic_nullspace(A::AbstractMatrix; atol = nothing) -> Matrix

Compute an orthonormal basis for the right nullspace of `A` in `Float32`,
`Float64`, `Double64`, or `BigFloat`. Uses LAPACK `svd` for `Float32`/`Float64`
and Hermitian Schur on `Aᴴ A` (with rank-revealing pivoted QR polish) for
extended precision.

```jldoctest
julia> using WaveBifurcations

julia> K = generic_nullspace([1.0 2.0; 2.0 4.0]);

julia> size(K) == (2, 1) && maximum(abs, [1.0 2.0; 2.0 4.0] * K) < 1e-14
true
```
"""
function generic_nullspace(A::AbstractMatrix{S}; atol::Union{Nothing,Real} = nothing) where {S<:Number}
    m, n = size(A)
    T = _real_float_type(S)
    is_real = S <: Real
    anorm = norm(A)
    tol = atol === nothing ? T(max(m, n)) * sqrt(eps(T)) * max(anorm, one(T)) : T(atol)
    if n == 0
        return is_real ? Matrix{T}(undef, 0, 0) : Matrix{Complex{T}}(undef, 0, 0)
    end
    if iszero(anorm)
        return is_real ? Matrix{T}(I, n, n) : Matrix{Complex{T}}(I, n, n)
    end
    if T === Float32 || T === Float64
        F = svd(is_real ? Matrix{T}(A) : Matrix{Complex{T}}(A); full = true)
        r = count(>(tol), F.S)
        return Matrix(F.Vt[(r + 1):n, :]')
    end
    # Extended precision: compute symmetric/Hermitian Schur of G = Aᴴ A
    Ac = is_real ? Matrix{T}(A) : Matrix{Complex{T}}(A)
    G = Ac' * Ac
    G_sym = (G .+ G') ./ T(2)
    _, Q, vals = generic_schur(G_sym)
    rvals = real.(vals)
    perm = sortperm(rvals)
    # Nullspace vectors satisfy ‖A v‖ = sqrt(max(λ, 0)) <= tol
    cols = Int[]
    for idx in perm
        v = Q[:, idx]
        if norm(Ac * v) <= tol
            push!(cols, idx)
        end
    end
    k = length(cols)
    if is_real
        # Extract real orthonormal basis via modified Gram–Schmidt on real/imag parts
        B = Matrix{T}(undef, n, k)
        used = 0
        for idx in cols
            vc = Q[:, idx]
            vr = real.(vc)
            vi = imag.(vc)
            cand = norm(vr) >= norm(vi) ? vr : vi
            for j in 1:used
                cand .-= dot(@view(B[:, j]), cand) .* @view(B[:, j])
            end
            nc = norm(cand)
            if nc > T(10) * eps(T)
                used += 1
                B[:, used] .= cand ./ nc
            end
        end
        return B[:, 1:used]
    else
        return Q[:, cols]
    end
end

"""
    bordered_complex_solve(A, b, c, d, f, g) -> (x, y)

Solve the `(n + k) × (n + k)` complex (or real) bordered linear system
`[A b; cᴴ d] [x; y] = [f; g]` in generic precision using LU factorization with
partial pivoting (and iterative refinement when `T` is extended precision).

```jldoctest
julia> using WaveBifurcations

julia> x, y = bordered_complex_solve([0.0 0.0; 0.0 1.0], [1.0, 0.0], [1.0, 0.0], 0.0, [0.0, 2.0], 3.0);

julia> x ≈ [3.0, 2.0] && y ≈ 0.0
true
```
"""
function bordered_complex_solve(
    A::AbstractMatrix{SA},
    b::AbstractVecOrMat{SB},
    c::AbstractVecOrMat{SC},
    d::Union{Number,AbstractMatrix},
    f::AbstractVector{SF},
    g::Union{Number,AbstractVector},
) where {SA<:Number,SB<:Number,SC<:Number,SF<:Number}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Matrix A must be square."))
    is_vec = b isa AbstractVector
    k = is_vec ? 1 : size(b, 2)
    T = promote_type(_real_float_type(SA), _real_float_type(SB), _real_float_type(SC),
                     _real_float_type(SF), _real_float_type(typeof(d)), _real_float_type(typeof(g)))
    is_complex = (SA <: Complex) || (SB <: Complex) || (SC <: Complex) ||
                 (SF <: Complex) || (d isa Complex) || (eltype(d) <: Complex) ||
                 (g isa Complex) || (eltype(g) <: Complex)
    E = is_complex ? Complex{T} : T

    M = zeros(E, n + k, n + k)
    rhs = zeros(E, n + k)
    M[1:n, 1:n] .= E.(A)
    if is_vec
        M[1:n, n + 1] .= E.(b)
        M[n + 1, 1:n] .= conj.(E.(c))
        M[n + 1, n + 1] = E(d)
        rhs[1:n] .= E.(f)
        rhs[n + 1] = E(g)
    else
        M[1:n, (n + 1):(n + k)] .= E.(b)
        M[(n + 1):(n + k), 1:n] .= adjoint(E.(c))
        M[(n + 1):(n + k), (n + 1):(n + k)] .= E.(d)
        rhs[1:n] .= E.(f)
        rhs[(n + 1):(n + k)] .= E.(g)
    end
    F = lu(M; check = false)
    issuccess(F) || throw(BifurcationConvergenceError{T}(
        :bordered_complex_solve, :singular,
        "Bordered matrix is singular.", 0, T(Inf),
    ))
    sol = F \ rhs
    # One step of iterative refinement for high precision
    r = rhs .- M * sol
    if norm(r) > zero(T)
        sol .+= F \ r
    end
    x = sol[1:n]
    y = is_vec ? sol[n + 1] : sol[(n + 1):(n + k)]
    return x, y
end

# --- Bialternate matrix products (Govaerts 2000 Section 4.4, Kuznetsov 2023 Section 10.2.2) ---

"""
    bialternate_product(A::AbstractMatrix, B::AbstractMatrix) -> Matrix

Compute the bialternate matrix product `A ⊙ B` of two `n × n` matrices `A` and
`B` (dimension `m × m` with `m = n(n − 1) / 2`), indexed by ordered pairs
`(p, q)` with `2 ⩽ p ⩽ n`, `1 ⩽ q ⩽ p − 1`, following
[Govaerts (2000)](@cite:Govaerts2000), Section 4.4.4, pp. 82–85, and
[Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 10.2.2:

```text
(A ⊙ B)[(p,q), (r,s)] = (1/2) (A[p,r] B[q,s] − A[p,s] B[q,r]
                             + B[p,r] A[q,s] − B[p,s] A[q,r]).
```

```jldoctest
julia> using WaveBifurcations

julia> A = [0.0 -2.0; 2.0 0.0];

julia> bialternate_identity_product(A) == reshape([0.0], 1, 1)
true
```
"""
function bialternate_product(A::AbstractMatrix{SA}, B::AbstractMatrix{SB}) where {SA<:Number,SB<:Number}
    n = size(A, 1)
    size(A) == (n, n) && size(B) == (n, n) ||
        throw(DimensionMismatch("Expected matching square matrices for bialternate product."))
    T = promote_type(SA, SB)
    E = T <: Integer ? Float64 : T
    m = (n * (n - 1)) ÷ 2
    M = zeros(E, m, m)
    m == 0 && return M
    half = inv(E(2))
    row = 0
    for p in 2:n
        for q in 1:(p - 1)
            row += 1
            col = 0
            for r in 2:n
                for s in 1:(r - 1)
                    col += 1
                    @inbounds M[row, col] = half * (
                        E(A[p, r]) * E(B[q, s]) - E(A[p, s]) * E(B[q, r]) +
                        E(B[p, r]) * E(A[q, s]) - E(B[p, s]) * E(A[q, r])
                    )
                end
            end
        end
    end
    return M
end

"""
    bialternate_identity_product(A::AbstractMatrix) -> Matrix

Compute the Hopf test matrix `2 A ⊙ I` of dimension `m × m` (`m = n(n − 1) / 2`),
whose eigenvalues are all pairwise sums `λ_i + λ_j` (`1 ⩽ j < i ⩽ n`) of the
eigenvalues of `A` ([Govaerts (2000)](@cite:Govaerts2000), Proposition 4.4.3,
p. 84; [Kuznetsov (2023)](@cite:Kuznetsov2023a), Theorem 10.1).

```jldoctest
julia> using WaveBifurcations

julia> A = [1.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 4.0];

julia> sort(real.(generic_eigen(bialternate_identity_product(A)).values)) ≈ [3.0, 5.0, 6.0]
true
```
"""
function bialternate_identity_product(A::AbstractMatrix{S}) where {S<:Number}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Expected square matrix, got $(size(A))."))
    E = S <: Integer ? Float64 : S
    m = (n * (n - 1)) ÷ 2
    M = zeros(E, m, m)
    m == 0 && return M
    row = 0
    for p in 2:n
        for q in 1:(p - 1)
            row += 1
            col = 0
            for r in 2:n
                for s in 1:(r - 1)
                    col += 1
                    val = zero(E)
                    if r == p && s == q
                        val = E(A[p, p]) + E(A[q, q])
                    elseif r == p
                        val = E(A[q, s])
                    elseif s == q
                        val = E(A[p, r])
                    elseif r == q
                        val = -E(A[p, s])
                    elseif s == p
                        val = -E(A[q, r])
                    end
                    @inbounds M[row, col] = val
                end
            end
        end
    end
    return M
end

"""
    bialternate_square_product(A::AbstractMatrix) -> Matrix

Compute the bialternate self-product `A ⊙ A` of dimension `m × m`
(`m = n(n − 1) / 2`), whose eigenvalues are all pairwise products `μ_i μ_j`
(`1 ⩽ j < i ⩽ n`) of the eigenvalues of `A` ([Govaerts (2000)](@cite:Govaerts2000),
Section 4.4.4; [Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 10.4.1).
Its determinant `det(A ⊙ A − I)` detects Neimark–Sacker bifurcations of
discrete maps (`μ_1 μ_2 = 1`).

```jldoctest
julia> using WaveBifurcations

julia> θ = 0.7; A = [cos(θ) -sin(θ); sin(θ) cos(θ)];

julia> abs(bialternate_square_product(A)[1, 1] - 1.0) < 1e-15
true
```
"""
function bialternate_square_product(A::AbstractMatrix{S}) where {S<:Number}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Expected square matrix, got $(size(A))."))
    E = S <: Integer ? Float64 : S
    m = (n * (n - 1)) ÷ 2
    M = zeros(E, m, m)
    m == 0 && return M
    row = 0
    for p in 2:n
        for q in 1:(p - 1)
            row += 1
            col = 0
            for r in 2:n
                for s in 1:(r - 1)
                    col += 1
                    @inbounds M[row, col] = E(A[p, r]) * E(A[q, s]) - E(A[p, s]) * E(A[q, r])
                end
            end
        end
    end
    return M
end
