# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Exact higher-order directional Taylor-jet automatic differentiation engine
# for Jacobians, parameter derivatives, and symmetric multilinear forms
# B = D²f, C = D³f, D = D⁴f, E = D⁵f on real and complex vectors across
# Float32, Float64, Double64, and BigFloat.

export evaluate_rhs, evaluate_state_jacobian, evaluate_param_jacobian,
       evaluate_jvp_state, evaluate_adjoint_state,
       multilinear_B, multilinear_C, multilinear_D, multilinear_E,
       mixed_df_du_dalpha, mixed_d2f_du2_dalpha, mixed_d2f_dalpha2,
       exact_directional_derivative

# --- Callback resolution across system types ---

@inline _rhs_fn(sys::BifurcationSystem) = sys.rhs
@inline _rhs_fn(sys::DiscreteMapSystem) = sys.map
@inline _rhs_fn(sys::SpatialDynamicsSystem) = sys.rhs
@inline _rhs_fn(sys::EquivariantPDESystem) = sys.rhs

@inline _jac_fn(sys::BifurcationSystem) = sys.jacobian
@inline _jac_fn(sys::DiscreteMapSystem) = sys.jacobian
@inline _jac_fn(sys::SpatialDynamicsSystem) = sys.jacobian
@inline _jac_fn(sys::EquivariantPDESystem) = sys.jacobian

@inline _pjac_fn(sys::BifurcationSystem) = sys.param_jacobian
@inline _pjac_fn(sys::DiscreteMapSystem) = sys.param_jacobian
@inline _pjac_fn(sys::SpatialDynamicsSystem) = sys.param_jacobian
@inline _pjac_fn(sys::EquivariantPDESystem) = sys.param_jacobian

@inline _B_fn(sys::BifurcationSystem) = sys.B
@inline _B_fn(sys::DiscreteMapSystem) = sys.B
@inline _B_fn(sys::AbstractBifurcationSystem) = nothing

@inline _C_fn(sys::BifurcationSystem) = sys.C
@inline _C_fn(sys::DiscreteMapSystem) = sys.C
@inline _C_fn(sys::AbstractBifurcationSystem) = nothing

@inline _D_fn(sys::BifurcationSystem) = sys.D
@inline _D_fn(sys::DiscreteMapSystem) = sys.D
@inline _D_fn(sys::AbstractBifurcationSystem) = nothing

@inline _E_fn(sys::BifurcationSystem) = sys.E
@inline _E_fn(sys::DiscreteMapSystem) = sys.E
@inline _E_fn(sys::AbstractBifurcationSystem) = nothing

"""
    evaluate_rhs(sys::AbstractBifurcationSystem, u, α) -> Vector

Evaluate the defining vector field `f(u, α)` (or map `G(u, α)`) at state `u`
and parameter vector `α`, validating dimensions and preserving precision.

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [u[1]^2 - α[1]]; state_dim = 1, param_dim = 1);

julia> evaluate_rhs(sys, [2.0], [1.0])
1-element Vector{Float64}:
 3.0
```
"""
function evaluate_rhs(sys::AbstractBifurcationSystem, u::AbstractVector, α::AbstractVector)
    length(u) == state_dimension(sys) ||
        throw(DimensionMismatch("Expected state of length $(state_dimension(sys)), got $(length(u))."))
    length(α) == param_dimension(sys) ||
        throw(DimensionMismatch("Expected parameter vector of length $(param_dimension(sys)), got $(length(α))."))
    y = _rhs_fn(sys)(u, α)
    length(y) == state_dimension(sys) ||
        throw(DimensionMismatch("System callback returned vector of length $(length(y)), expected $(state_dimension(sys))."))
    return collect(y)
end

# --- Univariate exact Taylor-jet ray evaluator ---

"""
    exact_directional_derivative(f, u, v, order) -> Vector

Evaluate the exact `order`-th directional derivative `D^k f(u)[v, …, v]` (`k = order`)
using `WaveContinuation.ContinuationJet` series arithmetic
([Hairer, Nørsett and Wanner (1993)](@cite:Hairer1993a), pp. 47–49), achieving
full floating-point precision in `Float32`, `Float64`, `Double64`, and `BigFloat`.

```jldoctest
julia> using WaveBifurcations

julia> d5 = exact_directional_derivative(u -> [sin(u[1])], [0.0], [2.0], 5);

julia> abs(d5[1] - 32.0) < 1e-14
true
```
"""
function exact_directional_derivative(f, u::AbstractVector, v::AbstractVector, order::Integer)
    k = _check_pos_int("order", order; min_val = 0)
    n = length(u)
    length(v) == n || throw(DimensionMismatch("Direction length $(length(v)) must match state length $n."))
    T = promote_type(_real_float_type(u), _real_float_type(v))
    E = (eltype(u) <: Complex || eltype(v) <: Complex) ? Complex{T} : T
    if k == 0
        y0 = f(E.(u))
        return E[E(x) for x in y0]
    end
    uj = ContinuationJet{E}[ContinuationJet(E(u[i]), E(v[i]), k) for i in 1:n]
    yj = f(uj)
    fac = E(factorial(k))
    return E[fac * jet_coeff(yj[i], k) for i in eachindex(yj)]
end

# Evaluate a k-th directional derivative along a real direction in state u at fixed α
function _ray_u(sys::AbstractBifurcationSystem, u::AbstractVector{T}, α::AbstractVector{T},
                v::AbstractVector{T}, order::Int) where {T<:AbstractFloat}
    n = length(u)
    uj = ContinuationJet{T}[ContinuationJet(u[i], v[i], order) for i in 1:n]
    αj = ContinuationJet{T}[ContinuationJet(α[j], order) for j in eachindex(α)]
    yj = _rhs_fn(sys)(uj, αj)
    fac = T(factorial(order))
    return T[fac * jet_coeff(yj[i], order) for i in 1:n]
end

# Evaluate a k-th directional derivative along a joint real direction (v, w) in (u, α)
function _ray_ua(sys::AbstractBifurcationSystem, u::AbstractVector{T}, α::AbstractVector{T},
                 v::AbstractVector{T}, w::AbstractVector{T}, order::Int) where {T<:AbstractFloat}
    n = length(u)
    m = length(α)
    uj = ContinuationJet{T}[ContinuationJet(u[i], v[i], order) for i in 1:n]
    αj = ContinuationJet{T}[ContinuationJet(α[j], w[j], order) for j in 1:m]
    yj = _rhs_fn(sys)(uj, αj)
    fac = T(factorial(order))
    return T[fac * jet_coeff(yj[i], order) for i in 1:n]
end

# --- Exact Jacobians, JVP, and Adjoint ---

"""
    evaluate_jvp_state(sys, u, α, v) -> Vector

Evaluate the exact directional state derivative `f_u(u, α) v` using the user
callback `jvp` or `jacobian` when supplied, otherwise an order-1
`ContinuationJet` forward evaluation (expanded by linearity for complex `v`).

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [u[1]^2 - α[1]]; state_dim = 1, param_dim = 1);

julia> evaluate_jvp_state(sys, [3.0], [0.0], [2.0])
1-element Vector{Float64}:
 12.0
```
"""
function evaluate_jvp_state(sys::AbstractBifurcationSystem, u::AbstractVector,
                            α::AbstractVector, v::AbstractVector)
    T = _promote_float_type(u, α, v)
    ur = _as_float_vec(T, u)
    αr = _as_float_vec(T, α)
    if eltype(v) <: Complex
        vr = T[real(x) for x in v]
        vi = T[imag(x) for x in v]
        jr = evaluate_jvp_state(sys, ur, αr, vr)
        ji = iszero(norm(vi)) ? zeros(T, length(ur)) : evaluate_jvp_state(sys, ur, αr, vi)
        return Complex{T}[Complex{T}(jr[i], ji[i]) for i in eachindex(jr)]
    end
    vr = _as_float_vec(T, v)
    if (sys isa BifurcationSystem || sys isa EquivariantPDESystem) && sys.jvp !== nothing
        return _as_float_vec(T, sys.jvp(ur, αr, vr))
    end
    jfn = _jac_fn(sys)
    if jfn !== nothing
        return _as_float_vec(T, jfn(ur, αr) * vr)
    end
    return _ray_u(sys, ur, αr, vr, 1)
end

"""
    evaluate_state_jacobian(sys, u, α) -> Matrix

Evaluate the exact `n × n` state Jacobian `D_u f(u, α)` using `sys.jacobian`
when supplied or column-wise order-1 `ContinuationJet` differentiation.

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [u[1]^2 + u[2], u[1] * u[2]]; state_dim = 2, param_dim = 1);

julia> evaluate_state_jacobian(sys, [2.0, 3.0], [0.0])
2×2 Matrix{Float64}:
 4.0  1.0
 3.0  2.0
```
"""
function evaluate_state_jacobian(sys::AbstractBifurcationSystem, u::AbstractVector, α::AbstractVector)
    T = _promote_float_type(u, α)
    ur = _as_float_vec(T, u)
    αr = _as_float_vec(T, α)
    n = state_dimension(sys)
    jfn = _jac_fn(sys)
    if jfn !== nothing
        return Matrix{T}(jfn(ur, αr))
    end
    J = Matrix{T}(undef, n, n)
    ej = zeros(T, n)
    for j in 1:n
        ej[j] = one(T)
        J[:, j] .= _ray_u(sys, ur, αr, ej, 1)
        ej[j] = zero(T)
    end
    return J
end

"""
    evaluate_adjoint_state(sys, u, α, w) -> Vector

Evaluate the adjoint action `f_u(u, α)ᴴ w` (or transpose `f_u(u, α)ᵀ w` for real
`w`), using `sys.adjoint` when supplied or `evaluate_state_jacobian(sys, u, α)' * w`.

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [u[1]^2 + u[2], u[1] * u[2]]; state_dim = 2, param_dim = 1);

julia> evaluate_adjoint_state(sys, [2.0, 3.0], [0.0], [1.0, 0.0])
2-element Vector{Float64}:
 4.0
 1.0
```
"""
function evaluate_adjoint_state(sys::AbstractBifurcationSystem, u::AbstractVector,
                                α::AbstractVector, w::AbstractVector)
    T = _promote_float_type(u, α, w)
    ur = _as_float_vec(T, u)
    αr = _as_float_vec(T, α)
    if sys isa BifurcationSystem && sys.adjoint !== nothing
        if eltype(w) <: Complex
            wr = T[real(x) for x in w]
            wi = T[imag(x) for x in w]
            ar = _as_float_vec(T, sys.adjoint(ur, αr, wr))
            ai = _as_float_vec(T, sys.adjoint(ur, αr, wi))
            return Complex{T}[Complex{T}(ar[i], ai[i]) for i in eachindex(ar)]
        end
        return _as_float_vec(T, sys.adjoint(ur, αr, _as_float_vec(T, w)))
    end
    J = evaluate_state_jacobian(sys, ur, αr)
    return eltype(w) <: Complex ? Matrix{Complex{T}}(J)' * Complex{T}.(w) : transpose(J) * _as_float_vec(T, w)
end

"""
    evaluate_param_jacobian(sys, u, α) -> Matrix
    evaluate_param_jacobian(sys, u, α, j::Integer) -> Vector

Evaluate the exact `n × m` parameter Jacobian `D_α f(u, α)` or its `j`-th column
`∂f/∂α_j(u, α)` via order-1 `ContinuationJet` differentiation.

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [α[1] * u[1] + 2α[2]]; state_dim = 1, param_dim = 2);

julia> evaluate_param_jacobian(sys, [3.0], [1.0, 0.0])
1×2 Matrix{Float64}:
 3.0  2.0
```
"""
function evaluate_param_jacobian(sys::AbstractBifurcationSystem, u::AbstractVector, α::AbstractVector)
    T = _promote_float_type(u, α)
    ur = _as_float_vec(T, u)
    αr = _as_float_vec(T, α)
    n = state_dimension(sys)
    m = param_dimension(sys)
    pfn = _pjac_fn(sys)
    if pfn !== nothing
        P = pfn(ur, αr)
        return P isa AbstractVector ? reshape(T.(P), n, 1) : Matrix{T}(P)
    end
    P = Matrix{T}(undef, n, m)
    z = zeros(T, n)
    ej = zeros(T, m)
    for j in 1:m
        ej[j] = one(T)
        P[:, j] .= _ray_ua(sys, ur, αr, z, ej, 1)
        ej[j] = zero(T)
    end
    return P
end

function evaluate_param_jacobian(sys::AbstractBifurcationSystem, u::AbstractVector,
                                 α::AbstractVector, j::Integer)
    T = _promote_float_type(u, α)
    ur = _as_float_vec(T, u)
    αr = _as_float_vec(T, α)
    m = param_dimension(sys)
    idx = _check_param_index(m, j)
    pfn = _pjac_fn(sys)
    if pfn !== nothing
        P = pfn(ur, αr)
        return P isa AbstractVector ? _as_float_vec(T, P) : _as_float_vec(T, @view P[:, idx])
    end
    ej = zeros(T, m)
    ej[idx] = one(T)
    return _ray_ua(sys, ur, αr, zeros(T, state_dimension(sys)), ej, 1)
end

# --- Real symmetric multilinear polarization (exact, dyadic rational weights) ---

function _B_real(sys::AbstractBifurcationSystem, u::Vector{T}, α::Vector{T},
                 v1::Vector{T}, v2::Vector{T}) where {T<:AbstractFloat}
    bfn = _B_fn(sys)
    bfn !== nothing && return _as_float_vec(T, bfn(u, α, v1, v2))
    (iszero(norm(v1)) || iszero(norm(v2))) && return zeros(T, length(u))
    if v1 === v2 || v1 == v2
        return _ray_u(sys, u, α, v1, 2)
    end
    # B(v1, v2) = (1/4) (B(v1 + v2, v1 + v2) - B(v1 - v2, v1 - v2))
    gp = _ray_u(sys, u, α, v1 .+ v2, 2)
    gm = _ray_u(sys, u, α, v1 .- v2, 2)
    return (gp .- gm) ./ T(4)
end

function _C_real(sys::AbstractBifurcationSystem, u::Vector{T}, α::Vector{T},
                 v1::Vector{T}, v2::Vector{T}, v3::Vector{T}) where {T<:AbstractFloat}
    cfn = _C_fn(sys)
    cfn !== nothing && return _as_float_vec(T, cfn(u, α, v1, v2, v3))
    (iszero(norm(v1)) || iszero(norm(v2)) || iszero(norm(v3))) && return zeros(T, length(u))
    if (v1 === v2 || v1 == v2) && (v2 === v3 || v2 == v3)
        return _ray_u(sys, u, α, v1, 3)
    end
    if v1 === v2 || v1 == v2
        # C(a, a, b) = (g(a+b) - g(a-b) - 2 g(b)) / 6
        gp = _ray_u(sys, u, α, v1 .+ v3, 3)
        gm = _ray_u(sys, u, α, v1 .- v3, 3)
        gb = _ray_u(sys, u, α, v3, 3)
        return (gp .- gm .- T(2) .* gb) ./ T(6)
    elseif v1 === v3 || v1 == v3
        return _C_real(sys, u, α, v1, v1, v2)
    elseif v2 === v3 || v2 == v3
        return _C_real(sys, u, α, v2, v2, v1)
    end
    # C(a, b, c) = (g(a+b+c) - g(a+b-c) - g(a-b+c) + g(a-b-c)) / 24
    g1 = _ray_u(sys, u, α, v1 .+ v2 .+ v3, 3)
    g2 = _ray_u(sys, u, α, v1 .+ v2 .- v3, 3)
    g3 = _ray_u(sys, u, α, v1 .- v2 .+ v3, 3)
    g4 = _ray_u(sys, u, α, v1 .- v2 .- v3, 3)
    return (g1 .- g2 .- g3 .+ g4) ./ T(24)
end

function _D_real(sys::AbstractBifurcationSystem, u::Vector{T}, α::Vector{T},
                 v1::Vector{T}, v2::Vector{T}, v3::Vector{T}, v4::Vector{T}) where {T<:AbstractFloat}
    dfn = _D_fn(sys)
    dfn !== nothing && return _as_float_vec(T, dfn(u, α, v1, v2, v3, v4))
    (iszero(norm(v1)) || iszero(norm(v2)) || iszero(norm(v3)) || iszero(norm(v4))) && return zeros(T, length(u))
    if (v1 === v2 || v1 == v2) && (v2 === v3 || v2 == v3) && (v3 === v4 || v3 == v4)
        return _ray_u(sys, u, α, v1, 4)
    end
    # Exact signed polarization: D(v1,v2,v3,v4) = (1/192) ∑_{s2,s3,s4∈{±1}} s2*s3*s4 * g4(v1 + s2*v2 + s3*v3 + s4*v4)
    acc = zeros(T, length(u))
    dir = Vector{T}(undef, length(u))
    for s2 in (one(T), -one(T)), s3 in (one(T), -one(T)), s4 in (one(T), -one(T))
        sgn = s2 * s3 * s4
        @inbounds for i in eachindex(dir)
            dir[i] = v1[i] + s2 * v2[i] + s3 * v3[i] + s4 * v4[i]
        end
        g = _ray_u(sys, u, α, dir, 4)
        @inbounds for i in eachindex(acc)
            acc[i] += sgn * g[i]
        end
    end
    return acc ./ T(192)
end

function _E_real(sys::AbstractBifurcationSystem, u::Vector{T}, α::Vector{T},
                 v1::Vector{T}, v2::Vector{T}, v3::Vector{T}, v4::Vector{T}, v5::Vector{T}) where {T<:AbstractFloat}
    efn = _E_fn(sys)
    efn !== nothing && return _as_float_vec(T, efn(u, α, v1, v2, v3, v4, v5))
    (iszero(norm(v1)) || iszero(norm(v2)) || iszero(norm(v3)) || iszero(norm(v4)) || iszero(norm(v5))) &&
        return zeros(T, length(u))
    if (v1 === v2 || v1 == v2) && (v2 === v3 || v2 == v3) &&
       (v3 === v4 || v3 == v4) && (v4 === v5 || v4 == v5)
        return _ray_u(sys, u, α, v1, 5)
    end
    # Exact signed polarization: E(v1..v5) = (1/1920) ∑_{s2..s5∈{±1}} (s2*s3*s4*s5) * g5(v1 + ∑ s_k v_k)
    acc = zeros(T, length(u))
    dir = Vector{T}(undef, length(u))
    for s2 in (one(T), -one(T)), s3 in (one(T), -one(T)),
        s4 in (one(T), -one(T)), s5 in (one(T), -one(T))
        sgn = s2 * s3 * s4 * s5
        @inbounds for i in eachindex(dir)
            dir[i] = v1[i] + s2 * v2[i] + s3 * v3[i] + s4 * v4[i] + s5 * v5[i]
        end
        g = _ray_u(sys, u, α, dir, 5)
        @inbounds for i in eachindex(acc)
            acc[i] += sgn * g[i]
        end
    end
    return acc ./ T(1920)
end

# --- Complex-extension helpers via exact real multilinearity ---

@inline function _split_ri(::Type{T}, v::AbstractVector) where {T<:AbstractFloat}
    if eltype(v) <: Complex
        return (T[real(x) for x in v], T[imag(x) for x in v], true)
    else
        return (T[T(x) for x in v], zeros(T, length(v)), false)
    end
end

@inline function _is_conj_pair(a_re, a_im, b_re, b_im)
    n = length(a_re)
    for i in 1:n
        (a_re[i] == b_re[i] && a_im[i] == -b_im[i]) || return false
    end
    return true
end

"""
    multilinear_B(sys, u, α, v1, v2) -> Vector

Evaluate the exact symmetric second directional derivative `B(v1, v2) = D²f(u, α)[v1, v2]`
using exact polarized `ContinuationJet` differentiation (with real multilinearity
for complex vectors `v1, v2`), achieving full working precision in `Float32`,
`Float64`, `Double64`, and `BigFloat`.

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [u[1]^2 * u[2], u[2]^2]; state_dim = 2, param_dim = 1);

julia> multilinear_B(sys, [2.0, 3.0], [0.0], [1.0, 0.0], [0.0, 1.0]) ≈ [4.0, 0.0]
true
```
"""
function multilinear_B(sys::AbstractBifurcationSystem, u::AbstractVector, α::AbstractVector,
                       v1::AbstractVector, v2::AbstractVector)
    T = _promote_float_type(u, α, v1, v2)
    ur = _as_float_vec(T, u)
    αr = _as_float_vec(T, α)
    is_c = (eltype(v1) <: Complex) || (eltype(v2) <: Complex)
    if !is_c
        return _B_real(sys, ur, αr, _as_float_vec(T, v1), _as_float_vec(T, v2))
    end
    x1, y1, _ = _split_ri(T, v1)
    x2, y2, _ = _split_ri(T, v2)
    if _is_conj_pair(x1, y1, x2, y2)
        # B(q, q̄) = B(x, x) + B(y, y) (purely real!)
        r = _B_real(sys, ur, αr, x1, x1) .+ _B_real(sys, ur, αr, y1, y1)
        return Complex{T}.(r)
    end
    if x1 == x2 && y1 == y2
        # B(q, q) = (B(x, x) - B(y, y)) + 2 i B(x, y)
        re = _B_real(sys, ur, αr, x1, x1) .- _B_real(sys, ur, αr, y1, y1)
        im = T(2) .* _B_real(sys, ur, αr, x1, y1)
        return Complex{T}[Complex{T}(re[i], im[i]) for i in eachindex(re)]
    end
    re = _B_real(sys, ur, αr, x1, x2) .- _B_real(sys, ur, αr, y1, y2)
    im = _B_real(sys, ur, αr, x1, y2) .+ _B_real(sys, ur, αr, y1, x2)
    return Complex{T}[Complex{T}(re[i], im[i]) for i in eachindex(re)]
end

"""
    multilinear_C(sys, u, α, v1, v2, v3) -> Vector

Evaluate the exact symmetric third directional derivative
`C(v1, v2, v3) = D³f(u, α)[v1, v2, v3]` via exact polarized `ContinuationJet`
differentiation across real and complex directions.

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [u[1]^3]; state_dim = 1, param_dim = 1);

julia> multilinear_C(sys, [0.0], [0.0], [1.0], [1.0], [1.0]) ≈ [6.0]
true
```
"""
function multilinear_C(sys::AbstractBifurcationSystem, u::AbstractVector, α::AbstractVector,
                       v1::AbstractVector, v2::AbstractVector, v3::AbstractVector)
    T = _promote_float_type(u, α, v1, v2, v3)
    ur = _as_float_vec(T, u)
    αr = _as_float_vec(T, α)
    is_c = (eltype(v1) <: Complex) || (eltype(v2) <: Complex) || (eltype(v3) <: Complex)
    if !is_c
        return _C_real(sys, ur, αr, _as_float_vec(T, v1), _as_float_vec(T, v2), _as_float_vec(T, v3))
    end
    x1, y1, _ = _split_ri(T, v1)
    x2, y2, _ = _split_ri(T, v2)
    x3, y3, _ = _split_ri(T, v3)
    # Fast exact path for C(q, q, q̄) = (C(x,x,x) + C(x,y,y)) + i (C(x,x,y) + C(y,y,y))
    if x1 == x2 && y1 == y2 && _is_conj_pair(x1, y1, x3, y3)
        re = _C_real(sys, ur, αr, x1, x1, x1) .+ _C_real(sys, ur, αr, x1, y1, y1)
        im = _C_real(sys, ur, αr, x1, x1, y1) .+ _C_real(sys, ur, αr, y1, y1, y1)
        return Complex{T}[Complex{T}(re[i], im[i]) for i in eachindex(re)]
    end
    # General 3-linear real/imag expansion
    parts = ((x1, y1), (x2, y2), (x3, y3))
    re = zeros(T, length(ur))
    im = zeros(T, length(ur))
    for i1 in 0:1, i2 in 0:1, i3 in 0:1
        w1 = parts[1][i1 + 1]
        w2 = parts[2][i2 + 1]
        w3 = parts[3][i3 + 1]
        (iszero(norm(w1)) || iszero(norm(w2)) || iszero(norm(w3))) && continue
        c = _C_real(sys, ur, αr, w1, w2, w3)
        k = i1 + i2 + i3
        if k == 0
            re .+= c
        elseif k == 1
            im .+= c
        elseif k == 2
            re .-= c
        else
            im .-= c
        end
    end
    return Complex{T}[Complex{T}(re[i], im[i]) for i in eachindex(re)]
end

"""
    multilinear_D(sys, u, α, v1, v2, v3, v4) -> Vector

Evaluate the exact symmetric fourth directional derivative
`D(v1, v2, v3, v4) = D⁴f(u, α)[v1, v2, v3, v4]` via exact polarized
`ContinuationJet` differentiation across real and complex directions.

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [u[1]^4]; state_dim = 1, param_dim = 1);

julia> multilinear_D(sys, [0.0], [0.0], [1.0], [1.0], [1.0], [1.0]) ≈ [24.0]
true
```
"""
function multilinear_D(sys::AbstractBifurcationSystem, u::AbstractVector, α::AbstractVector,
                       v1::AbstractVector, v2::AbstractVector,
                       v3::AbstractVector, v4::AbstractVector)
    T = _promote_float_type(u, α, v1, v2, v3, v4)
    ur = _as_float_vec(T, u)
    αr = _as_float_vec(T, α)
    is_c = (eltype(v1) <: Complex) || (eltype(v2) <: Complex) ||
           (eltype(v3) <: Complex) || (eltype(v4) <: Complex)
    if !is_c
        return _D_real(sys, ur, αr, _as_float_vec(T, v1), _as_float_vec(T, v2),
                       _as_float_vec(T, v3), _as_float_vec(T, v4))
    end
    x1, y1, _ = _split_ri(T, v1)
    x2, y2, _ = _split_ri(T, v2)
    x3, y3, _ = _split_ri(T, v3)
    x4, y4, _ = _split_ri(T, v4)
    # Fast exact path for D(q, q, q, q̄) = (D(x^4) - D(y^4)) + 2 i (D(x^3 y) + D(x y^3))
    if x1 == x2 && y1 == y2 && x1 == x3 && y1 == y3 && _is_conj_pair(x1, y1, x4, y4)
        re = _D_real(sys, ur, αr, x1, x1, x1, x1) .- _D_real(sys, ur, αr, y1, y1, y1, y1)
        im = T(2) .* (_D_real(sys, ur, αr, x1, x1, x1, y1) .+ _D_real(sys, ur, αr, x1, y1, y1, y1))
        return Complex{T}[Complex{T}(re[i], im[i]) for i in eachindex(re)]
    end
    parts = ((x1, y1), (x2, y2), (x3, y3), (x4, y4))
    re = zeros(T, length(ur))
    im = zeros(T, length(ur))
    for i1 in 0:1, i2 in 0:1, i3 in 0:1, i4 in 0:1
        w1 = parts[1][i1 + 1]
        w2 = parts[2][i2 + 1]
        w3 = parts[3][i3 + 1]
        w4 = parts[4][i4 + 1]
        (iszero(norm(w1)) || iszero(norm(w2)) || iszero(norm(w3)) || iszero(norm(w4))) && continue
        d = _D_real(sys, ur, αr, w1, w2, w3, w4)
        k = (i1 + i2 + i3 + i4) % 4
        if k == 0
            re .+= d
        elseif k == 1
            im .+= d
        elseif k == 2
            re .-= d
        else
            im .-= d
        end
    end
    return Complex{T}[Complex{T}(re[i], im[i]) for i in eachindex(re)]
end

"""
    multilinear_E(sys, u, α, v1, v2, v3, v4, v5) -> Vector

Evaluate the exact symmetric fifth directional derivative
`E(v1, v2, v3, v4, v5) = D⁵f(u, α)[v1, v2, v3, v4, v5]` via exact polarized
`ContinuationJet` differentiation across real and complex directions.

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [u[1]^5]; state_dim = 1, param_dim = 1);

julia> multilinear_E(sys, [0.0], [0.0], [1.0], [1.0], [1.0], [1.0], [1.0]) ≈ [120.0]
true
```
"""
function multilinear_E(sys::AbstractBifurcationSystem, u::AbstractVector, α::AbstractVector,
                       v1::AbstractVector, v2::AbstractVector, v3::AbstractVector,
                       v4::AbstractVector, v5::AbstractVector)
    T = _promote_float_type(u, α, v1, v2, v3, v4, v5)
    ur = _as_float_vec(T, u)
    αr = _as_float_vec(T, α)
    is_c = (eltype(v1) <: Complex) || (eltype(v2) <: Complex) || (eltype(v3) <: Complex) ||
           (eltype(v4) <: Complex) || (eltype(v5) <: Complex)
    if !is_c
        return _E_real(sys, ur, αr, _as_float_vec(T, v1), _as_float_vec(T, v2),
                       _as_float_vec(T, v3), _as_float_vec(T, v4), _as_float_vec(T, v5))
    end
    x1, y1, _ = _split_ri(T, v1)
    x2, y2, _ = _split_ri(T, v2)
    x3, y3, _ = _split_ri(T, v3)
    x4, y4, _ = _split_ri(T, v4)
    x5, y5, _ = _split_ri(T, v5)
    # Fast exact path for E(q, q, q, q̄, q̄) = (E(x^5) + 2 E(x^3 y^2) + E(x y^4)) + i (E(x^4 y) + 2 E(x^2 y^3) + E(y^5))
    if x1 == x2 && y1 == y2 && x1 == x3 && y1 == y3 &&
       _is_conj_pair(x1, y1, x4, y4) && _is_conj_pair(x1, y1, x5, y5)
        re = _E_real(sys, ur, αr, x1, x1, x1, x1, x1) .+
             T(2) .* _E_real(sys, ur, αr, x1, x1, x1, y1, y1) .+
             _E_real(sys, ur, αr, x1, y1, y1, y1, y1)
        im = _E_real(sys, ur, αr, x1, x1, x1, x1, y1) .+
             T(2) .* _E_real(sys, ur, αr, x1, x1, y1, y1, y1) .+
             _E_real(sys, ur, αr, y1, y1, y1, y1, y1)
        return Complex{T}[Complex{T}(re[i], im[i]) for i in eachindex(re)]
    end
    parts = ((x1, y1), (x2, y2), (x3, y3), (x4, y4), (x5, y5))
    re = zeros(T, length(ur))
    im = zeros(T, length(ur))
    for i1 in 0:1, i2 in 0:1, i3 in 0:1, i4 in 0:1, i5 in 0:1
        w1 = parts[1][i1 + 1]
        w2 = parts[2][i2 + 1]
        w3 = parts[3][i3 + 1]
        w4 = parts[4][i4 + 1]
        w5 = parts[5][i5 + 1]
        (iszero(norm(w1)) || iszero(norm(w2)) || iszero(norm(w3)) ||
         iszero(norm(w4)) || iszero(norm(w5))) && continue
        e = _E_real(sys, ur, αr, w1, w2, w3, w4, w5)
        k = (i1 + i2 + i3 + i4 + i5) % 4
        if k == 0
            re .+= e
        elseif k == 1
            im .+= e
        elseif k == 2
            re .-= e
        else
            im .-= e
        end
    end
    return Complex{T}[Complex{T}(re[i], im[i]) for i in eachindex(re)]
end

# --- Exact mixed state-parameter derivatives via joint Taylor jets ---

"""
    mixed_df_du_dalpha(sys, u, α, v, j::Integer) -> Vector
    mixed_df_du_dalpha(sys, u, α, v, w::AbstractVector) -> Vector

Evaluate the exact mixed derivative `D_u D_α f(u, α)[v, e_j]` (or `[v, w]`)
via polarized order-2 joint `ContinuationJet` differentiation.

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [α[1] * u[1] + u[1]^2]; state_dim = 1, param_dim = 1);

julia> mixed_df_du_dalpha(sys, [0.0], [2.0], [3.0], 1) ≈ [3.0]
true
```
"""
function mixed_df_du_dalpha(sys::AbstractBifurcationSystem, u::AbstractVector, α::AbstractVector,
                            v::AbstractVector, w::AbstractVector)
    T = _promote_float_type(u, α, v, w)
    ur = _as_float_vec(T, u)
    αr = _as_float_vec(T, α)
    wr = _as_float_vec(T, w)
    if eltype(v) <: Complex
        vr = T[real(x) for x in v]
        vi = T[imag(x) for x in v]
        dr = mixed_df_du_dalpha(sys, ur, αr, vr, wr)
        di = iszero(norm(vi)) ? zeros(T, length(ur)) : mixed_df_du_dalpha(sys, ur, αr, vi, wr)
        return Complex{T}[Complex{T}(dr[i], di[i]) for i in eachindex(dr)]
    end
    vr = _as_float_vec(T, v)
    (iszero(norm(vr)) || iszero(norm(wr))) && return zeros(T, length(ur))
    gp = _ray_ua(sys, ur, αr, vr, wr, 2)
    gm = _ray_ua(sys, ur, αr, vr, -wr, 2)
    return (gp .- gm) ./ T(4)
end

function mixed_df_du_dalpha(sys::AbstractBifurcationSystem, u::AbstractVector, α::AbstractVector,
                            v::AbstractVector, j::Integer)
    T = _promote_float_type(u, α, v)
    m = param_dimension(sys)
    idx = _check_param_index(m, j)
    w = zeros(T, m)
    w[idx] = one(T)
    return mixed_df_du_dalpha(sys, u, α, v, w)
end

"""
    mixed_d2f_dalpha2(sys, u, α, j::Integer, k::Integer) -> Vector
    mixed_d2f_dalpha2(sys, u, α, w1::AbstractVector, w2::AbstractVector) -> Vector

Evaluate the exact second parameter derivative `D²_α f(u, α)[w1, w2]` via
polarized order-2 `ContinuationJet` differentiation.

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [α[1]^2 + α[1] * α[2]]; state_dim = 1, param_dim = 2);

julia> mixed_d2f_dalpha2(sys, [0.0], [1.0, 1.0], 1, 2) ≈ [1.0]
true
```
"""
function mixed_d2f_dalpha2(sys::AbstractBifurcationSystem, u::AbstractVector, α::AbstractVector,
                           w1::AbstractVector, w2::AbstractVector)
    T = _promote_float_type(u, α, w1, w2)
    ur = _as_float_vec(T, u)
    αr = _as_float_vec(T, α)
    z = zeros(T, length(ur))
    a = _as_float_vec(T, w1)
    b = _as_float_vec(T, w2)
    (iszero(norm(a)) || iszero(norm(b))) && return zeros(T, length(ur))
    if a == b
        return _ray_ua(sys, ur, αr, z, a, 2)
    end
    gp = _ray_ua(sys, ur, αr, z, a .+ b, 2)
    gm = _ray_ua(sys, ur, αr, z, a .- b, 2)
    return (gp .- gm) ./ T(4)
end

function mixed_d2f_dalpha2(sys::AbstractBifurcationSystem, u::AbstractVector, α::AbstractVector,
                           j::Integer, k::Integer)
    T = _promote_float_type(u, α)
    m = param_dimension(sys)
    i1 = _check_param_index(m, j, "j")
    i2 = _check_param_index(m, k, "k")
    w1 = zeros(T, m); w1[i1] = one(T)
    w2 = zeros(T, m); w2[i2] = one(T)
    return mixed_d2f_dalpha2(sys, u, α, w1, w2)
end

"""
    mixed_d2f_du2_dalpha(sys, u, α, v1, v2, j::Integer) -> Vector
    mixed_d2f_du2_dalpha(sys, u, α, v1, v2, w::AbstractVector) -> Vector

Evaluate the exact third mixed derivative `D²_u D_α f(u, α)[v1, v2, w]` via
polarized order-3 joint `ContinuationJet` differentiation.

```jldoctest
julia> using WaveBifurcations

julia> sys = BifurcationSystem((u, α) -> [α[1] * u[1]^2]; state_dim = 1, param_dim = 1);

julia> mixed_d2f_du2_dalpha(sys, [0.0], [0.0], [1.0], [1.0], 1) ≈ [2.0]
true
```
"""
function mixed_d2f_du2_dalpha(sys::AbstractBifurcationSystem, u::AbstractVector, α::AbstractVector,
                              v1::AbstractVector, v2::AbstractVector, w::AbstractVector)
    T = _promote_float_type(u, α, v1, v2, w)
    ur = _as_float_vec(T, u)
    αr = _as_float_vec(T, α)
    wr = _as_float_vec(T, w)
    if (eltype(v1) <: Complex) || (eltype(v2) <: Complex)
        x1, y1, _ = _split_ri(T, v1)
        x2, y2, _ = _split_ri(T, v2)
        re = mixed_d2f_du2_dalpha(sys, ur, αr, x1, x2, wr) .-
             mixed_d2f_du2_dalpha(sys, ur, αr, y1, y2, wr)
        im = mixed_d2f_du2_dalpha(sys, ur, αr, x1, y2, wr) .+
             mixed_d2f_du2_dalpha(sys, ur, αr, y1, x2, wr)
        return Complex{T}[Complex{T}(re[i], im[i]) for i in eachindex(re)]
    end
    a = _as_float_vec(T, v1)
    b = _as_float_vec(T, v2)
    (iszero(norm(a)) || iszero(norm(b)) || iszero(norm(wr))) && return zeros(T, length(ur))
    if a == b
        # C(a, a, w) = (g(a, w) - g(a, -w) - 2 g(0, w)) / 6
        gp = _ray_ua(sys, ur, αr, a, wr, 3)
        gm = _ray_ua(sys, ur, αr, a, -wr, 3)
        gw = _ray_ua(sys, ur, αr, zeros(T, length(ur)), wr, 3)
        return (gp .- gm .- T(2) .* gw) ./ T(6)
    end
    # C(a, b, w) = (g(a+b, w) - g(a+b, -w) - g(a-b, w) + g(a-b, -w)) / 24
    g1 = _ray_ua(sys, ur, αr, a .+ b, wr, 3)
    g2 = _ray_ua(sys, ur, αr, a .+ b, -wr, 3)
    g3 = _ray_ua(sys, ur, αr, a .- b, wr, 3)
    g4 = _ray_ua(sys, ur, αr, a .- b, -wr, 3)
    return (g1 .- g2 .- g3 .+ g4) ./ T(24)
end

function mixed_d2f_du2_dalpha(sys::AbstractBifurcationSystem, u::AbstractVector, α::AbstractVector,
                              v1::AbstractVector, v2::AbstractVector, j::Integer)
    T = _promote_float_type(u, α, v1, v2)
    m = param_dimension(sys)
    idx = _check_param_index(m, j)
    w = zeros(T, m)
    w[idx] = one(T)
    return mixed_d2f_du2_dalpha(sys, u, α, v1, v2, w)
end
