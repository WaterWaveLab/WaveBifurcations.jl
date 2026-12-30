# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

export fold_normal_form, hopf_normal_form, switch_hopf_to_cycle, cusp_normal_form,
       bogdanov_takens_normal_form, bautin_normal_form, zero_hopf_normal_form,
       double_hopf_normal_form

# The vectors in these projections are columns. In particular, multiplication
# of the adjoint by a scalar conjugates that scalar inside dot(p,q).
function _eq_pair(q, p)
    t = dot(p, q)
    abs(t) > _tight_tol(real(eltype(q))) * norm(q) * norm(p) ||
        throw(ArgumentError("The critical eigenvalue must be simple."))
    return q, p / conj(t)
end

function _eq_kernel(A, v = nothing)
    T = real(eltype(A))
    tol = _eq_spectol(A)
    K = generic_nullspace(A; atol = tol)
    size(K, 2) == 1 || throw(ArgumentError("Expected a one-dimensional nullspace."))
    if isnothing(v)
        x = K[:, 1]
        j = argmax(abs.(x))
        x *= conj(sign(x[j])) / norm(x)
    else
        x = Vector{eltype(A)}(v)
    end
    norm(x) > zero(T) && norm(A*x) <= tol * norm(x) ||
        throw(ArgumentError("The supplied vector is outside the critical eigenspace."))
    return x
end

function _eq_real_pair(A, q = nothing, p = nothing)
    return _eq_pair(_eq_kernel(A, q), _eq_kernel(transpose(A), p))
end

# Fix one component in a bordered solve. In a plane rotation, the factor
# one half makes 2 Re(z q) trace a circle of radius |z|. A supplied right
# eigenvector preserves the caller's phase and amplitude convention.
function _eq_imag_pair(A::AbstractMatrix{T}, w, q = nothing, p = nothing) where {T}
    L = A - complex(zero(T), w)*I
    r = _eq_kernel(L, q)
    l = _eq_kernel(L', p)
    if isnothing(q)
        j = argmax(abs.(r))
        e = zeros(Complex{T}, length(r))
        e[j] = one(T)
        r, _ = bordered_complex_solve(L, l, e, zero(T), zero(r), one(T)/2)
    end
    if isnothing(p)
        l, _ = bordered_complex_solve(L', r, r, zero(T), zero(l), one(T))
    end
    return _eq_pair(r, l)
end

function _eq_nf_data(sys, u, params)
    x, α = _eq_input(sys, u, params)
    A = evaluate_state_jacobian(sys, x, α)
    norm(evaluate_rhs(sys, x, α), Inf) <= _eq_spectol(A) * max(one(eltype(x)), norm(x, Inf)) ||
        throw(ArgumentError("The state must be an equilibrium."))
    return x, α, A
end

function _eq_resolvent(A, w, b)
    F = lu(im*w*I - A; check = false)
    issuccess(F) || throw(ArgumentError("A harmonic is resonant with the linearization."))
    return F \ b
end

"""
    fold_normal_form(sys, u, params; q = nothing, p = nothing)

Project the quadratic derivative on a simple zero eigenspace using equation
(5.23) of [Kuznetsov (2023)](@cite:Kuznetsov2023a). The default real right
vector has unit length and a positive largest component. The flag tests the
quadratic coefficient alone. Parameter transversality is a separate condition.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [u[1]^2 + a[1]]; state_dim=1);

julia> fold_normal_form(f, [0.0], [0.0]).a
1.0
```
"""
function fold_normal_form(sys::BifurcationSystem, u, params; q = nothing, p = nothing)
    x, α, A = _eq_nf_data(sys, u, params)
    q, p = _eq_real_pair(A, q, p)
    a = dot(p, multilinear_B(sys, x, α, q, q))/2
    return FoldNormalForm(x, α, a, q, p, abs(a) > _tight_tol(eltype(x)))
end

"""
    cusp_normal_form(sys, u, params; q = nothing, p = nothing)

Compute the quadratic and cubic coefficients and the complementary
second derivative `h2` of the center manifold. The constraint `pᵀh₂ = 0`
fixes the freedom in the singular solve. See
[Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 8.7.2, equations (8.127)–(8.129).

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [a[1] - u[1]^3]; state_dim=1);

julia> cusp_normal_form(f, [0.0], [0.0]).c
-1.0
```
"""
function cusp_normal_form(sys::BifurcationSystem, u, params; q = nothing, p = nothing)
    x, α, A = _eq_nf_data(sys, u, params)
    T = eltype(x)
    q, p = _eq_real_pair(A, q, p)
    b = multilinear_B(sys, x, α, q, q)
    a = dot(p, b)/2
    h2, _ = bordered_complex_solve(A, q, p, zero(T), 2a*q - b, zero(T))
    c = dot(p, multilinear_C(sys, x, α, q, q, q) + 3multilinear_B(sys, x, α, q, h2))/6
    return CuspNormalForm(x, α, a, c, q, p, h2, abs(a) <= _eq_spectol(A) && abs(c) > _tight_tol(T))
end

function _eq_cubic(sys, x, α, A, w, q, p)
    B(v, z) = multilinear_B(sys, x, α, v, z)
    h20 = _eq_resolvent(A, 2w, B(q, q))
    h11 = -(A \ real.(B(q, conj(q))))
    r = multilinear_C(sys, x, α, q, q, conj(q)) + B(conj(q), h20) + 2B(q, h11)
    return (; h20, h11, r, c1 = dot(p, r)/2)
end

function _eq_speed(sys, x, α, A, q, p, j)
    drift = -(A \ evaluate_param_jacobian(sys, x, α, j))
    velocity = dot(p, mixed_df_du_dalpha(sys, x, α, q, j) + multilinear_B(sys, x, α, q, drift))
    return drift, velocity
end

"""
    hopf_normal_form(sys, u, params; omega = nothing, param_index = nothing,
                     q = nothing, p = nothing)

Compute `c₁` and `ℓ₁ = Re(c₁)/ω` at a simple Hopf pair following
[Kuznetsov (2023)](@cite:Kuznetsov2023a), equations (5.26)–(5.35).
The Hermitian product satisfies `pᴴq = 1`. The default scale is
`max |qⱼ| = 1/2`. Supplying `q` fixes its scale instead. A parameter
index requests the real eigenvalue speed along the equilibrium branch,
including the displacement of the equilibrium. Negative `ℓ₁` denotes
a supercritical bifurcation with respect to increasing growth rate.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [-u[2] + a[1]*u[1], u[1] + a[1]*u[2]]; state_dim=2);

julia> hopf_normal_form(f, zeros(2), [0.0]; param_index=1).transversality ≈ 1
true
```
"""
function hopf_normal_form(sys::BifurcationSystem, u, params; omega = nothing,
                          param_index = nothing, q = nothing, p = nothing)
    x, α, A = _eq_nf_data(sys, u, params)
    w = _eq_frequency(A, omega)
    q, p = _eq_imag_pair(A, w, q, p)
    c1 = _eq_cubic(sys, x, α, A, w, q, p).c1
    l1 = real(c1)/w
    speed = isnothing(param_index) ? nothing : real(last(_eq_speed(sys, x, α, A, q, p, param_index)))
    return HopfNormalForm(x, α, w, l1, c1, q, p, speed, l1 < zero(w))
end

"""
    switch_hopf_to_cycle(sys, hopf::Codim1Point, eps_amp; n_intervals = 20, degree = 4)

Predict a small periodic orbit of complex amplitude `eps_amp` and return a
problem, segment and parameter for `WaveOrbits.solve_orbit`. The prediction
extends equation (10.54) of [Kuznetsov (2023)](@cite:Kuznetsov2023a)
with the mean shift and second harmonic of equations (5.30)–(5.31).
The detuning uses the cubic radial balance and the imaginary eigenvalue
speed. The frequency is angular. A transverse, nondegenerate Hopf point
and a positive predicted frequency are required.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> (a[1]-sum(abs2,u))*u + [-u[2],u[1]]; state_dim=2);

julia> h = locate_hopf(f, zeros(2), [0.0], 1);

julia> switch_hopf_to_cycle(f, h, 0.1).parameter ≈ 0.01
true
```
"""
function switch_hopf_to_cycle(sys::BifurcationSystem, hopf::Codim1Point{T}, eps_amp;
                              n_intervals = 20, degree = 4) where {T}
    hopf.kind === :H && hopf.converged || throw(ArgumentError("A converged Hopf point is required."))
    r = _check_pos_real(T, "eps_amp", eps_amp)
    x, α, j, w = hopf.u, hopf.params, hopf.param_index, hopf.omega
    A = evaluate_state_jacobian(sys, x, α)
    q, p = _eq_imag_pair(A, w, hopf.right_vec, hopf.left_vec)
    (; h20, h11, c1) = _eq_cubic(sys, x, α, A, w, q, p)
    drift, speed = _eq_speed(sys, x, α, A, q, p, j)
    min(abs(real(c1)), abs(real(speed))) > _tight_tol(T) ||
        throw(ArgumentError("A nonzero crossing speed and cubic radial coefficient are required."))
    shift = -real(c1)*r^2/real(speed)
    parameter = α[j] + shift
    frequency = _check_pos_real(T, "predicted frequency", w + imag(speed)*shift + imag(c1)*r^2)
    mesh = CollocationMesh(n_intervals, degree; T)
    grid = mesh_base_grid(mesh)
    U = Matrix{T}(undef, length(x), length(grid))
    center = x + shift*drift + r^2*h11
    for (k, t) in enumerate(grid)
        z = r * cispi(2t)
        U[:, k] = center + real.(2z*q + z^2*h20)
    end
    segment = OrbitSegment(mesh, U, 2T(π)/frequency, parameter; converged = false)
    eq = equilibrium_zero_problem(sys, α, j)
    problem = PeriodicOrbitProblem(eq.residual; state_dim = length(x),
        jacobian = (v, a) -> first(eq.jacobian(v, a)),
        param_jacobian = (v, a) -> last(eq.jacobian(v, a)), parameter_name = sys.param_names[j])
    return (; problem, segment, parameter, frequency, amplitude = r, supercritical = real(c1) < 0)
end

"""
    bautin_normal_form(sys, u, params; omega = nothing, q = nothing, p = nothing)

Evaluate both Lyapunov coefficients by the fifth-order projection of
[Kuznetsov (2023)](@cite:Kuznetsov2023a), pp. 409–411. The scale agrees
with `hopf_normal_form`. The resonant solve imposes `pᴴh₂₁ = 0`.
The flag tests vanishing of the first coefficient and nonvanishing of the
second. The two-parameter unfolding must also be transverse.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [-u[2],u[1]] - (u[1]^2+u[2]^2)^2*u; state_dim=2);

julia> bautin_normal_form(f, zeros(2), [0.0]).l2 ≈ -1
true
```
"""
function bautin_normal_form(sys::BifurcationSystem, u, params; omega = nothing, q = nothing, p = nothing)
    x, α, A = _eq_nf_data(sys, u, params)
    T = eltype(x)
    w = _eq_frequency(A, omega)
    q, p = _eq_imag_pair(A, w, q, p)
    qb = conj(q)
    B(v,y) = multilinear_B(sys, x, α, v,y)
    C(v,y,z) = multilinear_C(sys, x, α, v,y,z)
    D(v,y,z,t) = multilinear_D(sys, x, α, v,y,z,t)
    (; h20, h11, r, c1) = _eq_cubic(sys, x, α, A, w, q, p)
    h30 = _eq_resolvent(A, 3w, C(q,q,q) + 3B(q,h20))
    h21, _ = bordered_complex_solve(im*w*I - A, q, p, zero(T), r - 2c1*q, zero(T))
    h31 = _eq_resolvent(A, 2w, D(q,q,q,qb) + 3C(q,q,h11) + 3C(q,qb,h20) +
        3B(h20,h11) + B(qb,h30) + 3B(q,h21) - 6c1*h20)
    h22 = -(A \ real.(D(q,q,qb,qb) + 4C(q,qb,h11) + C(qb,qb,h20) + C(q,q,conj(h20)) +
        2B(h11,h11) + 2B(q,conj(h21)) + 2B(qb,h21) + B(conj(h20),h20) - 8real(c1)*h11))
    # Only the resonant fifth-order monomial w³ w̄² is needed.
    r32 = multilinear_E(sys, x, α, q,q,q,qb,qb) +
        D(q,q,q,conj(h20)) + 3D(q,qb,qb,h20) + 6D(q,q,qb,h11) +
        C(qb,qb,h30) + 3C(q,q,conj(h21)) + 6C(q,qb,h21) + 3C(q,conj(h20),h20) +
        6C(q,h11,h11) + 6C(qb,h20,h11) + 2B(qb,h31) + 3B(q,h22) +
        B(conj(h20),h30) + 3B(conj(h21),h20) + 6B(h11,h21)
    c2 = dot(p, r32)/12
    l1, l2 = real(c1)/w, real(c2)/w
    return BautinNormalForm(x, α, w, l1, l2, c1, c2, q, p,
                            abs(l1) <= _eq_spectol(A) && abs(l2) > _tight_tol(T))
end


# The two scalar solvability conditions for a linear jet of the unfolding
# eliminate H₁₀β and H₀₁β from the homological equation. Keep the remaining
# n+2 equations together to avoid choosing a preferred physical parameter.
function _eq_bt_unfold(sys, x, α, ij, A, q0, q1, p0, p1, h11, h02)
    T = eltype(x)
    n = length(x)
    embed(k) = (v = zero(α); v[collect(ij)] = k; v)
    B(v,z) = multilinear_B(sys, x, α, v, z)
    C(v,y,z) = multilinear_C(sys, x, α, v, y, z)
    A1(v,k) = mixed_df_du_dalpha(sys, x, α, v, embed(k))
    solve(rhs) = first(bordered_complex_solve(A, p1, p0, zero(T), rhs, zero(T)))
    J = evaluate_param_jacobian(sys, x, α)[:, collect(ij)]
    border = [A J; zeros(T, 2, n+2)]
    for j in 1:n+2
        v = _eq_unit(T, n+2, j)
        z, k = v[1:n], v[n+1:end]
        d0 = B(q0,z) + A1(q0,k)
        d1 = B(q1,z) + A1(q1,k)
        border[n+1,j] = dot(p1,d0)
        border[n+2,j] = dot(p0,d0) + dot(p1,d1)
    end
    F = lu(border; check = false)
    if !issuccess(F)
        v = fill(T(NaN), 2)
        return v, copy(v), copy(v), copy(v), zero(T)
    end
    function lift(rhs, r0, r1)
        sol = F \ [rhs; dot(p1,r0); dot(p0,r0) + dot(p1,r1)]
        return sol[1:n], sol[n+1:end]
    end
    z10, K10 = lift(q1, h11, h02)
    z01, K01 = lift(zero(x), zero(x), q1)
    trans = inv(K10[1]*K01[2] - K10[2]*K01[1])
    # Use the original time and fix p₀ᵀH₁₀₀₁ = p₀ᵀH₀₁₀₁ = 0.
    h1001 = solve(-B(q0,z01) - A1(q0,K01))
    h0101 = solve(h1001 + q1 - B(q1,z01) - A1(q1,K01))
    k = embed(K01)
    rhs11 = B(z10,z01) + A1(z10,K01) + A1(z01,K10) +
            mixed_d2f_dalpha2(sys, x, α, embed(K10), k) - h0101
    K11 = -dot(p1,rhs11)*K10
    rhs02 = B(z01,z01) + 2A1(z01,K01) + mixed_d2f_dalpha2(sys, x, α, k, k)
    function second(v, h)
        # Polarization isolates f_{uαα}(v,k,k) from the joint cubic jet.
        A2 = (_ray_ua(sys, x, α, v, k, 3) + _ray_ua(sys, x, α, v, -k, 3) - 2C(v,v,v))/6
        return 2A1(h,K01) + A2 + 2B(z01,h) + 2mixed_d2f_du2_dalpha(sys,x,α,v,z01,k) +
               C(v,z01,z01)
    end
    _, K02 = lift(-rhs02, -second(q0,h1001), 2h0101 - second(q1,h0101))
    return K10, K01, K02, K11, trans
end

"""
    bogdanov_takens_normal_form(sys, u, params, param_indices = (1,2))

Construct biorthogonal Jordan chains at a nonsemisimple double zero and
the time-preserving quadratic reduction of [Kuznetsov (2023)](@cite:Kuznetsov2023a),
equations (8.133)–(8.140). The parameter map has linear columns `K10, K01`
and terms `K02 β₂²/2 + K11 β₁β₂` in the specified parameter order.
The linear columns solve the two right-hand sides of equation (16) of
[Al-Hdaibat et al. (2016)](@cite:Al-Hdaibat2016), pp. 956–957. Here the
complementary solves impose `p₀ᵀh = 0` except where solvability fixes
that component. For the quadratic terms use the homological equations of
[Bosschaert and Kuznetsov (2024)](@cite:Bosschaert2024), pp. 421–427,
with no time change. The mixed column is parallel to `K10`. The second
derivative in `β₂` includes its component along `K01`.
The transversality determinant is that of the inverse linear parameter
map. A singular unfolding gives undefined parameter columns and a false flag.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [u[2],a[1]+a[2]*u[2]+u[1]^2-u[1]*u[2]]; state_dim=2, param_dim=2);

julia> nf = bogdanov_takens_normal_form(f, zeros(2), zeros(2));

julia> (nf.a, nf.b)
(1.0, -1.0)
```
"""
function bogdanov_takens_normal_form(sys::BifurcationSystem, u, params, param_indices = (1,2))
    x, α, A = _eq_nf_data(sys, u, params)
    ij = _check_param_pair(length(α), param_indices)
    T = eltype(x)
    q0, l = _eq_kernel(A), _eq_kernel(transpose(A))
    abs(dot(l,q0)) <= _eq_spectol(A) || throw(ArgumentError("Expected a double zero."))
    q1, _ = bordered_complex_solve(A, l, q0, zero(T), q0, zero(T))
    _, p1 = _eq_pair(q1,l)
    p0, _ = bordered_complex_solve(transpose(A), q0, p1, zero(T), p1, zero(T))
    p0 -= dot(p0,q1)*p1
    B(v,z) = multilinear_B(sys,x,α,v,z)
    b00, b01, b11 = B(q0,q0), B(q0,q1), B(q1,q1)
    a, b = dot(p1,b00)/2, dot(p0,b00) + dot(p1,b01)
    solve(rhs) = first(bordered_complex_solve(A, p1, p0, zero(T), rhs, zero(T)))
    h20 = solve(2a*q1 - b00)
    h20 += (dot(p0,b01) + dot(p1,b11)/2 - dot(p0,h20))*q0
    h11 = solve(b*q1 + h20 - b01)
    h02 = solve(2h11 - b11)
    K10, K01, K02, K11, d = _eq_bt_unfold(sys,x,α,ij,A,q0,q1,p0,p1,h11,h02)
    ok = isfinite(d) && min(abs(a),abs(b),abs(d)) > _tight_tol(T)
    return BogdanovTakensNormalForm(x,α,ij,a,b,q0,q1,p0,p1,h20,h11,h02,K10,K01,K02,K11,d,ok)
end

"""
    zero_hopf_normal_form(sys, u, params; omega = nothing)

Compute the seven quadratic and cubic monomial coefficients of the
fold–Hopf reduction, using [Kuznetsov (2023)](@cite:Kuznetsov2023a),
equations (8.142)–(8.146) and (8.75). The ratio `theta = Re(g110)/g200`
uses the coefficient multiplying `w₀²` directly. The four cases encode
the signs of `s` and `theta` in that order. Vanishing `e`, `theta` or
a required quadratic coefficient gives `:degenerate`. Negative `e`
requires time reversal for the normalized amplitude diagram.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [u[1]^2+u[2]^2+u[3]^2, -u[3]+u[1]*u[2], u[2]+u[1]*u[3]]; state_dim=3);

julia> zero_hopf_normal_form(f, zeros(3), [0.0]).theta ≈ 1
true
```
"""
function zero_hopf_normal_form(sys::BifurcationSystem, u, params; omega = nothing)
    x, α, A = _eq_nf_data(sys, u, params)
    T = eltype(x)
    w = _eq_frequency(A, omega)
    q0, p0 = _eq_real_pair(A)
    q, p = _eq_imag_pair(A,w)
    qb = conj(q)
    B(v,y) = multilinear_B(sys,x,α,v,y)
    C(v,y,z) = multilinear_C(sys,x,α,v,y,z)
    b0, b1, b2 = B(q0,q0), real.(B(q,qb)), B(q0,q)
    a, b, c = dot(p0,b0)/2, dot(p0,b1), dot(p,b2)
    solve(rhs) = first(bordered_complex_solve(A,q0,p0,zero(T),-rhs,zero(T)))
    h200, h011 = solve(b0), solve(b1)
    h020 = _eq_resolvent(A, 2w, B(q,q))
    h110, _ = bordered_complex_solve(im*w*I-A,q,p,zero(T),b2-c*q,zero(T))
    g300 = dot(p0,C(q0,q0,q0)+3B(q0,h200))/6
    g111 = real(dot(p0,C(q0,q,qb)+2real.(B(qb,h110))+B(q0,h011)))
    g210 = dot(p,C(q0,q0,q)+2B(q0,h110)+B(q,h200))/2
    g021 = dot(p,C(q,q,qb)+2B(q,h011)+B(qb,h020))/2
    s = Int(sign(a)*sign(b))
    theta = iszero(a) ? T(NaN) : real(c)/a
    e = iszero(s) ? T(NaN) : real(g210 + c*(real(g021)/b - 3g300/(2a) + g111/(2b)) - g021*a/b)
    case = if iszero(s) || min(abs(a),abs(b),abs(theta),abs(e)) <= _tight_tol(T)
        :degenerate
    elseif s > 0
        theta > 0 ? :positive_positive : :positive_negative
    else
        theta > 0 ? :negative_positive : :negative_negative
    end
    return ZeroHopfNormalForm(x,α,w,s,theta,e,a,b,c,g300,g111,g210,g021,q0,p0,q,p,case)
end

function _eq_hh_resonant(w1, w2, tol)
    return any(abs(k*w1-l*w2) <= tol for k in 1:4 for l in 1:5-k)
end

"""
    double_hopf_normal_form(sys, u, params; omega1 = nothing, omega2 = nothing)

Project two simple nonresonant Hopf pairs onto their coupled amplitude
equations following [Kuznetsov (2023)](@cite:Kuznetsov2023a), pp. 391–393,
396–397 and 417–419. The default order is decreasing frequency. Explicit frequencies
specify the mode order. The ratios are `p12/p22` and `p21/p11`.
Equal signs of the diagonal entries give the simple case, opposite signs
the difficult case. Zero diagonal entries preclude this scaling.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [-u[2],u[1],-sqrt(2)*u[4],sqrt(2)*u[3]] - sum(abs2,u)*u; state_dim=4);

julia> double_hopf_normal_form(f, zeros(4), [0.0]).case_kind
:simple
```
"""
function double_hopf_normal_form(sys::BifurcationSystem, u, params; omega1 = nothing, omega2 = nothing)
    x, α, A = _eq_nf_data(sys, u, params)
    T = eltype(x)
    w1, w2 = _eq_two_frequencies(A, omega1, omega2)
    _eq_hh_resonant(w1,w2,_eq_spectol(A)) &&
        throw(ArgumentError("A low-order resonance precludes the nonresonant double Hopf normal form."))
    q, p = _eq_imag_pair(A,w1)
    r, l = _eq_imag_pair(A,w2)
    B(v,y) = multilinear_B(sys,x,α,v,y)
    C(v,y,z) = multilinear_C(sys,x,α,v,y,z)
    h1 = -(A \ real.(B(q,conj(q))))
    h2 = -(A \ real.(B(r,conj(r))))
    hsum = _eq_resolvent(A, w1+w2, B(q,r))
    hdiff = _eq_resolvent(A, w1-w2, B(q,conj(r)))
    g11 = _eq_cubic(sys,x,α,A,w1,q,p).c1
    g22 = _eq_cubic(sys,x,α,A,w2,r,l).c1
    g12 = dot(p,C(q,r,conj(r))+B(hsum,conj(r))+B(hdiff,r)+B(h2,q))
    g21 = dot(l,C(q,conj(q),r)+B(h1,r)+B(hsum,conj(q))+B(conj(hdiff),q))
    a,b,c,d = real.((g11,g12,g21,g22))
    kind = min(abs(a),abs(d)) <= _tight_tol(T) ? :degenerate : sign(a)==sign(d) ? :simple : :difficult
    return DoubleHopfNormalForm(x,α,w1,w2,iszero(d) ? T(NaN) : b/d,iszero(a) ? T(NaN) : c/a,
                                a,b,c,d,g11,g12,g21,g22,q,p,r,l,kind)
end
