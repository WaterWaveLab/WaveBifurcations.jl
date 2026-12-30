# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

export check_reversibility, reversible_02_normal_form, reversible_02_solitary_predictor,
       hamiltonian_hopf_normal_form, hamiltonian_hopf_envelope_predictor,
       reversible_02_hopf_normal_form, wilton_critical_bond, wilton_ripple_normal_form,
       kawahara_spatial_system, kdv_spatial_system, water_wave_reversible_system

"""
    kdv_spatial_system(; T = Float64)

Return the stationary equation of [Korteweg and de Vries (1895)](@cite:Korteweg1895),
equations (14)–(17), with zero far field and dispersion scaled to one.
The state is `[u, u′]` and `u″ = μu − 3u²/2`. The parameter is the crest height.

```jldoctest
julia> using WaveBifurcations

julia> kdv_spatial_system().rhs([1.0, 0.0], [1.0])
2-element Vector{Float64}:
  0.0
 -0.5
```
"""
function kdv_spatial_system(; T = Float64)
    f(u,p) = [u[2], p[1]*u[1] - 3*u[1]^2/2]
    H(u,p) = (u[2]^2 - p[1]*u[1]^2 + u[1]^3)/2
    return SpatialDynamicsSystem(f, Diagonal(T[1,-1]); hamiltonian=H,
        symplectic=T[0 1; -1 0], param_names=[:mu])
end

struct _KawaharaField{T}
    mu::T
    nu::T
    gamma::T
end

function (f::_KawaharaField)(u,p)
    μ, ν, γ = length(p) == 4 ? (p[2],p[3],p[4]) : (f.mu,f.nu,f.gamma)
    return [u[2], u[3], u[4], -p[1]*u[3] - (1+μ)*u[1] + ν*u[1]^2 - γ*u[1]^3]
end

"""
    kawahara_spatial_system(; T = Float64, mu = 0, nu = 1, gamma = 0, param_dim = 1)

Use successive derivatives as the four coordinates of
`u⁗ + P u″ + (1+μ)u − νu² + γu³ = 0`, accepting parameter vector `[P]` or
`[P, μ, ν, γ]` (also configurable with `param_dim = 4`). The sign convention
in equation (32) of [Dias and Iooss (2003)](@cite:Dias2003a)
places the double imaginary pair at `P=2` when `μ=0`. The collision near
`P=−2` in [Buffoni, Groves and Toland (1996)](@cite:Buffoni1996a), equation
(1.3), involves real roots. The energy follows [Champneys (1998)](@cite:Champneys1998),
equation (4).

```jldoctest
julia> using WaveBifurcations

julia> kawahara_spatial_system().rhs([1.,0.,0.,0.], [2.]) == zeros(4)
true
```
"""
function kawahara_spatial_system(; T = Float64, mu = 0, nu = 1, gamma = 0,
                                  μ = mu, ν = nu, γ = gamma, param_dim = 1)
    param_dim in (1,4) || throw(ArgumentError("Use one or four parameters."))
    f = _KawaharaField(T(μ),T(ν),T(γ))
    function H(u,p)
        a,b,c = length(p) == 4 ? (p[2],p[3],p[4]) : (f.mu,f.nu,f.gamma)
        return u[2]*u[4] + (p[1]*u[2]^2 - u[3]^2 + (1+a)*u[1]^2)/2 -
               b*u[1]^3/3 + c*u[1]^4/4
    end
    names = param_dim == 1 ? [:P] : [:P,:mu,:nu,:gamma]
    return SpatialDynamicsSystem(f, Diagonal(T[1,-1,1,-1]); param_dim,
                                 hamiltonian=H, param_names=names)
end

"""
    water_wave_reversible_system(; T = Float64)

Construct the leading long-wave model near the quadruple zero of
[Dias and Iooss (2003)](@cite:Dias2003a), Figure 5 and Section 4.2.
With depth as unit length and parameters `[F,B]`, write `α=1/F²`,
`β=B/F²`. The elevation satisfies
`u⁗/45 − (β−1/3)u″ + (α−1)u + 3u²/2 = 0` to leading order.
Substitution of the scaling in [Buffoni, Groves and Toland (1996)](@cite:Buffoni1996a),
equations (1.2)–(1.3), recovers their reduced equation. The nonzero
imaginary collision lies on a curve emanating from this point.

```jldoctest
julia> using WaveBifurcations

julia> evaluate_state_jacobian(water_wave_reversible_system(), zeros(4), [1.,1/3])^4 == zeros(4,4)
true
```
"""
function water_wave_reversible_system(; T = Float64)
    function field(u,p)
        α = inv(p[1]^2)
        β = p[2]*α
        return [u[2],u[3],u[4], (45β-15)*u[3] - 45*(α-1)*u[1] - 135*u[1]^2/2]
    end
    return SpatialDynamicsSystem(field, Diagonal(T[1,-1,1,-1]); param_dim=2, param_names=[:F,:B])
end

function _sp_inputs(sys,u,p)
    T = _promote_float_type(sys.involution,u,p)
    if sys.rhs isa _KawaharaField && length(p) == 4 && sys.param_dim == 1
        sys = kawahara_spatial_system(; T, param_dim=4)
    end
    return sys, _as_float_vec(T,u), _as_float_vec(T,p), Matrix{T}(sys.involution)
end

"""
    check_reversibility(sys::SpatialDynamicsSystem, u, μ)

Measure the infinity norm of `R F(u,μ) + F(Ru,μ)` at one state, in
the convention of [Haragus and Iooss (2011)](@cite:Haragus2011), Section 3.3.2.
This is a local check. An identity on the whole space requires an argument
about the vector field.

```jldoctest
julia> using WaveBifurcations

julia> check_reversibility(kdv_spatial_system(), [0.2,0.1], [1.]).is_reversible
true
```
"""
function check_reversibility(sys::SpatialDynamicsSystem,u,μ)
    s,x,p,R = _sp_inputs(sys,u,μ)
    v = R*evaluate_rhs(s,x,p)
    max_error = norm(v + evaluate_rhs(s,R*x,p),Inf)
    return (; max_error, is_reversible=max_error <= _tight_tol(eltype(x))*(1+norm(v,Inf)))
end

function _sp_linearization(sys,u,μ,j)
    s,x,p,R = _sp_inputs(sys,u,μ)
    _check_param_index(s.param_dim,j)
    L = evaluate_state_jacobian(s,x,p)
    tol = _tight_tol(eltype(x))*(1+norm(L))*(1+norm(R))
    norm(evaluate_rhs(s,x,p)) <= tol*(1+norm(x)) && norm(R*x-x) <= tol*(1+norm(x)) ||
        throw(ArgumentError("A symmetric equilibrium is required."))
    norm(L*R+R*L) <= tol || throw(ArgumentError("The linearization must anticommute with R."))
    return s,x,p,R,L
end

# Fix the null-vector scale with a coordinate border. Refinement avoids losing
# half the working precision at an eigenvalue with a length-two Jordan chain.
function _sp_pair(M,R)
    E = eltype(M)
    T = real(E)
    tol = 64*eps(T)*size(M,1)*(1+norm(M))
    Z = generic_nullspace(M; atol=tol)
    W = generic_nullspace(M'; atol=tol)
    size(Z,2) == size(W,2) == 1 ||
        throw(ArgumentError("The selected eigenvalue must have geometric multiplicity one."))
    z,w = Z[:,1],W[:,1]
    e = zeros(E,length(z))
    k = findfirst(v -> abs(v) > sqrt(eps(T)),z)
    e[k] = one(E)
    z,_ = bordered_complex_solve(M,w,e,zero(E),zero(z),one(E))
    r = R*conj(z)
    if E <: Real
        parity = dot(z,r) > 0 ? 1 : -1
        z = (z + parity*r)/2
        z /= z[k]
    else
        parity = 1
        z = norm(z+r) >= norm(z-r) ? z+r : im*(z-r)
        z /= abs(z[k])
    end
    norm(M*z) <= tol*norm(z) || throw(ArgumentError("The selected frequency is off resonance."))
    return z,w,parity,e
end

function _sp_chain(M,R)
    z,w,parity,e = _sp_pair(M,R)
    E = eltype(M)
    tol = 256*eps(real(E))*size(M,1)*(1+norm(M))
    v,_ = bordered_complex_solve(M,w,e,zero(E),z,zero(E))
    v = (v - parity*(R*conj(v)))/2
    norm(M*v-z) <= tol*(1+norm(v)+norm(z)) && abs(dot(w,v)) > tol ||
        throw(ArgumentError("A Jordan chain of length exactly two is required."))
    b,_ = bordered_complex_solve(M',z,v,zero(E),zero(z),one(E))
    a,_ = bordered_complex_solve(M',z,v,zero(E),b,zero(E))
    return z,v,a,b,parity
end

function _sp_frequency(L,k0,mult)
    T = eltype(L)
    if k0 !== nothing
        return _check_pos_real(T,"k0",k0)
    elseif size(L,1) == 4
        # The remaining two eigenvalues for mult=1 are both zero.
        k2 = -sum(L .* transpose(L))/(2mult)
        k2 > 0 || throw(ArgumentError("There is no nonzero imaginary collision."))
        return sqrt(k2)
    end
    vals = generic_eigen(L; vectors=false).values
    τ = 16*sqrt(eps(T))*(1+norm(L))
    ks = [imag(t) for t in vals if imag(t)>τ && abs(real(t))<=τ]
    length(ks)==mult || throw(ArgumentError("Specify the isolated positive frequency k0."))
    return sum(ks)/mult
end

function _sp_zero_data(s,x,p,R,L,j)
    T = eltype(x)
    z,v,a,b,parity = _sp_chain(L,R)
    norm(evaluate_param_jacobian(s,x,p,j)) <= _tight_tol(T)*(1+norm(L)) ||
        throw(ArgumentError("Translate the equilibrium branch to zero before reducing it."))
    return z,v,a,b,parity
end

"""
    reversible_02_normal_form(sys::SpatialDynamicsSystem, u, μ; param_index = 1)

Compute the nilpotent Jordan chain and its dual at a persistent equilibrium.
The first nonzero component of `ζ₀` is one. The expansion uses ordinary
monomial coefficients, so that `Φ = A²φ20 + ABφ11 + B²φ02 + δAφ101 + …`
and `B′ = c1 δ A + c2 A² + c3 A³ + …` for parameter increment `δ`.
The negative parity case permits an additional `AB` term, recorded by
`kind = :minus_drift` if present. See [Haragus and Iooss (2011)](@cite:Haragus2011),
equations (1.19), (1.24)–(1.25), (1.31) and Exercises 1.12 and 1.14.

```jldoctest
julia> using WaveBifurcations

julia> nf = reversible_02_normal_form(kdv_spatial_system(), zeros(2), [0.]);

julia> (nf.c1,nf.c2,nf.c3) == (1.,-1.5,0.)
true
```
"""
function reversible_02_normal_form(sys::SpatialDynamicsSystem,u,μ; param_index=1)
    s,x,p,R,L = _sp_linearization(sys,u,μ,param_index)
    z,v,a,b,parity = _sp_zero_data(s,x,p,R,L,param_index)
    T = eltype(x)
    B(y,t) = multilinear_B(s,x,p,y,t)
    solve(f) = first(bordered_complex_solve(L,v,a,zero(T),f,zero(T)))
    F20,F11,F02 = B(z,z)/2,B(z,v),B(v,v)/2
    c2 = parity == 1 ? dot(b,F20) : zero(T)
    h20 = solve(c2*v-F20)
    drift = dot(b,F11-2h20)
    h11 = solve(2h20 + drift*v-F11)
    # The B² solvability condition fixes the unused ζ₀ component of h20.
    shift = dot(b,F02-h11)
    h20 += (shift/2)*z
    h11 += shift*v
    h02 = solve(h11-F02)
    Fa = mixed_df_du_dalpha(s,x,p,z,param_index)
    c1 = dot(b,Fa)
    h101 = solve(c1*v-Fa)
    c3 = dot(b,multilinear_C(s,x,p,z,z,z)/6 + B(z,h20) - c2*h11)
    kind = parity == 1 ? :plus : abs(drift) <= _tight_tol(T) ? :minus : :minus_drift
    return Reversible02NormalForm(x,p,kind,c1,c2,c3,z,v,a,b,h20,h11,h02,h101)
end

function _sp_half_segment(profile,δ,L,n,degree)
    T = typeof(δ)
    length = _check_pos_real(T,"half_length",L)
    mesh = CollocationMesh(n,degree; T)
    values = reduce(hcat,[profile(length*t) for t in mesh_base_grid(mesh)])
    return OrbitSegment(mesh,values,length,δ; converged=false,residual_norm=T(Inf),
                        metadata=(; half_length=length,parameter_increment=δ))
end

"""
    reversible_02_solitary_predictor(nf, μ_val; half_length = 20, n_intervals = 24, degree = 4)

Sample the symmetric half pulse from crest to tail for the parameter
increment `μ_val`. The quadratic truncation gives a squared hyperbolic
secant as in [Korteweg and de Vries (1895)](@cite:Korteweg1895), equation
(17). The focusing cubic truncation gives a hyperbolic secant by the first
integral in [Haragus and Iooss (2011)](@cite:Haragus2011), equation (1.12).
The returned segment includes the quadratic change of coordinates.

```jldoctest
julia> using WaveBifurcations

julia> nf = reversible_02_normal_form(kdv_spatial_system(), zeros(2), [0.]);

julia> reversible_02_solitary_predictor(nf, 1.).values[:,1] == [1.,0.]
true
```
"""
function reversible_02_solitary_predictor(nf::Reversible02NormalForm{T},μ_val;
        half_length=20, n_intervals=24, degree=4) where T
    δ = T(μ_val)
    a = _check_pos_real(T,"c1 times the parameter increment",nf.c1*δ)
    nf.kind == :minus_drift && throw(ArgumentError("The AB term prevents the sech reduction."))
    quadratic = abs(nf.c2) > _tight_tol(T)
    quadratic || nf.c3 < 0 || throw(ArgumentError("A focusing cubic is required."))
    h = quadratic ? -3a/(2nf.c2) : sqrt(-2a/nf.c3)
    k = sqrt(a)
    return _sp_half_segment(δ,half_length,n_intervals,degree) do t
        y = quadratic ? k*t/2 : k*t
        A = h/cosh(y)^(quadratic ? 2 : 1)
        B = -k*tanh(y)*A
        nf.u + A*nf.zeta0 + B*nf.zeta1 + A^2*nf.phi20 + (A*B)*nf.phi11 +
            B^2*nf.phi02 + (A*δ)*nf.phi101
    end
end

"""
    hamiltonian_hopf_normal_form(sys::SpatialDynamicsSystem, u, μ; k0 = nothing, param_index = 1)

Reduce a nonsemisimple pair at `±i k0` using [Haragus and Iooss (2011)](@cite:Haragus2011),
Lemma 3.17 in Chapter 4 and Appendix D.2. The state begins with
`2 real(A ζ₀ + B ζ₁)`, with unit modulus for the first nonzero entry
of `ζ₀`. The polynomials in `A′ = i k0 A + B + i A P` and
`B′ = i k0 B + i B P + A Q` have coefficients `(p1,p2,p3)` and
`(q1,q2,q3)` multiplying the parameter increment, `abs2(A)` and
`imag(conj(A) B)` respectively. Focusing requires `q2 < 0`.
The same calculation applies to reversible fields without an energy integral.

```jldoctest
julia> using WaveBifurcations

julia> nf = hamiltonian_hopf_normal_form(kawahara_spatial_system(), zeros(4), [2.]);

julia> nf.q2 ≈ -19/18 && nf.q1 ≈ -1/4
true
```
"""
function hamiltonian_hopf_normal_form(sys::SpatialDynamicsSystem,u,μ; k0=nothing,param_index=1)
    s,x,p,R,L = _sp_linearization(sys,u,μ,param_index)
    k = _sp_frequency(L,k0,2)
    z,v,a,b,_ = _sp_chain(L-im*k*I,R)
    B(y,t) = multilinear_B(s,x,p,y,t)
    C(y,t,w) = multilinear_C(s,x,p,y,t,w)
    F0,F2 = lu(-L),lu(2im*k*I-L)
    # Equations (D.26)–(D.28) include motion of the base equilibrium.
    xμ = F0 \ evaluate_param_jacobian(s,x,p,param_index)
    derivative(y) = mixed_df_du_dalpha(s,x,p,y,param_index) + B(y,xμ)
    dz,dv = derivative(z),derivative(v)
    q1 = real(dot(b,dz))
    p1 = imag(dot(a,dz) + dot(b,dv))/2

    # Ordinary coefficients of A², AĀ, AB, AḂ, B² and BḂ. The nilpotent
    # part B∂A + B̄∂Ā couples the six equations within each harmonic.
    Z,V = conj(z),conj(v)
    h20 = F2 \ (B(z,z)/2)
    h11 = F0 \ B(z,Z)
    hAB = F2 \ (B(z,v)-2h20)
    hAV = F0 \ (B(z,V)-h11)
    hBB = F2 \ (B(v,v)/2-hAB)
    hBV = F0 \ (B(v,V)-hAV-conj(hAV))

    # Resonant right sides of (D.39)–(D.43). Project onto *both* dual
    # vectors to eliminate the free components of the cubic transformation.
    f0 = B(z,h11) + B(Z,h20) + C(z,z,Z)/2
    f1 = B(z,hAV) + B(V,h20) + C(z,z,V)/2
    f2 = B(z,conj(hAV)) + B(v,h11) + B(Z,hAB) + C(z,v,Z)
    f3 = B(v,conj(hAV)) + B(Z,hBB) + C(v,v,Z)/2
    f4 = B(z,hBV) + B(v,hAV) + B(V,hAB) + C(z,v,V)
    q2 = real(dot(b,f0))
    p2 = imag(3dot(a,f0) + dot(b,f1+f2))/4
    q3 = 2*(imag(dot(a,f0)+dot(b,f1))-p2)
    p3 = real(dot(b,2*f3-f4) + dot(a,f2-2*f1))/3
    return HamiltonianHopfNormalForm(x,p,k,q1,q2,q3,p1,p2,p3,z,v,a,b,q2<0)
end

"""
    hamiltonian_hopf_envelope_predictor(nf, μ_val; phase = 0, half_length = 25,
                                        n_intervals = 30, degree = 4)

Sample the bright half pulse of [Haragus and Iooss (2011)](@cite:Haragus2011),
Chapter 4, pp. 221–223, from its symmetry section toward the tail.
The parameter is an increment with `q1*μ_val > 0`. The phase includes
the frequency shift and the integrated nonlinear shift. Use zero or π
at the centre for a reversible pulse. The lift uses the linear Jordan basis.

```jldoctest
julia> using WaveBifurcations

julia> nf = hamiltonian_hopf_normal_form(kawahara_spatial_system(), zeros(4), [2.]);

julia> hamiltonian_hopf_envelope_predictor(nf, -0.1).values[1,1] > 0
true
```
"""
function hamiltonian_hopf_envelope_predictor(nf::HamiltonianHopfNormalForm{T},μ_val;
        phase=0,half_length=25,n_intervals=30,degree=4) where T
    nf.focusing || throw(ArgumentError("A bright envelope requires q2 < 0."))
    δ = T(μ_val)
    k = sqrt(_check_pos_real(T,"q1 times the parameter increment",nf.q1*δ))
    h = k*sqrt(-2/nf.q2)
    return _sp_half_segment(δ,half_length,n_intervals,degree) do t
        g = tanh(k*t)
        θ = T(phase) + (nf.k0+nf.p1*δ)*t - (2nf.p2*k/nf.q2)*g
        A = (h/cosh(k*t))*cis(θ)
        nf.u + 2real.(A*(nf.zeta0-k*g*nf.zeta1))
    end
end

"""
    reversible_02_hopf_normal_form(sys::SpatialDynamicsSystem, u, μ; k0 = nothing, param_index = 1)

Couple the even zero mode to one oscillatory mode in the notation of
[Haragus and Iooss (2011)](@cite:Haragus2011), Chapter 4, equation (3.7).
The five coefficients give `A″ = c1 δ A + c2 A² + c3 |C|²` and
`C′ = i(k0 + d1 δ + d2 A)C` to leading order. The parameter increment
is `δ` and the tail in physical coordinates is `2 real(C ξ₀)`.

```jldoctest
julia> using WaveBifurcations

julia> s = water_wave_reversible_system();

julia> reversible_02_hopf_normal_form(s,zeros(4),[1.,0.3]).k0 ≈ sqrt(1.5)
true
```
"""
function reversible_02_hopf_normal_form(sys::SpatialDynamicsSystem,u,μ; k0=nothing,param_index=1)
    s,x,p,R,L = _sp_linearization(sys,u,μ,param_index)
    k = _sp_frequency(L,k0,1)
    z,v,_,b,parity = _sp_zero_data(s,x,p,R,L,param_index)
    parity == 1 || throw(ArgumentError("The oscillatory coupling requires an even zero mode."))
    ξ,w,_,_ = _sp_pair(L-im*k*I,R)
    abs(dot(ξ,w)) > _tight_tol(eltype(x)) || throw(ArgumentError("The tail mode must be simple."))
    w /= dot(ξ,w)
    B(y,t) = multilinear_B(s,x,p,y,t)
    D(y) = mixed_df_du_dalpha(s,x,p,y,param_index)
    return Reversible02HopfNormalForm(x,p,k,dot(b,D(z)),dot(b,B(z,z))/2,
        real(dot(b,B(ξ,conj(ξ)))),imag(dot(w,D(ξ))),imag(dot(w,B(z,ξ))),z,v,ξ)
end

"""
    wilton_critical_bond(m::Integer = 2; kd = Inf)

Compute the wavenumber Bond number `τ=σk²/(ρg)` at equality of phase
speeds for modes one and `m`. The nondimensional depth `kd` is positive.
Equation (3) of [Trichtchenko, Deconinck and Wilkening (2016)](@cite:Trichtchenko2016)
gives `m(1+τ)tanh(kd)=(1+m²τ)tanh(m kd)`. The deep limit is `1/m`,
consistent with [McGoldrick (1970)](@cite:McGoldrick1970), equation (2.8).

```jldoctest
julia> using WaveBifurcations

julia> wilton_critical_bond()
0.5
```
"""
function wilton_critical_bond(m::Integer=2;kd=Inf)
    m = _check_pos_int("m",m;min_val=2)
    h = float(kd)
    h>0 || throw(ArgumentError("Depth must be positive."))
    T = typeof(h)
    isinf(h) && return one(T)/m
    t = tanh(h)
    if m*h < 1
        # Track j−tanh(jh)/tanh(h) without subtracting two nearly equal numbers.
        r,d = one(T),zero(T)
        for j in 2:m
            z = t^2*r
            r,d = (r+1)/(1+z),(d+j*z)/(1+z)
        end
        return d/(m*(m*r-1))
    end
    tm = tanh(m*h)
    return (m*t-tm)/(m*(m*tm-t))
end

# Surface Taylor expansion of the free-boundary equations (1a)–(1d) in
# Trichtchenko et al. The key (i,j,n) represents a^i b^j exp(inx).
# For even waves η and φ_x are real Fourier series, φ and φ_z are i times
# real Fourier series. This convention keeps every calculation real.
function _wilton_euler(m,h,c,τ)
    T = typeof(c)
    Series = Dict{NTuple{3,Int},T}
    d(n) = abs(n)*tanh(abs(n)*h)
    η,φ = Series(),Series()
    for (i,j,n) in ((1,0,1),(0,1,m))
        η[i,j,n] = η[i,j,-n] = one(T)/2
        φ[i,j,n] = -c*n/(2d(n))
        φ[i,j,-n] = -φ[i,j,n]
    end
    function accumulate!(x,y,mult)
        for (k,v) in y
            x[k] = get(x,k,zero(T))+mult*v
        end
        return x
    end
    function product(x,y,order)
        r = Series()
        for ((i,j,n),v) in x, ((a,b,k),w) in y
            i+j+a+b<=order || continue
            # Beyond cubic order only the two lowest resonant monomials
            # are needed. Each uses fundamentals of a single orientation.
            if i+j+a+b>3 && (j+b>1 || abs(n+k)!=abs(i+a-m*(j+b)))
                continue
            end
            key = (i+a,j+b,n+k)
            r[key] = get(r,key,zero(T))+v*w
        end
        return r
    end
    coeff = Series()
    for order in 2:max(m,3)
        # Continue the potential harmonically from z=0, imposing a rigid
        # bottom. Consecutive vertical derivatives alternate d(n) and n².
        U,W = Series(),Series()
        power = Series((0,0,0)=>one(T))
        for l in 0:order-1
            X,Z = Series(),Series()
            for (key,v) in φ
                n = key[3]
                f = T(n)^(2*(l÷2))*v
                X[key] = -n*f*(iseven(l) ? one(T) : d(n))
                Z[key] = f*(iseven(l) ? d(n) : n^2)
            end
            accumulate!(U,product(X,power,order),one(T))
            accumulate!(W,product(Z,power,order),one(T))
            power = product(power,η,order)
            for key in keys(power)
                power[key] /= l+1
            end
        end
        Hx = Series(k=>k[3]*v for (k,v) in η)
        Hxx = Series(k=>-k[3]^2*v for (k,v) in η)
        K = accumulate!(product(U,Hx,order),W,-1)
        accumulate!(K,Hx,-c)
        D = accumulate!(copy(η),U,-c)
        accumulate!(D,product(U,U,order),one(T)/2)
        accumulate!(D,product(W,W,order),-one(T)/2)
        # Curvature involves (1−Hx²)^(-3/2) after extracting i from η_x.
        sx = product(Hx,Hx,order)
        f = -τ
        for l in 0:(order-1)÷2
            accumulate!(D,Hxx,f)
            Hxx = product(Hxx,sx,order)
            f *= T(2l+3)/(2l+2)
        end
        for key in union(keys(K),keys(D))
            i,j,n = key
            i+j==order && n>0 || continue
            g = get(K,key,zero(T))
            rhs = get(D,key,zero(T))+c*n*g/d(n)
            if n==1 || n==m
                # The speed derivative of the linear symbol on cos(nx)
                # contributes −c n²/d(n) to its positive Fourier coefficient.
                coeff[key] = rhs*d(n)/(c*n^2)
                y = zero(T)
            else
                y = -rhs/(1+τ*n^2-c^2*n^2/d(n))
            end
            η[key] = η[i,j,-n] = y
            φ[key] = (g-c*n*y)/d(n)
            φ[i,j,-n] = -φ[key]
        end
    end
    getc(i,j,n) = get(coeff,(i,j,n),zero(T))
    return (; alpha=getc(m-1,1,1),beta=getc(m,0,m),
            g11=getc(3,0,1),g12=getc(1,2,1),g21=getc(2,1,m),g22=getc(0,3,m))
end

function _wilton_result(m,τ,c,t,slope,amp,meta)
    T = typeof(c)
    a = _check_pos_real(T,"eps_amp",amp)
    branches = NamedTuple[]
    # On the reflection-fixed slice b=z*a. The first two projected
    # equations determine the speed shift and z by eliminating that shift.
    if m==2
        ratios = _sp_real_roots(T[-t.beta,0,t.alpha])
    else
        power = a^(m-3)
        ratios = _sp_real_roots(T[-t.beta*power,t.g11-t.g21,t.alpha*power,t.g12-t.g22])
    end
    for z in ratios
        δ = m==2 ? a*t.alpha*z : a^2*(t.g11+t.g12*z^2+t.alpha*z*a^(m-3))
        label = m==2 ? (z>0 ? :elevation : :dimpled) : :mixed
        push!(branches,(; kind=label,a1=a,a2=a*z,am=a*z,ratio=z,phase_speed=c+δ,
                         speed_correction=δ))
    end
    meta[:cubic] = (t.g11,t.g12,t.g21,t.g22)
    meta[:order] = m
    return WiltonRippleNormalForm((1,m),τ,c,t.alpha,t.beta,t.g11,t.g22,slope,branches,meta)
end

"""
    wilton_ripple_normal_form(; m = 2, kd = Inf, eps_amp = 0.05, T = Float64)
    wilton_ripple_normal_form(sys, u, params; m = 2, param_index = 1, kernel = nothing,
                              eps_amp = 0.05)

Compute resonant terms for harmonics one and `m` on the reflection-fixed
slice. In units `g=k=1` the first method expands the free-surface conditions
of [Trichtchenko et al. (2016)](@cite:Trichtchenko2016), equations (1a)–(1d),
at zero mean elevation. The second accepts a system with a speed parameter
and two reflection-fixed kernel columns ordered by harmonic. A full
four-column basis uses the order cosine, sine for each successive mode
as in Chapter XX, equations (1.7)–(1.10) of
[Golubitsky, Stewart and Schaeffer (1988)](@cite:Golubitsky1988).
Supply `kernel` to fix the order and physical amplitude normalization when
the numerical nullspace basis mixes modes. Missing physical Bond data in a
general system are represented by NaN.

The resonant coefficients `alpha,beta` multiply `conj(a)^(m−1)b` and `a^m`
in the speed equations `δc a` and `δc b`. The four entries of `metadata[:cubic]`
multiply `a|a|², a|b|², b|a|², b|b|²` at fixed critical speed. The detuning
slope differentiates the difference of linear speeds with respect to `τ`.
The real branch predictions use cosine amplitudes and the leading resonant
terms. For `m>3` these retain the first phase coupling alongside the cubics,
without all intervening higher powers. See the expansion method of
[Langer, Trichtchenko and Akers (2024)](@cite:Langer2024), Sections 2–3.
At infinite depth and `m=2` this gives `b=±a/2` and `δc=±c₀a/4` as in
[McGoldrick (1970)](@cite:McGoldrick1970), equation (3.2).

```jldoctest
julia> using WaveBifurcations

julia> nf = wilton_ripple_normal_form();

julia> length(nf.branches)==2 && all(b->abs(b.ratio) ≈ 0.5, nf.branches)
true
```
"""
function wilton_ripple_normal_form(;m=2,kd=Inf,eps_amp=0.05,T=Float64)
    m = _check_pos_int("m",m;min_val=2)
    h = T(kd)
    τ = wilton_critical_bond(m;kd=h)
    c = sqrt((1+τ)*tanh(h))
    slope = (tanh(h)-m*tanh(m*h))/(2c)
    t = _wilton_euler(m,h,c,τ)
    return _wilton_result(m,τ,c,t,slope,eps_amp,Dict{Symbol,Any}(:kd=>h,:model=>:Euler))
end

# Recover the first phase-coupling terms of order m>3 by solving the range
# equations recursively along a+z*b. Interpolation in z is polynomial exact.
function _wilton_high(sys,x,p,m,t,idx)
    T = eltype(x)
    n = length(x)
    L = evaluate_state_jacobian(sys,x,p)
    k = size(t.m,1)
    F = lu([L t.kernel; t.adjoint' zeros(T,k,k)])
    function ray(z)
        u = [ContinuationJet(x[i],t.kernel[i,idx[1]]+z*t.kernel[i,idx[2]],m) for i in 1:n]
        pj = [ContinuationJet(v,m) for v in p]
        for order in 2:m
            f = [jet_coeff(q,order) for q in sys.rhs(u,pj)]
            order==m && return -(t.m \ (t.adjoint'*f))[idx]
            w = F \ vcat(-f,zeros(T,k))
            for i in 1:n
                u[i].coeffs[order+1] = w[i]
            end
        end
    end
    z = T.(0:m) .- T(m)/2
    polynomial = [a^j for a in z,j in 0:m] \ reduce(hcat,ray.(z))'
    return polynomial[2,1],polynomial[1,2]
end

function wilton_ripple_normal_form(sys::AbstractBifurcationSystem,u,params;
        m=2,param_index=1,kernel=nothing,eps_amp=0.05)
    m = _check_pos_int("m",m;min_val=2)
    T = _promote_float_type(u,params)
    x,p = _as_float_vec(T,u),_as_float_vec(T,params)
    t = _pde_tensors(sys,x,p,param_index,kernel)
    k = size(t.m,1)
    k in (2,4) || throw(ArgumentError("Use two cosine modes or two cosine and sine pairs."))
    idx = k==2 ? [1,2] : [1,3]
    if k==4
        odd = [2,4]
        coupling = max(norm(t.m[odd,idx]),norm(t.q[odd,idx,idx]),norm(t.c[odd,idx,idx,idx]))
        coupling <= 1024eps(T)*max(1,norm(t.m),norm(t.q),norm(t.c)) ||
            throw(ArgumentError("The supplied cosine modes do not form a reflection-fixed slice."))
    end
    g(i,j,l) = -(t.m \ t.c[:,idx[i],idx[j],idx[l]])[idx]
    alpha,beta = if m==2
        -(t.m \ t.q[:,idx[1],idx[2]])[idx[1]],-(t.m \ t.q[:,idx[1],idx[1]])[idx[2]]/2
    elseif m==3
        g(1,1,2)[1]/2,g(1,1,1)[2]/6
    else
        _wilton_high(sys,x,p,m,t,idx)
    end
    data = (; alpha,beta,g11=g(1,1,1)[1]/6,g12=g(1,2,2)[1]/2,
                    g21=g(1,1,2)[2]/2,g22=g(2,2,2)[2]/6)
    meta = Dict{Symbol,Any}(:model=>:projected,:kernel=>t.kernel,:parameter=>param_index)
    return _wilton_result(m,T(NaN),p[param_index],data,T(NaN),eps_amp,meta)
end
