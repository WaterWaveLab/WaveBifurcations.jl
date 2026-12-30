# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

export iterate_map, iterated_map_system, map_fixed_point_problem,
       detect_map_bifurcations, locate_map_bifurcation, continue_map_fold,
       continue_map_flip, continue_map_neimark_sacker, map_fold_normal_form,
       map_flip_normal_form, map_neimark_sacker_normal_form, map_resonance_normal_form,
       switch_map_period_doubling, poincare_map_system

"""
    iterate_map(sys::DiscreteMapSystem, x, α, k::Integer = 1)

Apply the map `k` times at fixed parameters, as in [Kuznetsov (2023)](@cite:Kuznetsov2023a),
Chapter 4. Zero iterations return a copy. Taylor coefficients propagate through every step.

```jldoctest
julia> using WaveBifurcations

julia> g = DiscreteMapSystem((x,p) -> p[1]*x; state_dim=1);

julia> iterate_map(g, [1.0], [2.0], 3)
1-element Vector{Float64}:
 8.0
```
"""
function iterate_map(sys::DiscreteMapSystem, x, α, k::Integer=1)
    _check_pos_int("k", k; min_val=0)
    y = collect(x)
    for _ in 1:k
        y = evaluate_rhs(sys, y, α)
    end
    return y
end

"""
    iterated_map_system(sys::DiscreteMapSystem, k::Integer)

Return the positive iterate whose fixed points include all periods dividing `k`.
The derivatives of a composition use Taylor jets of the original map.
See [Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 4.4.

```jldoctest
julia> using WaveBifurcations

julia> g = DiscreteMapSystem((x,p) -> [x[1]^2]; state_dim=1);

julia> evaluate_state_jacobian(iterated_map_system(g,2), [2.0], [0.0])[1]
32.0
```
"""
function iterated_map_system(sys::DiscreteMapSystem, k::Integer)
    _check_pos_int("iterate", k)
    k == 1 && return sys
    return DiscreteMapSystem((x,p) -> iterate_map(sys,x,p,k);
        state_dim=sys.state_dim, param_dim=sys.param_dim, param_names=sys.param_names)
end

function _cm_set(p, i, v)
    out = collect(promote_type(eltype(p),typeof(v)), p)
    out[i] = v
    return out
end

function _cm_params(sys, p, T)
    a = _as_float_vec(T, p)
    length(a) == sys.param_dim || throw(DimensionMismatch("Wrong parameter dimension."))
    all(isfinite,a) || throw(ArgumentError("Parameters must be finite."))
    return a
end

"""
    map_fixed_point_problem(sys::DiscreteMapSystem, base_params, param_index=1; iterate=1)

Build the residual `Gᵏ(x,α) − x` with its state and active parameter derivatives for
`WaveContinuation`. See [Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 10.2.2.

```jldoctest
julia> using WaveBifurcations, WaveContinuation

julia> g = DiscreteMapSystem((x,p) -> p[1]*x; state_dim=1);

julia> evaluate_residual(map_fixed_point_problem(g,[1.0]), [2.0], 1.0) == [0.0]
true
```
"""
function map_fixed_point_problem(sys::DiscreteMapSystem, base_params, param_index=1; iterate=1)
    i = _check_param_index(sys.param_dim,param_index)
    p = _cm_params(sys,base_params,_promote_float_type(base_params))
    g = iterated_map_system(sys,iterate)
    residual(x,a) = evaluate_rhs(g,x,_cm_set(p,i,a)) - x
    function jacobian(x,a)
        α = _cm_set(p,i,a)
        return evaluate_state_jacobian(g,x,α) - I, evaluate_param_jacobian(g,x,α,i)
    end
    return ZeroProblem(residual; jacobian, parameter_name=sys.param_names[i])
end

function _cm_mode(A, λ)
    e = generic_eigen(A)
    q = e.vectors[:,argmin(abs.(e.values .- λ))]
    t = q[argmax(abs.(q))]
    q .*= conj(t)/abs(t)
    v = isreal(λ) ? real.(q) : q
    return v / norm(v)
end

function _cm_pair(A, λ)
    q = _cm_mode(A,λ)
    p = _cm_mode(transpose(A),conj(λ))
    return q,p
end

function _cm_ns_angle(vals, θ=nothing)
    T = real(eltype(vals))
    !isnothing(θ) && return T(θ)
    z = filter(v -> imag(v) > 16eps(T)*max(one(T),abs(v)), vals)
    isempty(z) && throw(ArgumentError("A nonreal multiplier pair is required."))
    return angle(z[argmin(abs.(abs.(z) .- 1))])
end

function _cm_resonance(θ::T) where T
    for (n,r) in enumerate((:R1,:R2,:R3,:R4))
        abs(cis(n*θ)-1) <= 8sqrt(eps(T)) && return r
    end
    return :none
end

function _cm_border(A,b,c)
    return [A b; c' zero(eltype(A))]
end

function _cm_projected(A,q,p,r)
    return (_cm_border(A,q,p) \ [r; zero(eltype(A))])[1:end-1]
end

function _map_data(sys,x,params,k)
    T = _promote_float_type(x,params)
    g = iterated_map_system(sys,k)
    u,p = _as_float_vec(T,x),_cm_params(g,params,T)
    length(u) == g.state_dim || throw(DimensionMismatch("Wrong map dimension."))
    A = evaluate_state_jacobian(g,u,p)
    B(v,w) = multilinear_B(g,u,p,v,w)
    C(v,w,z) = multilinear_C(g,u,p,v,w,z)
    D(v,w,z,r) = multilinear_D(g,u,p,v,w,z,r)
    E(v,w,z,r,t) = multilinear_E(g,u,p,v,w,z,r,t)
    return (;g,u,p,A,B,C,D,E,T)
end

# The real centre coordinate measures distance along a unit vector. In a
# complex plane q'q = 1/2 gives physical radius |z| for a circular oscillator.
function _map_basis(A,λ)
    q,p = _cm_pair(A,λ)
    T = eltype(A)
    isreal(λ) || (q /= sqrt(T(2)))
    abs(dot(p,q)) > 16eps(T) || throw(ArgumentError("The critical multiplier must be simple."))
    return q,p/dot(q,p)
end

"""
    map_fold_normal_form(sys, x, params; iterate=1)

Project the quadratic fold coefficient `a` and the cubic `c_cusp` in the gauge
`pᵀh₂ = 0`. The cubic classifies a cusp when `a` vanishes.
See [Kuznetsov (2023)](@cite:Kuznetsov2023a), equations (5.40) and (9.155),
and [Kuznetsov and Meijer (2005)](@cite:Kuznetsov2005a), Section 4.1.

```jldoctest
julia> using WaveBifurcations

julia> g = DiscreteMapSystem((x,p) -> [x[1]+x[1]^2+p[1]]; state_dim=1);

julia> map_fold_normal_form(g,[0.0],[0.0]).a
1.0
```
"""
function map_fold_normal_form(sys::DiscreteMapSystem,x,params; iterate=1)
    (;u,p,A,B,C,T) = _map_data(sys,x,params,iterate)
    q,l = _map_basis(A,one(T))
    r = B(q,q)
    a = dot(l,r)/2
    h = _cm_projected(I-A,q,l,r)
    c = dot(l,C(q,q,q)+3B(q,h))/6
    return MapFoldNormalForm(u,p,a,c,q,l,abs(a)>_default_tol(T))
end

function _map_flip_terms(data)
    (;A,B,C,T) = data
    q,l = _map_basis(A,-one(T))
    h2 = (I-A) \ B(q,q)
    r3 = C(q,q,q) + 3B(q,h2)
    return (;q,l,h2,r3,b=dot(l,r3)/6)
end

"""
    map_flip_normal_form(sys, x, params; iterate=1)

Compute the cubic `b` of `z ↦ −z + b z³ + c_gpd z⁵` and the quintic in the
gauge `pᵀh₃ = 0`. Positive `b` is supercritical. The quintic tests a generalized
flip when `b` vanishes. See [Kuznetsov (2023)](@cite:Kuznetsov2023a),
equation (5.44) and Section 9.9.2, and
[Kuznetsov and Meijer (2005)](@cite:Kuznetsov2005a), Section 4.2.

```jldoctest
julia> using WaveBifurcations

julia> g = DiscreteMapSystem((x,p) -> [p[1]*x[1]*(1-x[1])]; state_dim=1);

julia> map_flip_normal_form(g,[2/3],[3.0]).b ≈ 9
true
```
"""
function map_flip_normal_form(sys::DiscreteMapSystem,x,params; iterate=1)
    data = _map_data(sys,x,params,iterate)
    (;u,p,A,B,C,D,E) = data
    (;q,l,h2,r3,b) = _map_flip_terms(data)
    h3 = _cm_projected(-I-A,q,l,r3)
    # The composition h₂(-z+bz³)²/2 contributes -b h₂ z⁴.
    h4 = (I-A) \ (4B(q,h3)+3B(h2,h2)+6C(q,q,h2)+D(q,q,q,q)+24b*h2)
    d = dot(l,5B(q,h4)+10B(h2,h3)+10C(q,q,h3)+15C(q,h2,h2)+
              10D(q,q,q,h2)+E(q,q,q,q,q))/120
    return MapFlipNormalForm(u,p,b,d,q,l,b>0)
end

function _map_complex_terms(data,θ)
    (;A,B,C) = data
    λ = cis(θ)
    q,l = _map_basis(A,λ)
    r = conj.(q)
    h11 = (I-A) \ B(q,r)
    h20 = if _cm_resonance(θ) === :R3
        _cm_projected(λ^2*I-A,r,conj.(l),B(q,q))
    else
        (λ^2*I-A) \ B(q,q)
    end
    R = C(q,q,r) + B(r,h20) + 2B(q,h11)
    c = dot(l,R)/2
    return (;λ,q,r,l,h11,h20,R,c)
end

# Solve H(G(z)) = F(H(z)) with factorial denominators. Only h₃₀, h₂₁,
# h₃₁ and h₂₂ are needed at degree five. Projection removes h₂₁ itself.
function _map_l2(data,m)
    (;A,B,C,D,E,T) = data
    (;λ,q,r,l,h11,h20,R,c) = m
    minimum(abs(λ^j-1) for j in 1:6) > 8sqrt(eps(T)) ||
        throw(ArgumentError("Chenciner reduction requires nonresonance through order six."))
    h02 = conj.(h20)
    h30 = (λ^3*I-A) \ (C(q,q,q)+3B(q,h20))
    h21 = _cm_projected(λ*I-A,q,l,R)
    h12 = conj.(h21)
    h31 = (λ^2*I-A) \ (D(q,q,q,r)+3C(q,q,h11)+3C(q,r,h20)+3B(q,h21)+
                          3B(h11,h20)+B(r,h30)-6λ*c*h20)
    h22 = (I-A) \ (D(q,q,r,r)+C(q,q,h02)+C(r,r,h20)+4C(q,r,h11)+B(h20,h02)+
                    2B(h11,h11)+2B(q,h12)+2B(r,h21)-8real(conj(λ)*c)*h11)
    R32 = E(q,q,q,r,r)+D(q,q,q,h02)+6D(q,q,r,h11)+3D(q,r,r,h20)+
          3C(q,h20,h02)+6C(q,h11,h11)+3C(q,q,h12)+6C(q,r,h21)+
          6C(r,h11,h20)+C(r,r,h30)+3B(h20,h12)+6B(h11,h21)+
          3B(q,h22)+B(h02,h30)+2B(r,h31)
    return real(conj(λ)*dot(l,R32))/12 + imag(conj(λ)*c)^2/2
end

"""
    map_neimark_sacker_normal_form(sys, x, params; iterate=1, theta=nothing, compute_chenciner=false)

Use `x − x₀ = q z + conj(q z) + …` with `qᴴq = 1/2` and `pᴴq = 1`.
The radial coefficient is `d = Re(exp(−iθ)c₁)`. Request the quintic radial
coefficient at a Chenciner point only away from resonances through order six.
Strong resonances require separate classification. See [Kuznetsov (2023)](@cite:Kuznetsov2023a),
equations (5.51), (9.23) and Section 9.9.3, and
[Kuznetsov and Meijer (2005)](@cite:Kuznetsov2005a), Section 4.3.

```jldoctest
julia> using WaveBifurcations

julia> g = DiscreteMapSystem((x,p) -> [-x[2],x[1]]; state_dim=2);

julia> map_neimark_sacker_normal_form(g,zeros(2),[0.0]).resonance
:R4
```
"""
function map_neimark_sacker_normal_form(sys::DiscreteMapSystem,x,params;
        iterate=1,theta=nothing,compute_chenciner=false)
    data = _map_data(sys,x,params,iterate)
    (;u,p,A,T) = data
    θ = _cm_ns_angle(generic_eigen(A;vectors=false).values,theta)
    tag = _cm_resonance(θ)
    if tag in (:R1,:R2)
        compute_chenciner && throw(ArgumentError("Real resonances have no Chenciner coefficient."))
        z = fill(complex(T(NaN)),length(u))
        return MapNeimarkSackerNormalForm(u,p,θ,T(NaN),z[1],nothing,z,copy(z),false,tag)
    end
    0 < θ < T(π) || throw(ArgumentError("Use the upper half of the unit circle."))
    m = _map_complex_terms(data,θ)
    d = real(conj(m.λ)*m.c)
    l2 = compute_chenciner ? _map_l2(data,m) : nothing
    return MapNeimarkSackerNormalForm(u,p,θ,d,m.c,l2,m.q,m.l,d<0 && tag===:none,tag)
end

function _map_jordan(A,λ)
    T = eltype(A)
    N = A - λ*I
    # Border the shifted matrix to recover the Jordan chain at a split root.
    q,l = _cm_pair(A,λ)
    K = _cm_border(N,l,q)
    F = lu(K;check=false)
    issuccess(F) || throw(ArgumentError("A single Jordan chain of length two is required."))
    e = [zeros(T,length(q)); one(T)]
    v = (F \ e)[1:end-1]
    q = v/norm(v)
    p1 = (F' \ e)[1:end-1]
    q1 = (F \ [q;zero(T)])[1:end-1]
    tol = 64sqrt(eps(T))*max(one(T),norm(A))
    norm(N*q) <= tol && norm(N*q1-q) <= tol && abs(dot(p1,q1)) > 16eps(T) ||
        throw(ArgumentError("The specified double multiplier is not a single Jordan block."))
    p1 /= dot(p1,q1)
    p0 = (F' \ [p1;zero(T)])[1:end-1]
    p0 -= dot(p0,q1)*p1
    return q,q1,p0,p1
end

"""
    map_resonance_normal_form(sys, kind, x, params; iterate=1)

Compute the critical map coefficients for `:R1` through `:R4`.
Real double roots require a Jordan chain. At a quarter turn `:c` and `:d`
multiply `z² z̄` and `z̄³` in the map. The fourth iterate has coefficients
`c₁ = −4i c` and `b₁ = −4i d`, so `arnold_A = c₁/|b₁|` when `b₁ ≠ 0`.
See [Kuznetsov (2023)](@cite:Kuznetsov2023a), Sections 9.5.5 and 9.9.4–9.9.7,
[Kuznetsov and Meijer (2005)](@cite:Kuznetsov2005a), Sections 4.4–4.7,
and [Govaerts and Kuznetsov (2007)](@cite:Krauskopf2007), p. 65.

```jldoctest
julia> using WaveBifurcations

julia> g = DiscreteMapSystem((x,p) -> [x[1]+x[2],x[2]+x[1]^2]; state_dim=2);

julia> map_resonance_normal_form(g,:R1,zeros(2),[0.0]).coefficients[:a] ≈ 1
true
```
"""
function map_resonance_normal_form(sys::DiscreteMapSystem,kind::Symbol,x,params; iterate=1)
    data = _map_data(sys,x,params,iterate)
    (;u,p,A,B,C,T) = data
    cf = Dict{Symbol,Complex{T}}()
    arnold = nothing
    if kind in (:R1,:R2)
        θ = kind === :R1 ? zero(T) : T(π)
        q,q1,p0,p1 = _map_jordan(A,kind === :R1 ? one(T) : -one(T))
        if kind === :R1
            cf[:a] = dot(p1,B(q,q))/2
            cf[:b] = dot(p0,B(q,q))+dot(p1,B(q,q1))
        else
            h20 = (I-A) \ B(q,q)
            h11 = (I-A) \ (B(q,q1)+h20)
            r = C(q,q,q)+3B(q,h20)
            cf[:c] = dot(p1,r)/6
            cf[:d] = (dot(p1,2B(q,h11)+B(q1,h20)+C(q,q,q1))+dot(p0,r))/2
        end
        cls = :jordan
    elseif kind in (:R3,:R4)
        θ = kind === :R3 ? 2T(π)/3 : T(π)/2
        (;q,r,l,c,h20,λ) = _map_complex_terms(data,θ)
        norm(A*q-λ*q) <= 64sqrt(eps(T))*max(one(T),norm(A)) ||
            throw(ArgumentError("The requested resonance is absent."))
        cf[:c] = c
        if kind === :R3
            cf[:b] = dot(l,B(r,r))/2
            cls = abs(cf[:b]) > _default_tol(T) ? :resonant : :degenerate
        else
            d = dot(l,C(r,r,r)+3B(r,conj.(h20)))/6
            cf[:d] = d
            cf[:c1],cf[:b1] = -4im*c,-4im*d
            if abs(d) > 64eps(T)*max(one(T),abs(c))
                arnold = cf[:c1]/abs(cf[:b1])
                cls = abs(abs(arnold)-1) <= 64eps(T) ? :boundary :
                      abs(arnold)>1 ? :outside : :inside
            else
                cls = :degenerate
            end
        end
    else
        throw(ArgumentError("Expected :R1, :R2, :R3 or :R4."))
    end
    return MapResonanceNormalForm(kind,u,p,θ,cf,arnold,cls)
end

# All bordered systems use a frozen pair of borders, including in Newton's
# derivatives. The last scalar g has derivative -wᴴ(dA)v.
function _cm_test(A,b,c,linearize)
    K = _cm_border(A,b,c)
    F = lu(K)
    e = zeros(eltype(K),size(K,1))
    e[end] = 1
    y = F \ e
    w = linearize ? (F' \ e)[1:end-1] : nothing
    return y[end],y[1:end-1],w
end

_cm_finite(x) = all(isfinite,x)

function _cm_newton(fun,x,tol,maxiter; admissible=_cm_finite)
    T = eltype(x)
    ϵ = isnothing(tol) ? max(64eps(T),eps(T)^(T(4)/5)) : _check_pos_real(T,"tol",tol)
    limit = _check_pos_int("maxiter",maxiter;min_val=0)
    y = copy(x)
    for it in 0:limit
        r,J = fun(y,true)
        err = norm(r,Inf)
        (err <= ϵ || !isfinite(err) || it == limit) && return (y,err,it,err <= ϵ)
        F = lu(J;check=false)
        issuccess(F) || return (y,err,it,false)
        δ = F \ r
        accepted = false
        for j in 0:14
            z = y - δ/T(2^j)
            if admissible(z) && norm(first(fun(z,false)),Inf) < err
                y = z
                accepted = true
                break
            end
        end
        accepted || return (y,err,it,false)
    end
end

# The bialternate equation singles out one pair product. At a double NS
# crossing use the complex boundary condition instead to follow one pair.
function _map_borders(A,kind,θ=nothing)
    T = eltype(A)
    kind === :LP_map && return _cm_pair(A,one(T))
    kind === :PD_map && return _cm_pair(A,-one(T))
    kind === :NS_map || throw(ArgumentError("Unknown map bifurcation $kind."))
    if isnothing(θ)
        size(A,1) >= 2 || throw(ArgumentError("A torus needs two dimensions."))
        return _cm_pair(bialternate_square_product(A),one(T))
    end
    return _cm_pair(A,cis(θ))
end

function _map_system(g,kind,α,idx,borders,withangle,y,lin)
    T = eltype(y)
    n = g.state_dim
    x = y[1:n]
    p = copy(α)
    p[collect(idx)] .= @view y[n+1+withangle:end]
    A = evaluate_state_jacobian(g,x,p)
    dual = kind === :NS_map && !withangle
    λ = withangle ? cis(y[n+1]) : (kind === :PD_map ? -one(T) : one(T))
    q,l = borders
    M = dual ? bialternate_square_product(A)-I : A-λ*I
    h,v,w = _cm_test(M,l,q,lin)
    res = [evaluate_rhs(g,x,p)-x; real(h)]
    withangle && push!(res,imag(h))
    lin || return res,nothing
    J = zeros(T,length(res),length(y))
    J[1:n,1:n] .= A-I
    for j in eachindex(y)
        if withangle && j == n+1
            dh = im*λ*dot(w,v)
        else
            if j <= n
                e = zeros(T,n)
                e[j] = 1
                action = z -> multilinear_B(g,x,p,z,e)
            else
                i = idx[j-n-withangle]
                J[1:n,j] = evaluate_param_jacobian(g,x,p,i)
                action = z -> mixed_df_du_dalpha(g,x,p,z,i)
            end
            if dual
                dA = hcat(map(action,eachcol(Matrix{T}(I,n,n)))...)
                dh = -2dot(w,bialternate_product(A,dA)*v)
            else
                dh = -dot(w,action(v))
            end
        end
        J[n+1,j] = real(dh)
        withangle && (J[end,j] = imag(dh))
    end
    return res,J
end

function _map_point(sys,kind,x,p,i,k,err,ok,compute,it)
    T = eltype(x)
    A = evaluate_state_jacobian(iterated_map_system(sys,k),x,p)
    vals = generic_eigen(A;vectors=false).values
    if kind === :NS_map
        θ = _cm_ns_angle(vals)
        z = vals[argmin(abs.(vals .- cis(θ)))]
        abs(abs(z)-1) <= max(32sqrt(eps(T)),10err) || !ok ||
            throw(ArgumentError("A real reciprocal pair is a neutral saddle."))
    else
        θ = kind === :LP_map ? zero(T) : T(π)
        z = vals[argmin(abs.(vals .- cis(θ)))]
    end
    nf = if compute
        kind === :LP_map ? map_fold_normal_form(sys,x,p;iterate=k) :
        kind === :PD_map ? map_flip_normal_form(sys,x,p;iterate=k) :
        map_neimark_sacker_normal_form(sys,x,p;iterate=k,theta=θ)
    end
    return MapBifurcationPoint(kind,x,p,i,k,z,θ,vals,err,ok,nf,Dict{Symbol,Any}(:iterations=>it))
end

"""
    locate_map_bifurcation(sys, kind, x0, params, param_index=1; iterate=1, tol=nothing, maxiter=30)

Solve the fixed point and one bordered equation for `:LP_map`, `:PD_map` or
`:NS_map`. A real reciprocal pair cannot establish a torus bifurcation.
See [Kuznetsov (2023)](@cite:Kuznetsov2023a), equations (10.45)–(10.47)
and (10.70)–(10.77).

```jldoctest
julia> using WaveBifurcations

julia> g = DiscreteMapSystem((x,p) -> [x[1]+p[1]+x[1]^2]; state_dim=1);

julia> locate_map_bifurcation(g,:LP_map,[0.1],[0.0]).converged
true
```
"""
function locate_map_bifurcation(sys::DiscreteMapSystem,kind::Symbol,x0,params,param_index=1;
        iterate=1,tol=nothing,maxiter=30,compute_normal_forms=true)
    i = _check_param_index(sys.param_dim,param_index)
    (;g,u,p,A) = _map_data(sys,x0,params,iterate)
    kind === :NS_map && _cm_ns_angle(generic_eigen(A;vectors=false).values)
    borders = _map_borders(A,kind)
    fun(y,lin) = _map_system(g,kind,p,(i,),borders,false,y,lin)
    y,err,it,ok = _cm_newton(fun,[u;p[i]],tol,maxiter)
    p[i] = y[end]
    return _map_point(sys,kind,y[1:end-1],p,i,Int(iterate),err,ok,ok && compute_normal_forms,it)
end

# Real products are evaluated in the spectrum, retaining their sign through
# changes from a complex pair to two real roots. A torus always requires an
# actual complex pair. Remove the tracked multipliers before testing another.
function _cm_tests(vals)
    T = real(eltype(vals))
    lp = real(prod(z -> z-1,vals;init=one(Complex{T})))
    pd = real(prod(z -> z+1,vals;init=one(Complex{T})))
    ns = T[abs2(z)-1 for z in vals if imag(z)>16eps(T)*max(one(T),abs(z))]
    return lp,pd,isempty(ns) ? T(NaN) : prod(ns)
end

_cm_cross(a,b) = isfinite(a) && isfinite(b) &&
                 (iszero(a) || iszero(b) ? iszero(a)!=iszero(b) : signbit(a)!=signbit(b))
_cm_fraction(a,b) = abs(a)/(abs(a)+abs(b))

function _cm_monitors(kind,vals,θ,coefficient)
    T = real(eltype(vals))
    other = copy(vals)
    fold = kind in (:LP_map,:LPC)
    flip = kind in (:PD_map,:PD)
    λ = fold ? one(T) : flip ? -one(T) : cis(θ)
    deleteat!(other,argmin(abs.(other .- λ)))
    if !fold && !flip
        deleteat!(other,argmin(abs.(other .- conj(λ))))
    end
    lp,pd,ns = _cm_tests(other)
    if fold
        return Dict{Symbol,T}((kind===:LPC ? :CP_LC : :CP_map)=>coefficient,
                              :R1=>lp,:LPPD=>pd,:LPNS=>ns)
    elseif flip
        return Dict{Symbol,T}((kind===:PD ? :GPD : :GPD_map)=>coefficient,
                              :R2=>pd,:LPPD=>lp,:PDNS=>ns)
    end
    return Dict{Symbol,T}((kind===:NS ? :CH : :CH_map)=>coefficient,
        :R1=>θ,:R2=>θ-T(π),:R3=>θ-2T(π)/3,:R4=>θ-T(π)/2,
        :LPNS=>lp,:PDNS=>pd,:NSNS=>ns)
end

"""
    detect_map_bifurcations(sys, branch, base_params, param_index=1; iterate=1, refine=true, compute_normal_forms=true)

Bracket fold, flip and nonreal unit-circle crossings using the multipliers
of the specified iterate. With `refine=false` the closer sample is marked
unrefined. Real neutral saddles are excluded as in
[Kuznetsov (2023)](@cite:Kuznetsov2023a), p. 595.

```jldoctest
julia> using WaveBifurcations, WaveContinuation

julia> g = DiscreteMapSystem((x,p) -> [-p[1]*x[1]+x[1]^3]; state_dim=1);

julia> b = continue_branch(map_fixed_point_problem(g,[0.95]),[0.0],0.95,PALC(step=0.1,max_steps=2));

julia> only(detect_map_bifurcations(g,b,[0.95])).kind
:PD_map
```
"""
function detect_map_bifurcations(sys::DiscreteMapSystem,branch::WaveBranch{T},base_params,
        param_index=1;iterate=1,refine=true,compute_normal_forms=true) where T
    i = _check_param_index(sys.param_dim,param_index)
    g = iterated_map_system(sys,iterate)
    p = _cm_params(sys,base_params,T)
    out = MapBifurcationPoint{T}[]
    prev = nothing
    for pt in branch.points
        if !pt.valid
            prev = nothing
            continue
        end
        p[i] = pt.parameter
        vals = generic_eigen(evaluate_state_jacobian(g,pt.state,p);vectors=false).values
        tests = _cm_tests(vals)
        if prev !== nothing
            for (j,kind) in enumerate((:LP_map,:PD_map,:NS_map))
                a,b = prev.tests[j],tests[j]
                crossed = _cm_cross(a,b) || (j==1 && prev.pt.tangent_param*pt.tangent_param<0)
                crossed || continue
                z = abs(a)<abs(b) ? prev.pt : pt
                par = _cm_set(p,i,z.parameter)
                res = if refine
                    locate_map_bifurcation(sys,kind,z.state,par,i;iterate,compute_normal_forms)
                else
                    _map_point(sys,kind,copy(z.state),par,i,Int(iterate),min(abs(a),abs(b)),
                               false,compute_normal_forms,0)
                end
                if !any(r -> r.kind===kind && norm(r.params-res.params)+norm(r.x-res.x) <
                        32sqrt(eps(T)),out)
                    push!(out,res)
                end
            end
        end
        prev = (;pt,tests)
    end
    return out
end

"""
    switch_map_period_doubling(sys, pd, eps_amp)

Solve both legs of a doubled orbit with the signed half-difference along
the critical mode fixed to `eps_amp`. The free parameter is corrected with
the states. See [Kuznetsov (2023)](@cite:Kuznetsov2023a), Section 4.4.

```jldoctest
julia> using WaveBifurcations

julia> g = DiscreteMapSystem((x,p) -> [-p[1]*x[1]+x[1]^3]; state_dim=1);

julia> pd = locate_map_bifurcation(g,:PD_map,[0.0],[1.0]);

julia> switch_map_period_doubling(g,pd,0.1).params[1] ≈ 1.01
true
```
"""
function switch_map_period_doubling(sys::DiscreteMapSystem,pd::MapBifurcationPoint{T},eps_amp) where T
    pd.kind === :PD_map && pd.converged || throw(ArgumentError("Locate a flip first."))
    a = T(eps_amp)
    isfinite(a) && !iszero(a) || throw(ArgumentError("Use a finite nonzero amplitude."))
    i,n = pd.param_index,length(pd.x)
    g = iterated_map_system(sys,pd.iterate)
    q = _map_flip_terms(_map_data(g,pd.x,pd.params,1)).q
    function fun(y,lin)
        x,z = y[1:n],y[n+1:2n]
        p = _cm_set(pd.params,i,y[end])
        r = [evaluate_rhs(g,x,p)-z;evaluate_rhs(g,z,p)-x;dot(q,x-z)/2-a]
        lin || return r,nothing
        Id = Matrix{T}(I,n,n)
        J = [evaluate_state_jacobian(g,x,p) -Id evaluate_param_jacobian(g,x,p,i);
             -Id evaluate_state_jacobian(g,z,p) evaluate_param_jacobian(g,z,p,i);
             q'/2 -q'/2 zero(T)]
        return r,J
    end
    y,err,it,ok = _cm_newton(fun,[pd.x+a*q;pd.x-a*q;pd.params[i]],nothing,25)
    ok || throw(BifurcationConvergenceError(:switch_map_period_doubling,:newton,
        "Could not correct the doubled orbit.",it,err))
    return (;x_plus=y[1:n],x_minus=y[n+1:2n],params=_cm_set(pd.params,i,y[end]),iterate=2pd.iterate)
end

function _cm_event(fun,describe,k,a,b,fa,fb)
    T = eltype(a)
    tol = _default_tol(T)
    for step in 1:36
        t = _cm_fraction(fa,fb)
        trial = (1-t)*a + t*b
        width = norm(b-a)
        iszero(width) && return describe(a,true),abs(fa),false
        sec = (b-a)/width
        function plane(y,lin)
            r,J = fun(y,lin)
            return [r;dot(y-trial,sec)],lin ? [J;sec'] : nothing
        end
        y,err,_,ok = _cm_newton(plane,trial,nothing,8)
        d = describe(y,true)
        f = d.tests[k]
        if !ok || !isfinite(f) || abs(f)<=tol || step==36 || width <= tol
            return d,max(err,abs(f)),ok && abs(f)<=tol
        end
        if signbit(f)==signbit(fa)
            a,fa = y,f
        else
            b,fb = y,f
        end
    end
end

function _cm_angles(kind,key,d)
    T = eltype(d.params)
    torus = kind in (:NS,:NS_map)
    θ = torus ? d.aux[end] : kind in (:PD,:PD_map) ? T(π) : zero(T)
    if key===:NSNS || (!torus && key in (:LPNS,:PDNS))
        pairs = filter(z -> imag(z)>0,d.values)
        torus && deleteat!(pairs,argmin(abs.(pairs .- cis(θ))))
        isempty(pairs) || return θ,angle(pairs[argmin(abs.(abs.(pairs) .- 1))])
    end
    second_flip = key===:R2 || (key===:LPPD && iszero(θ)) || (key===:PDNS && torus)
    return θ,second_flip ? T(π) : zero(T)
end

# The last component is the PALC parameter. Store the complete parameter
# vectors separately from auxiliary periods and angles.
function _cm_curve(kind,idx,y0,method,detect,fun,describe,name,metadata;kwargs...)
    T = eltype(y0)
    function jac(x,p)
        _,J = fun([x;p],true)
        return J[:,1:end-1],J[:,end]
    end
    prob = ZeroProblem((x,p)->first(fun([x;p],false));jacobian=jac,parameter_name=name)
    branch = continue_branch(prob,y0[1:end-1],y0[end],method;kwargs...)
    us,ps,aux = Vector{T}[],Vector{T}[],Vector{T}[]
    hits = Codim2Point{T}[]
    unresolved = Tuple{Symbol,Int,Int,T}[]
    monitors = Dict{Symbol,T}[]
    prev = nothing
    for pt in branch.points
        y = [pt.state;pt.parameter]
        d = describe(y,detect && pt.valid)
        push!(us,d.state)
        push!(ps,d.params)
        push!(aux,d.aux)
        push!(monitors,d.tests)
        if detect && pt.valid && prev !== nothing
            for (key,f) in d.tests
                f0 = prev.d.tests[key]
                _cm_cross(f0,f) || continue
                iszero(f0) && length(us)>2 && continue
                z,err,ok = _cm_event(fun,describe,key,prev.y,y,f0,f)
                # A simple-mode coefficient can have a pole at a resonance.
                # A change of sign alone then gives a spurious second event.
                if !ok
                    push!(unresolved,(key,pt.index-1,pt.index,err))
                    continue
                end
                push!(hits,Codim2Point(key,z.state,z.params,idx,_cm_angles(kind,key,z),z.values,err,ok,
                    nothing,Dict{Symbol,Any}(:bracket=>(pt.index-1,pt.index),:monitors=>z.tests)))
            end
        end
        prev = pt.valid ? (;y,d) : nothing
    end
    metadata[:monitors] = monitors
    metadata[:unresolved_brackets] = unresolved
    return BifurcationCurve(kind,idx,us,ps,aux,hits,branch,metadata)
end

function _map_curve(sys,kind,x,params,indices;iterate=1,theta0=nothing,method=PALC(),
                    detect_codim2=true,kwargs...)
    idx = _check_param_pair(sys.param_dim,Tuple(indices))
    i,j = idx
    (;u,p,g,A,T) = _map_data(sys,x,params,iterate)
    ns = kind===:NS_map
    θ0 = ns ? _cm_ns_angle(generic_eigen(A;vectors=false).values,theta0) : nothing
    borders = _map_borders(A,kind,θ0)
    fun(y,lin) = _map_system(g,kind,p,idx,borders,ns,y,lin)
    function describe(y,check)
        state = y[1:length(u)]
        params = _cm_set(_cm_set(p,i,y[end-1]),j,y[end])
        θ = ns ? y[end-2] : zero(T)
        aux = ns ? T[θ] : T[]
        tests = Dict{Symbol,T}()
        values = Complex{T}[]
        if check
            data = _map_data(g,state,params,1)
            values = generic_eigen(data.A;vectors=false).values
            tags = _cm_monitors(kind,values,θ,T(NaN))
            # The simple-root normal form is undefined at multiple roots.
            c = if ns
                _cm_resonance(θ) in (:R1,:R2,:R3) || abs(tags[:LPNS]) <= 64eps(T) ? T(NaN) :
                    real(cis(-θ)*_map_complex_terms(data,θ).c)
            elseif kind === :LP_map
                abs(tags[:R1]) <= 64eps(T) ? T(NaN) : map_fold_normal_form(g,state,params).a
            else
                min(abs(tags[:R2]),abs(tags[:LPPD])) <= 64eps(T) ? T(NaN) : _map_flip_terms(data).b
            end
            tests = _cm_monitors(kind,values,θ,c)
        end
        return (;state,params,aux,values,tests)
    end
    y0 = [u;ns ? T[θ0] : T[];p[i];p[j]]
    return _cm_curve(kind,idx,y0,method,detect_codim2,fun,describe,g.param_names[j],
                     Dict{Symbol,Any}(:iterate=>iterate);kwargs...)
end

"""
    continue_map_fold(sys, x, params, param_indices; iterate=1, method=PALC(), detect_codim2=true, kwargs...)

Follow folds with two free parameters, monitoring cusps, double unit roots,
fold–flip and fold–torus points. See [Kuznetsov (2023)](@cite:Kuznetsov2023a),
Chapters 9 and 10.

```jldoctest
julia> using WaveBifurcations, WaveContinuation

julia> g = DiscreteMapSystem((x,p)->[p[1]+x[1]+p[2]*x[1]^2];state_dim=1,param_dim=2);

julia> length(continue_map_fold(g,[0.0],[0.0,1.0],(1,2);method=PALC(max_steps=1)).params)
2
```
"""
continue_map_fold(sys::DiscreteMapSystem,x,params,param_indices;kwargs...) =
    _map_curve(sys,:LP_map,x,params,param_indices;kwargs...)

"""
    continue_map_flip(sys, x, params, param_indices; iterate=1, method=PALC(), detect_codim2=true, kwargs...)

Continue flips and test for generalized flips, double negative unit roots,
fold–flip and flip–torus points. See [Kuznetsov (2023)](@cite:Kuznetsov2023a),
Chapters 9 and 10.

```jldoctest
julia> using WaveBifurcations, WaveContinuation

julia> g = DiscreteMapSystem((x,p)->[-p[1]*x[1]+p[2]*x[1]^3];state_dim=1,param_dim=2);

julia> continue_map_flip(g,[0.0],[1.0,1.0],(1,2);method=PALC(max_steps=1)).kind
:PD_map
```
"""
continue_map_flip(sys::DiscreteMapSystem,x,params,param_indices;kwargs...) =
    _map_curve(sys,:PD_map,x,params,param_indices;kwargs...)

"""
    continue_map_neimark_sacker(sys, x, params, param_indices; iterate=1, theta0=nothing, method=PALC(), detect_codim2=true, kwargs...)

Follow a selected complex pair with a complex border and variable angle in
radians. Monitor Chenciner points, four strong resonances, and a second
critical multiplier or pair. See [Kuznetsov (2023)](@cite:Kuznetsov2023a),
Sections 9.1 and 10.3.1.

```jldoctest
julia> using WaveBifurcations, WaveContinuation

julia> g = DiscreteMapSystem((x,p)->p[1]*[-x[2],x[1]];state_dim=2,param_dim=2);

julia> c = continue_map_neimark_sacker(g,zeros(2),[1.,0.],(1,2);method=PALC(max_steps=1));

julia> first(c.aux)[1] ≈ π/2
true
```
"""
continue_map_neimark_sacker(sys::DiscreteMapSystem,x,params,param_indices;kwargs...) =
    _map_curve(sys,:NS_map,x,params,param_indices;kwargs...)

# Delete the coordinate having the largest normal component. Coordinates
# are the other physical components, not displacements from section_point.
function _map_return(sys,o,n,j,dt,limit,x,p)
    T = _promote_float_type(jet_coeff(x[1],0),jet_coeff(p[1],0))
    h0,bound = _check_pos_real(T,"dt",dt),_check_pos_real(T,"max_time",limit)
    keep = [i for i in eachindex(n) if i!=j]
    u = zeros(promote_type(eltype(x),eltype(p),T),length(n))
    u[keep] = x
    u[j] = o[j] - sum(n[i]*(u[i]-o[i]) for i in keep)/n[j]
    section(v) = sum(n[i]*(v[i]-o[i]) for i in eachindex(n))
    normal(v) = sum(n[i]*v[i] for i in eachindex(n))
    f(v) = evaluate_rhs(sys,v,p)
    k1 = f(u)
    speed = jet_coeff(normal(k1),0)
    iszero(speed) && throw(ArgumentError("The initial flow is tangent to the section."))
    orientation = sign(speed)
    t = zero(T)
    for _ in 1:ceil(Int,bound/h0)
        h = min(h0,bound-t)
        h>0 || break
        k2 = f(u+(h/2)*k1)
        k3 = f(u+(h/2)*k2)
        k4 = f(u+h*k3)
        v = u+(h/6)*(k1+2k2+2k3+k4)
        kv = f(v)
        a,b = jet_coeff(section(u),0),jet_coeff(section(v),0)
        if t>0 && orientation*a < 0 && orientation*b >= 0
            c = 3(v-u)-h*(2k1+kv)
            d = 2(u-v)+h*(k1+kv)
            interp(s) = u + s*(h*k1+s*(c+s*d))
            deriv(s) = h*k1+s*(2c+3s*d)
            s = a/(a-b)
            # Continue Newton in the truncated Taylor algebra even after
            # the constant term has converged, to recover event-time jets.
            for _ in 1:12
                den = normal(deriv(s))
                iszero(jet_coeff(den,0)) && throw(ArgumentError("Grazing return."))
                s -= section(interp(s))/den
            end
            root = interp(s)
            0 <= jet_coeff(s,0) <= 1 && orientation*jet_coeff(normal(deriv(s)),0)>0 &&
                abs(jet_coeff(section(root),0)) <= 128eps(T)*max(one(T),norm(jet_coeff.(root,0))) ||
                throw(ArgumentError("Unresolved section crossing. Reduce dt."))
            return root[keep]
        end
        t += h
        u,k1 = v,kv
    end
    throw(BifurcationConvergenceError(:poincare_map_system,:no_return,
        "No same-direction return before max_time.",ceil(Int,bound/h0),bound))
end

"""
    poincare_map_system(sys, section_point, section_normal; dt=0.01, max_time=50.0, rk_order=4)

Return the first transverse recrossing in the initial direction. Supply the
physical coordinates excluding the first largest absolute normal component.
The time step must resolve successive crossings. Taylor jets differentiate
the numerical return, including its event time. See [Kuznetsov (2023)](@cite:Kuznetsov2023a),
Section 1.5.2, the classical Runge–Kutta tableau in
[Gander et al. (2014)](@cite:Gander2014), p. 614, and the cubic Hermite
interpolant in [Hairer et al. (1993)](@cite:Hairer1993a), equation (6.7).

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((x,p)->[-x[2],x[1]];state_dim=2);

julia> g = poincare_map_system(f,[1.,0.],[0.,1.]);

julia> abs(iterate_map(g,[1.],[0.])[1]-1) < 1e-8
true
```
"""
function poincare_map_system(sys::BifurcationSystem,section_point,section_normal;
                             dt=0.01,max_time=50.0,rk_order=4)
    rk_order == 4 || throw(ArgumentError("Only classical RK4 is available."))
    T = _promote_float_type(section_point,section_normal)
    _check_pos_real(T,"dt",dt)
    _check_pos_real(T,"max_time",max_time)
    length(section_point)==length(section_normal)==sys.state_dim>1 ||
        throw(DimensionMismatch("Give a point and a normal in the full state space."))
    o,n = T.(collect(section_point)),T.(collect(section_normal))
    all(isfinite,o) && all(isfinite,n) && norm(n)>0 ||
        throw(ArgumentError("Use a finite section and nonzero normal."))
    n /= norm(n)
    j = argmax(abs.(n))
    return DiscreteMapSystem((x,p)->_map_return(sys,o,n,j,dt,max_time,x,p);
        state_dim=sys.state_dim-1,param_dim=sys.param_dim,param_names=sys.param_names)
end
