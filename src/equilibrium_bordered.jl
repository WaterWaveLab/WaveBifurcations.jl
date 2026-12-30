# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

export equilibrium_zero_problem, hopf_test_function, detect_equilibrium_bifurcations,
       locate_equilibrium_fold, locate_hopf, locate_equilibrium_branch_point,
       locate_codim2, continue_fold, continue_hopf, continue_branch_point,
       lyapunov_schmidt, classify_singularity

function _eq_input(sys, u, params)
    T = _promote_float_type(u, params)
    x, α = _as_float_vec(T,u), _as_float_vec(T,params)
    length(x) == state_dimension(sys) || throw(DimensionMismatch("Wrong state dimension."))
    length(α) == param_dimension(sys) || throw(DimensionMismatch("Wrong parameter dimension."))
    all(isfinite,x) && all(isfinite,α) || throw(ArgumentError("Use finite states and parameters."))
    return x, α
end

function _eq_unit(T, n, j)
    v = zeros(T,n)
    v[j] = one(T)
    return v
end

_eq_spectol(A) = 4sqrt(eps(real(eltype(A)))) * max(one(real(eltype(A))), norm(A,Inf))
_eq_tol(T, tol) = isnothing(tol) ? _tight_tol(T) : _check_pos_real(T, "tol", tol)
_eq_values(A) = generic_eigen(A; vectors = false).values

function _eq_frequency(A::AbstractMatrix{T}, w) where {T}
    isnothing(w) || return _check_pos_real(T,"omega",w)
    if size(A,1) == 2
        d = -A[1,2]*A[2,1] - ((A[1,1]-A[2,2])/2)^2
        d > 0 && return sqrt(d)
    end
    modes = filter(z -> imag(z) > _tight_tol(T), _eq_values(A))
    isempty(modes) && throw(ArgumentError("No oscillatory pair was found."))
    return imag(argmin(z -> abs(real(z)), modes))
end

function _eq_two_frequencies(A::AbstractMatrix{T}, w1, w2) where {T}
    size(A,1) >= 4 || throw(ArgumentError("Two pairs require at least four dimensions."))
    if isnothing(w1) || isnothing(w2)
        modes = sort(filter(z -> imag(z) > _tight_tol(T), _eq_values(A)); by = z -> abs(real(z)))
        length(modes) >= 2 || throw(ArgumentError("Expected two oscillatory pairs."))
        f,g = minmax(imag(modes[1]),imag(modes[2]))
        if isnothing(w1) && isnothing(w2)
            return g,f
        elseif isnothing(w1)
            w1 = abs(f-w2) > abs(g-w2) ? f : g
        else
            w2 = abs(f-w1) > abs(g-w1) ? f : g
        end
    end
    return _check_pos_real(T,"omega1",w1), _check_pos_real(T,"omega2",w2)
end

"""
    equilibrium_zero_problem(sys, base_params, param_index = 1)

Free one parameter in the equilibrium system for continuation as in
[Govaerts (2000)](@cite:Govaerts2000), Chapter 4. The remaining parameters
are copied. The returned `ZeroProblem` supplies both Jacobian blocks.

```jldoctest
julia> using WaveBifurcations, WaveContinuation

julia> f = BifurcationSystem((u,a) -> [u[1]^2-a[1]]; state_dim=1);

julia> iszero(only(evaluate_residual(equilibrium_zero_problem(f,[0.0]), [2.0], 4.0)))
true
```
"""
function equilibrium_zero_problem(sys::BifurcationSystem, base_params, param_index = 1)
    j = _check_param_index(param_dimension(sys), param_index)
    base = _as_float_vec(_promote_float_type(base_params), base_params)
    length(base) == param_dimension(sys) || throw(DimensionMismatch("Wrong parameter dimension."))
    all(isfinite,base) || throw(ArgumentError("Use finite parameters."))
    pars(t) = [i == j ? t : base[i] for i in eachindex(base)]
    residual(x,t) = evaluate_rhs(sys,x,pars(t))
    jac(x,t) = (evaluate_state_jacobian(sys,x,pars(t)), evaluate_param_jacobian(sys,x,pars(t),j))
    return ZeroProblem(residual; jacobian = jac, parameter_name = sys.param_names[j])
end

"""
    lyapunov_schmidt(sys, u, params, param_index = 1; q = nothing, p = nothing)

Reduce at a simple zero eigenvalue with `pᵀq = 1` and complementary
displacements orthogonal to `p`. The entries are derivatives, without
factorial divisors. The last cubic derivative is taken along the unit
Hessian null direction with nonnegative parameter component when `g_xx`
is nonzero. See [Golubitsky and Schaeffer (1985)](@cite:Golubitsky1985),
pp. 31–32 and 198, and [Govaerts (2000)](@cite:Govaerts2000), pp. 220–221.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [a[1]*u[1]-u[1]^3]; state_dim=1);

julia> lyapunov_schmidt(f,[0.0],[0.0]).g_xxx
-6.0
```
"""
function lyapunov_schmidt(sys::BifurcationSystem, u, params, param_index = 1; q = nothing, p = nothing)
    x, α, A = _eq_nf_data(sys,u,params)
    T = eltype(x)
    j = _check_param_index(length(α),param_index)
    q,p = _eq_real_pair(A,q,p)
    lift(y) = first(bordered_complex_solve(A,q,p,zero(T),-y,zero(T)))
    B(v,z) = multilinear_B(sys,x,α,v,z)
    C(v,y,z) = multilinear_C(sys,x,α,v,y,z)
    L(v) = mixed_df_du_dalpha(sys,x,α,v,j)
    fl = evaluate_param_jacobian(sys,x,α,j)
    hl = lift(fl)
    xx, xl = B(q,q), B(q,hl) + L(q)
    ll = B(hl,hl) + 2L(hl) + mixed_d2f_dalpha2(sys,x,α,j,j)
    hxx, hxl = lift(xx), lift(xl)
    xxx = C(q,q,q) + 3B(q,hxx)
    xxl = C(q,q,hl) + mixed_d2f_du2_dalpha(sys,x,α,q,q,j) +
          B(hxx,hl) + L(hxx) + 2B(q,hxl)
    xxxx = multilinear_D(sys,x,α,q,q,q,q) + 6C(q,q,hxx) + 3B(hxx,hxx) + 4B(q,lift(xxx))
    a,b,c = dot(p,xx),dot(p,xl),dot(p,ll)
    vvv = zero(T)
    if !iszero(a)
        s = sign(a)/hypot(a,b)
        vx,vl = -s*b,s*a
        z = vx*q + vl*hl
        h = lift(vx^2*xx + 2vx*vl*xl + vl^2*ll)
        vvv = dot(p,_ray_ua(sys,x,α,z,vl*_eq_unit(T,length(α),j),3) + 3(B(z,h) + vl*L(h)))
    end
    residual = max(norm(evaluate_rhs(sys,x,α),Inf),norm(A*q,Inf),norm(A'*p,Inf))
    return LyapunovSchmidtResult(x,α,j,q,p,dot(p,A*q),dot(p,fl),a,b,c,dot(p,xxx),
        dot(p,xxl),dot(p,xxxx),a*c-b^2,residual,vvv)
end

"""
    classify_singularity(sys, u, params, param_index = 1; tol = nothing)
    classify_singularity(ls::LyapunovSchmidtResult; tol = nothing)

Recognize the elementary scalar germs in Tables 2.1 and 2.3 of
[Golubitsky and Schaeffer (1985)](@cite:Golubitsky1985), pp. 196–198.
The distinguished parameter is preserved up to reparametrization.
Codimension counts additional unfolding parameters, so a fold has
codimension zero. Supercritical branches extend toward larger parameter.
An unrecognized germ returns `:higher_degenerate` with codimension `-1`.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [u[1]^2+a[1]^3]; state_dim=1);

julia> classify_singularity(f,[0.0],[0.0]).singularity
:asymmetric_cusp
```
"""
function classify_singularity(sys::BifurcationSystem, u, params, param_index = 1; tol = nothing)
    return classify_singularity(lyapunov_schmidt(sys,u,params,param_index);tol)
end

function classify_singularity(ls::LyapunovSchmidtResult{T}; tol = nothing) where {T}
    t = isnothing(tol) ? _default_tol(T) : _eq_tol(T,tol)
    a,b,c,d = ls.g_xx,ls.g_xlambda,ls.g_lambdalambda,ls.g_xxx
    Δ = ls.hessian_det
    tests = Dict{Symbol,T}(:g_xx=>a,:g_lambda=>ls.g_lambda,:g_xlambda=>b,
        :g_lambdalambda=>c,:hessian_det=>Δ,:g_xxx=>d,:g_vvv=>ls.g_vvv,:g_xxxx=>ls.g_xxxx)
    result(k,n,str) = SingularityClassification(k,n,str,ls,tests)
    nz(v) = abs(v) > t
    term(v,s) = (v > 0 ? "+" : "−") * s
    nz(ls.g_x) && throw(ArgumentError("The germ is regular in the state variable."))
    if nz(ls.g_lambda)
        λ = term(ls.g_lambda,"λ")
        nz(a) && return result(:fold,0,term(a,"x²")*λ)
        nz(d) && return result(:hysteresis,1,term(d,"x³")*λ)
        nz(ls.g_xxxx) && return result(:quartic_fold,2,term(ls.g_xxxx,"x⁴")*λ)
    elseif nz(a)
        if abs(Δ) > t*max(abs(a),abs(b),abs(c))
            kind = Δ < 0 ? :transcritical : :isola_center
            return result(kind,1,term(a,"x²")*term(sign(a)*Δ,"λ²"))
        end
        nz(ls.g_vvv) && return result(:asymmetric_cusp,2,term(a,"x²")*term(ls.g_vvv,"λ³"))
    elseif nz(d)
        if nz(b)
            kind = sign(d) == sign(b) ? :pitchfork_subcritical : :pitchfork_supercritical
            return result(kind,2,term(d,"x³")*term(b,"λx"))
        end
        nz(c) && return result(:winged_cusp,3,term(d,"x³")*term(c,"λ²"))
    end
    return result(:higher_degenerate,-1,"undetermined")
end


function _eq_krylov(method, n)
    method in (:auto,:krylov,:bialternate,:dense,:complex,:squared) ||
        throw(ArgumentError("Unknown spectral method $method."))
    return method === :krylov || (method === :auto && n > 25)
end

# Expand a Krylov decomposition for the inverse action. For the thick restart
# use the Schur basis of the retained Ritz subspace, retaining the full last
# row. The n(n-1)/2 by n(n-1)/2 bialternate matrix is never assembled.
function _eq_ritz(solve, T, n, nev)
    m = min(n,max(24,3nev+4))
    V = zeros(Complex{T},n,m+1)
    H = zeros(Complex{T},m+1,m)
    seed = [complex(sin(T(i)),cos(T(i*i+1))) for i in 1:n]
    V[:,1] .= seed/norm(seed)
    keep = 0
    err = T(Inf)
    for restart in 1:24
        k = m
        for j in keep+1:m
            v = solve(V[:,j])
            Q = view(V,:,1:j)
            for _ in 1:2
                h = Q'*v
                H[1:j,j] .+= h
                v -= Q*h
            end
            β = norm(v)
            H[j+1,j] = β
            if j == n || β <= _tight_tol(T)*norm(H[1:j,j])
                if j >= min(nev,n)
                    k = j
                    break
                end
                # An invariant subspace may contain just one direction
                # of a repeated eigenvalue. Start another orthogonal block.
                H[j+1,j] = zero(T)
                i = argmin(vec(sum(abs2,Q;dims=2)))
                v = _eq_unit(Complex{T},n,i)
                for _ in 1:2
                    v -= Q*(Q'*v)
                end
                β = norm(v)
            end
            V[:,j+1] = v/β
        end
        R = H[1:k,1:k]
        E = generic_eigen(R)
        order = sortperm(abs.(E.values); rev = true)
        ids = order[1:min(nev,k)]
        vals = E.values[ids]
        err = maximum(abs.(H[k+1,k]*E.vectors[end,ids]) ./ max.(abs.(vals),eps(T)))
        if k == n || k < m || err <= _default_tol(T)
            return vals
        end
        keep = min(k-1,max(nev+2,k÷2))
        Q = Matrix(qr(E.vectors[:,order[1:keep]]).Q)
        S,Z,_ = generic_schur(Q'*R*Q)
        W = Q*Z
        V[:,1:keep] = V[:,1:k]*W
        V[:,keep+1] = V[:,k+1]
        row = H[k+1,k]*W[end,:]
        fill!(H,zero(eltype(H)))
        H[1:keep,1:keep] = S
        H[keep+1,1:keep] = row
    end
    throw(BifurcationConvergenceError(:hopf_test_function,:maxiter,
        "The retained inverse Ritz values did not converge.",24,err))
end

function _eq_spectrum(J, method, nev = 6)
    n = size(J,1)
    _eq_krylov(method,n) || return _eq_values(J)
    T = _real_float_type(J)
    σ = zero(T)
    F = lu(J; check = false)
    if !issuccess(F)
        σ = sqrt(eps(T))*max(one(T),norm(J,Inf))
        F = lu(J - σ*I)
    end
    solve(v) = complex.(F \ real.(v),F \ imag.(v))
    vals = _eq_ritz(solve,T,n,max(2,nev))
    return Complex{T}[σ + inv(v) for v in vals if !iszero(v)]
end

"""
    hopf_test_function(J; method = :auto, nev = 6)

Return the determinant of the additive bialternate product in small
dimensions. A zero indicates a zero-sum pair, including opposite real
eigenvalues. Use `detect_equilibrium_bifurcations` to distinguish neutral
saddles from oscillations as in [Govaerts (2000)](@cite:Govaerts2000),
pp. 85–87 and 101–104.

Above dimension 25, or for `method = :krylov`, return the minimum absolute
pair sum among the requested Ritz values near zero. The shift-invert
Krylov–Schur iteration of [Stewart (2002)](@cite:Stewart2002a) uses solves
with the original matrix and acts without a bialternate matrix. See also
[Golub and Van Loan (2013)](@cite:Golub2013), pp. 584–585. A small
search space may omit high-frequency pairs. The unsigned monitor has
no sign-change interpretation. Use `:bialternate` for a signed determinant.

```jldoctest
julia> using WaveBifurcations

julia> hopf_test_function([0.0 -2.0; 2.0 0.0])
0.0
```
"""
function hopf_test_function(J::AbstractMatrix{<:Real}; method = :auto, nev = 6)
    n = size(J,1)
    n == size(J,2) || throw(DimensionMismatch("Expected a square Jacobian."))
    k = _check_pos_int("nev",nev; min_val = 2)
    T = _real_float_type(J)
    krylov = _eq_krylov(method,n)
    n < 2 && return one(T)
    if krylov
        vals = _eq_spectrum(J,method,k)
        return minimum((abs(vals[i]+vals[j]) for i in 2:length(vals) for j in 1:i-1); init = T(Inf))
    end
    L = bialternate_identity_product(J)
    l,s = logabsdet(L)
    iszero(s) && return zero(T)
    return T(s)*exp(clamp(l,log(floatmin(T)),log(floatmax(T))-one(T)))
end

# Compute local bases of the small singular subspaces, including the
# rectangular case [A f_α] at a branch point. Use real columns for a real
# border even when the generic Schur routine works over the complex field.
function _eq_basis(A::AbstractMatrix{S}, k) where {S}
    _,Z,d = generic_schur(A'*A)
    V = zeros(S,size(A,2),k)
    j = 0
    for i in sortperm(real.(d))
        z = Z[:,i]
        cols = S <: Real ? (real.(z),imag.(z)) : (z,)
        for v in cols
            for l in 1:j
                v -= dot(V[:,l],v)*V[:,l]
            end
            a = norm(v)
            a > sqrt(eps(real(S))) || continue
            j += 1
            V[:,j] = v/a
            j == k && return V
        end
    end
    throw(ArgumentError("Cannot construct the required border."))
end

# The Schur inverse S and both factors of dS = -Pᴴ dM Q use the same LU.
# Retain the local chart while it is well conditioned. Rebuild it when
# the effective border projections grow, including before a failed solve.
function _eq_border!(charts, key, M::AbstractMatrix{S}, defect = 1) where {S}
    m,n = size(M)
    r = n - m + defect
    for attempt in 1:2
        if !haskey(charts,key) || attempt == 2
            # Pair the subspaces even at repeated singular values.
            V = _eq_basis(M,r)
            U = _eq_basis((M - (M*V)*V')',defect)
            charts[key] = (U,V)
            key === :sq && delete!(charts,:dir)
        end
        U,V = charts[key]
        F = lu([M U; V' zeros(S,r,defect)]; check = false)
        issuccess(F) || continue
        R = F \ [zeros(S,m,r); Matrix{S}(I,r,r)]
        L = F' \ [zeros(S,n,defect); Matrix{S}(I,defect,defect)]
        Q,P = R[1:n,:],L[1:m,:]
        if attempt == 1 && max(norm(Q),norm(P)) > 8max(r,defect)
            continue
        end
        return (; F, Q, P, S = R[n+1:end,:])
    end
    throw(BifurcationConvergenceError(:equilibrium_border,:rank,
        "The rank loss exceeds the chosen border.",0,real(S)(Inf)))
end

# Differentiate the two critical vectors of a single square border.
function _eq_border_diff(b, dM)
    n,m = size(b.Q,1),size(b.P,1)
    dq = b.F \ [-dM*b.Q; zero(b.S)]
    dp = b.F' \ [-dM'*b.P; zero(b.S)]
    return dq[1:n,1],dp[1:m,1]
end

# A vector with a nonzero generalized component is needed at the BT
# endpoint. Maximize the area spanned by v and Av in the critical plane.
function _eq_square_dir(A,Q)
    T = eltype(A)
    function area(c)
        v = Q*c
        z = A*v
        return norm(z - (dot(v,z)/dot(v,v))*v)/norm(v)
    end
    return argmax(area,(T[1,0],T[0,1],T[1,1],T[1,-1]))
end

function _eq_dA(sys,x,α,v,j)
    n = length(x)
    T = eltype(x)
    D = Matrix{T}(undef,n,n)
    for k in 1:n
        e = _eq_unit(T,n,k)
        D[:,k] = iszero(j) ? multilinear_B(sys,x,α,v,e) : mixed_df_du_dalpha(sys,x,α,e,j)
    end
    return D
end

# A parameter derivative of the cubic tensor uses an order-four joint
# ray, with polarization in three state slots and one parameter slot.
function _eq_dC(sys,x,α,v,j,q)
    iszero(j) && return multilinear_D(sys,x,α,v,q,q,conj(q))
    T = eltype(x)
    e = _eq_unit(T,length(α),j)
    function term(a,b,c)
        y = zero(x)
        for i in (-1,1), l in (-1,1), s in (-1,1)
            y += (i*l*s)*_ray_ua(sys,x,α,a+i*b+l*c,s*e,4)
        end
        return y/192
    end
    a,b = real.(q),imag.(q)
    return complex.(term(a,a,a)+term(a,b,b),term(a,a,b)+term(b,b,b))
end

# Differentiate the homological equations (5.30)–(5.33). The extension
# of the cubic coefficient off the Hopf curve uses the same fixed borders
# as the complex defining equation. No sampled finite differences enter.
function _eq_dgh(sys,x,α,A,w,b,cubic,v,j,dA,dw)
    q,p = b.Q[:,1],b.P[:,1]
    dq,dp = _eq_border_diff(b,dA-im*dw*I)
    B(y,z) = multilinear_B(sys,x,α,y,z)
    C(y,z,t) = multilinear_C(sys,x,α,y,z,t)
    dB(y,z) = iszero(j) ? C(y,z,v) : mixed_d2f_du2_dalpha(sys,x,α,y,z,j)
    (; h11,h20,r) = cubic
    qb = conj(q)
    dh20 = _eq_resolvent(A,2w,dB(q,q)+2B(q,dq)+(dA-2im*dw*I)*h20)
    dh11 = -(A \ real.(dB(q,qb)+2real.(B(dq,qb))+dA*h11))
    dr = _eq_dC(sys,x,α,v,j,q) + 2C(dq,q,qb) + C(q,q,conj(dq)) +
         dB(qb,h20) + B(conj(dq),h20) + B(qb,dh20) +
         2(dB(q,h11) + B(dq,h11) + B(q,dh11))
    t = dot(p,q)
    return real((dot(dp,r)+dot(p,dr) - dot(p,r)*(dot(dp,q)+dot(p,dq))/t)/(2t))
end

# Each defining system packs the state, any frequency or auxiliary
# variables, and then the active physical parameters in the caller's order.
function _eq_split(z, base, ij, n)
    α = copy(base)
    k = length(z)-length(ij)
    for (l,j) in enumerate(ij)
        α[j] = z[k+l]
    end
    return z[1:n],α,z[n+1:k]
end

_eq_reim(z) = [real(z),imag(z)]
_eq_det2(S) = S[1,1]*S[2,2]-S[1,2]*S[2,1]
_eq_determinant(S) = length(S)==1 ? only(S) : _eq_det2(S)

function _eq_defining(sys, base, ij, kind, z, charts, jac)
    n = state_dimension(sys)
    x,α,y = _eq_split(z,base,ij,n)
    T = eltype(x)
    f = evaluate_rhs(sys,x,α)
    A = evaluate_state_jacobian(sys,x,α)
    P = evaluate_param_jacobian(sys,x,α)
    B(v,t) = multilinear_B(sys,x,α,v,t)
    if kind === :BP
        M = [A P[:,ij[1]]]
        b = _eq_border!(charts,:bp,M)
        # Govaerts (7.132) with a constant transverse column in place
        # of the moving left singular vector. The auxiliary scalar vanishes.
        col = charts[:bp][1][:,1]
        f += y[1]*col
        g = vec(b.S)
    elseif kind === :squared
        b = _eq_border!(charts,:sq,A*A+y[1]*I,2)
        dir = get!(charts,:dir) do
            _eq_square_dir(A,b.Q)
        end
        g = b.S*dir
    elseif kind === :bialternate
        L = bialternate_identity_product(A)
        b = _eq_border!(charts,:bialt,L,min(size(L,1),2))
        g = [_eq_determinant(b.S)]
    elseif kind in (:LP,:BT,:CP)
        b = _eq_border!(charts,:lp,A)
        q,p = b.Q[:,1],b.P[:,1]
        g = [only(b.S)]
        kind === :BT && push!(g,dot(p,q))
        kind === :CP && push!(g,dot(p,B(q,q))/2)
    else
        w = y[1]
        b = _eq_border!(charts,:hopf,A-im*w*I)
        g = _eq_reim(only(b.S))
        if kind === :ZH
            b2 = _eq_border!(charts,:lp,A)
            push!(g,only(b2.S))
        elseif kind === :HH
            b2 = _eq_border!(charts,:second,A-im*y[2]*I)
            append!(g,_eq_reim(only(b2.S)))
        elseif kind === :DH
            # A double root of the complex Schur inverse. This gives
            # one more real condition than the generic two-parameter case.
            append!(g,_eq_reim(dot(b.P[:,1],b.Q[:,1])))
        elseif kind === :GH
            q,p = b.Q[:,1],b.P[:,1]
            cubic = _eq_cubic(sys,x,α,A,w,q,p)
            push!(g,real(cubic.c1/dot(p,q)))
        end
    end
    R = [f; g]
    jac || return R
    J = zeros(T,length(R),length(z))
    J[1:n,1:n] = A
    kind === :BP && (J[1:n,n+1] = col)
    for (i,j) in enumerate(ij)
        J[1:n,n+length(y)+i] = P[:,j]
    end
    for k in eachindex(z)
        j = k > n+length(y) ? ij[k-n-length(y)] : 0
        v = k <= n ? _eq_unit(T,n,k) : zero(x)
        dw = T(k == n+1 && !isempty(y))
        aux = n < k <= n+length(y)
        dA = aux ? zero(A) : _eq_dA(sys,x,α,v,j)
        dg = view(J,n+1:length(R),k)
        if kind === :BP
            aux && continue
            dc = iszero(j) ? mixed_df_du_dalpha(sys,x,α,v,ij[1]) : mixed_d2f_dalpha2(sys,x,α,ij[1],j)
            dg .= vec(-b.P'*[dA dc]*b.Q)
        elseif kind === :squared
            dg .= -b.P'*((dA*A+A*dA+dw*I)*(b.Q*dir))
        elseif kind === :bialternate
            dS = -b.P'*bialternate_identity_product(dA)*b.Q
            S = b.S
            dg[1] = length(S)==1 ? only(dS) :
                S[2,2]*dS[1,1]+S[1,1]*dS[2,2]-S[2,1]*dS[1,2]-S[1,2]*dS[2,1]
        elseif kind in (:LP,:BT,:CP)
            dg[1] = -dot(p,dA*q)
            if kind !== :LP
                dq,dp = _eq_border_diff(b,dA)
                if kind === :BT
                    dg[2] = dot(dp,q) + dot(p,dq)
                else
                    db = iszero(j) ? multilinear_C(sys,x,α,v,q,q) : mixed_d2f_du2_dalpha(sys,x,α,q,q,j)
                    dg[2] = (dot(dp,B(q,q))+dot(p,db+2B(q,dq)))/2
                end
            end
        else
            dM = dA - im*dw*I
            dg[1:2] = _eq_reim(-only(b.P'*dM*b.Q))
            if kind === :ZH
                dg[3] = -only(b2.P'*dA*b2.Q)
            elseif kind === :HH
                dg[3:4] = _eq_reim(-only(b2.P'*(dA-im*T(k==n+2)*I)*b2.Q))
            elseif kind === :DH
                dq,dp = _eq_border_diff(b,dM)
                dg[3:4] = _eq_reim(dot(dp,b.Q[:,1]) + dot(b.P[:,1],dq))
            elseif kind === :GH
                dg[3] = _eq_dgh(sys,x,α,A,w,b,cubic,v,j,dA,dw)
            end
        end
    end
    return R,J
end

function _eq_newton(sys,x,base,ij,kind,y,tol,maxiter)
    T = eltype(x)
    z = [x; y; base[collect(ij)]]
    charts = Dict{Symbol,Any}()
    target = _eq_tol(T,tol)
    limit = _check_pos_int("maxiter",maxiter)
    for it in 0:limit
        R,J = _eq_defining(sys,base,ij,kind,z,charts,true)
        err = norm(R,Inf)
        if err <= target
            return _eq_split(z,base,ij,length(x))...,err,it
        end
        it == limit && throw(BifurcationConvergenceError(kind,:maxiter,
            "The defining system did not reach tolerance.",it,err))
        if size(J,1) == size(J,2)
            F = lu(J; check = false)
            issuccess(F) || throw(BifurcationConvergenceError(kind,:singular,
                "The defining system has a singular Jacobian.",it,err))
            step = F \ R
        else
            step = qr(J) \ R
        end
        accepted = false
        for trial in 0:12
            znew = z - step/T(2)^trial
            all(isfinite,znew) || continue
            newcharts = copy(charts)
            r = _eq_defining(sys,base,ij,kind,znew,newcharts,false)
            if norm(r,Inf) < err
                z, charts, accepted = znew,newcharts,true
                break
            end
        end
        accepted || throw(BifurcationConvergenceError(kind,:stagnation,
            "No damped step decreased the defining residual.",it,err))
    end
end

function _eq_point(sys, kind, x, α, j, w, err, it, compute, method)
    T = eltype(x)
    A = evaluate_state_jacobian(sys,x,α)
    vals = _eq_spectrum(A,method)
    meta = Dict{Symbol,Any}(:iterations=>it)
    nf = nothing
    if kind === :H
        w > _tight_tol(T) || throw(ArgumentError("A Hopf pair must have nonzero frequency."))
        q,p = _eq_imag_pair(A,w)
        # A bialternate zero can come from a real saddle even when a
        # different pair lies very close to the imaginary axis.
        scale = max(one(T),norm(A,Inf),w)
        norm(A*q-im*w*q,Inf) <= 8max(err,_tight_tol(T))*scale*norm(q,Inf) ||
            throw(ArgumentError("The selected pair is off the imaginary axis."))
        if compute
            nf = hopf_normal_form(sys,x,α; omega=w, param_index=j, q, p)
        end
    elseif kind === :neutral_saddle
        q,p = Complex{T}[],Complex{T}[]
    else
        qr0,pl = _eq_real_pair(A)
        q,p = complex.(qr0),complex.(pl)
        speed = dot(pl,evaluate_param_jacobian(sys,x,α,j))
        meta[:parameter_projection] = speed
        if kind === :BP
            abs(speed) <= _eq_spectol(A) * max(one(T),norm(pl)) ||
                throw(ArgumentError("The parameter column unfolds the zero eigenvalue."))
            ls = lyapunov_schmidt(sys,x,α,j; q=qr0,p=pl)
            ls.hessian_det < 0 || throw(ArgumentError("The reduced Hessian does not give two real tangents."))
            compute && (nf = ls)
        else
            abs(speed) > _tight_tol(T) || throw(ArgumentError("The zero lacks fold transversality."))
            compute && (nf = fold_normal_form(sys,x,α; q=qr0,p=pl))
        end
    end
    return Codim1Point(kind,x,α,j,w,vals,q,p,err,true,nf,meta)
end

function _eq_locate(sys, kind, u0, params, param_index, omega0, method, tol, maxiter, compute)
    x,α = _eq_input(sys,u0,params)
    T = eltype(x)
    j = _check_param_index(length(α),param_index)
    _eq_krylov(method,length(x))
    y = T[]
    form = kind
    if kind === :H
        A = evaluate_state_jacobian(sys,x,α)
        if method === :bialternate
            isnothing(omega0) || _check_pos_real(T,"omega0",omega0)
            form = :bialternate
        else
            w = _eq_frequency(A,omega0)
            form = method === :squared ? :squared : :H
            push!(y, form === :squared ? w^2 : w)
        end
    elseif kind === :BP
        push!(y,zero(T))
    end
    x,α,y,err,it = _eq_newton(sys,x,α,(j,),form,y,tol,maxiter)
    w = zero(T)
    if kind === :H
        if form === :squared
            y[1] > 0 || throw(ArgumentError("A nonpositive squared frequency is not Hopf."))
            w = sqrt(y[1])
        elseif form === :bialternate
            w = _eq_frequency(evaluate_state_jacobian(sys,x,α),nothing)
        else
            w = abs(y[1])
        end
    elseif kind === :BP
        abs(y[1]) <= _eq_tol(T,tol)*8 || throw(ArgumentError("The artificial unfolding did not vanish."))
    end
    return _eq_point(sys,kind,x,α,j,w,err,it,compute,method)
end

"""
    locate_equilibrium_fold(sys, u0, params, param_index; tol = nothing, maxiter = 30)

Refine a turning point by the single bordered residual of
[Govaerts (2000)](@cite:Govaerts2000), equations (4.12)–(4.18).
Newton steps use exact state and parameter derivatives. Failure to
converge raises `BifurcationConvergenceError`.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [u[1]^2+a[1]]; state_dim=1);

julia> locate_equilibrium_fold(f,[0.1],[0.0],1).kind
:LP
```
"""
function locate_equilibrium_fold(sys::BifurcationSystem,u0,params,param_index; tol = nothing, maxiter = 30)
    return _eq_locate(sys,:LP,u0,params,param_index,nothing,:auto,tol,maxiter,true)
end

"""
    locate_hopf(sys, u0, params, param_index; omega0 = nothing, method = :auto,
                tol = nothing, maxiter = 30)

Refine the pair nearest the imaginary axis or supply its initial positive
angular frequency. The default complex border, `:squared` and `:bialternate`
use [Govaerts (2000)](@cite:Govaerts2000), pp. 84–87 and 102–104.
The final pair must be imaginary and simple. Opposite real eigenvalues
cannot pass this check.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [a[1]*u[1]-u[2],u[1]+a[1]*u[2]]; state_dim=2);

julia> locate_hopf(f,zeros(2),[0.1],1).omega ≈ 1
true
```
"""
function locate_hopf(sys::BifurcationSystem,u0,params,param_index; omega0 = nothing, method = :auto,
                     tol = nothing, maxiter = 30)
    return _eq_locate(sys,:H,u0,params,param_index,omega0,method,tol,maxiter,true)
end

"""
    locate_equilibrium_branch_point(sys, u0, params, param_index; tol = nothing, maxiter = 30)

Locate a simple branching point by bordering the rectangular derivative
and introducing an artificial unfolding as in
[Govaerts (2000)](@cite:Govaerts2000), p. 249. The artificial parameter
must vanish and the reduced Hessian must have negative determinant.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [u[1]*(a[1]-u[1])]; state_dim=1);

julia> locate_equilibrium_branch_point(f,[0.0],[0.1],1).kind
:BP
```
"""
function locate_equilibrium_branch_point(sys::BifurcationSystem,u0,params,param_index;
                                         tol = nothing, maxiter = 30)
    return _eq_locate(sys,:BP,u0,params,param_index,nothing,:auto,tol,maxiter,true)
end

"""
    locate_codim2(sys, kind, u0, params, param_indices; omega0 = nothing,
                  tol = nothing, maxiter = 40)

Refine a cusp `:CP`, double zero `:BT`, generalized Hopf `:GH`, zero–Hopf
`:ZH` or double Hopf `:HH` in two physical parameters. Supply one angular
frequency or a pair for `:HH`. The defining equations use bordered
singularity tests from [Govaerts (2000)](@cite:Govaerts2000), Chapter 5,
and the critical coefficients of [Kuznetsov (2023)](@cite:Kuznetsov2023a),
Section 8.7. Convergence describes the equations. Check the returned
coefficients separately for nonlinear degeneracy.

The defective 1:1 resonance `:DH` has codimension three in general
(Proposition 5.3.6 of Govaerts). Its overdetermined system can converge
only in a family meeting that extra condition. It has no nonresonant
normal form. The metadata records the higher codimension.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [a[1]+a[2]*u[1]-u[1]^3]; state_dim=1, param_dim=2);

julia> locate_codim2(f,:CP,[0.1],zeros(2),(1,2)).normal_form.c
-1.0
```
"""
function locate_codim2(sys::BifurcationSystem,kind::Symbol,u0,params,param_indices;
                       omega0 = nothing,tol = nothing,maxiter = 40)
    kind in (:CP,:BT,:GH,:ZH,:HH,:DH) || throw(ArgumentError("Unknown equilibrium type $kind."))
    x,α = _eq_input(sys,u0,params)
    T = eltype(x)
    ij = _check_param_pair(length(α),param_indices)
    A = evaluate_state_jacobian(sys,x,α)
    y = T[]
    if kind === :HH
        w1,w2 = omega0 isa Union{Tuple,AbstractVector} ? omega0 : (omega0,nothing)
        append!(y,_eq_two_frequencies(A,w1,w2))
    elseif kind in (:GH,:ZH,:DH)
        kind === :DH && length(x)<4 && throw(ArgumentError("A double pair requires four dimensions."))
        push!(y,_eq_frequency(A,omega0))
    end
    x,α,y,err,it = _eq_newton(sys,x,α,ij,kind,y,tol,maxiter)
    w = isempty(y) ? zero(T) : abs(y[1])
    v = length(y)>1 ? abs(y[2]) : kind === :DH ? w : zero(T)
    A = evaluate_state_jacobian(sys,x,α)
    meta = Dict{Symbol,Any}(:iterations=>it,:codimension=>kind === :DH ? 3 : 2)
    nf = if kind === :CP
        cusp_normal_form(sys,x,α)
    elseif kind === :BT
        bogdanov_takens_normal_form(sys,x,α,ij)
    elseif kind === :GH
        bautin_normal_form(sys,x,α;omega=w)
    elseif kind === :ZH
        zero_hopf_normal_form(sys,x,α;omega=w)
    elseif kind === :HH
        min(w,v)>0 && abs(w-v)>_eq_spectol(A) ||
            throw(ArgumentError("Two distinct positive Hopf frequencies are required."))
        if _eq_hh_resonant(w,v,_eq_spectol(A))
            _eq_imag_pair(A,w)
            _eq_imag_pair(A,v)
            meta[:resonant] = true
            nothing
        else
            double_hopf_normal_form(sys,x,α;omega1=w,omega2=v)
        end
    else
        w > _tight_tol(T) || throw(ArgumentError("Expected a nonzero double frequency."))
        M = A-im*w*I
        q = _eq_kernel(M)
        p = _eq_kernel(M')
        q1, _ = bordered_complex_solve(M,p,q,zero(T),q,zero(T))
        abs(dot(p,q1)) > _tight_tol(T)*norm(q1) ||
            throw(ArgumentError("The imaginary Jordan chain is longer than two."))
        meta[:resonant] = true
        meta[:jordan_chain] = (q,q1)
        nothing
    end
    return Codim2Point(kind,x,α,ij,(w,v),_eq_values(A),err,true,nf,meta)
end

_eq_cross(a,b,t) = isfinite(a) && isfinite(b) &&
    (signbit(a) != signbit(b) || min(abs(a),abs(b)) <= t) && max(abs(a),abs(b)) > t
_eq_fraction(a,b) = abs(a)/(abs(a)+abs(b))
_eq_mix(a,b,t) = (one(t)-t)*a+t*b

function _eq_modes(vals, tol)
    reals = sort(real.(filter(z -> abs(imag(z)) <= tol,vals)))
    waves = sort(filter(z -> imag(z) > tol,vals);by = imag)
    return reals,waves
end

# Greedy one-to-one matching, starting with the closest pairs. Matching
# positive frequencies separately prevents mixing conjugates or real saddles.
function _eq_matches(a,b)
    pairs = [(i,j) for i in eachindex(a) for j in eachindex(b)]
    sort!(pairs;by = ij -> abs(a[ij[1]]-b[ij[2]]))
    ma,mb = falses(length(a)),falses(length(b))
    filter!(pairs) do (i,j)
        (ma[i] || mb[j]) && return false
        ma[i] = mb[j] = true
    end
    return pairs
end

function _eq_unique!(out, pt, tol)
    for prev in out
        prev.kind === pt.kind || continue
        norm(prev.u-pt.u,Inf) <= tol && norm(prev.params-pt.params,Inf) <= tol &&
            (pt isa Codim2Point || abs(prev.omega-pt.omega) <= tol) && return out
    end
    push!(out,pt)
end

function _eq_crossings(a,b,t)
    T = real(eltype(a))
    ar,ac = _eq_modes(a,t)
    br,bc = _eq_modes(b,t)
    events = Tuple{Symbol,T,T}[]
    for (i,j) in _eq_matches(ac,bc)
        v,z = ac[i],bc[j]
        if _eq_cross(real(v),real(z),t)
            h = _eq_fraction(real(v),real(z))
            push!(events,(:H,h,imag(_eq_mix(v,z,h))))
        end
    end
    pairs = _eq_matches(ar,br)
    for (k,(i,j)) in enumerate(pairs)
        if _eq_cross(ar[i],br[j],t)
            push!(events,(:zero,_eq_fraction(ar[i],br[j]),zero(T)))
        end
        for (p,q) in pairs[1:k-1]
            l,r = ar[i]+ar[p],br[j]+br[q]
            if _eq_cross(l,r,t) && ar[i]*ar[p] < 0 && br[j]*br[q] < 0
                push!(events,(:neutral_saddle,_eq_fraction(l,r),zero(T)))
            end
        end
    end
    return sort!(events;by = v -> v[2])
end

function _eq_neutral(sys,x,α,j,method)
    T = eltype(x)
    if _eq_krylov(method,length(x))
        # Keep the large-system path free of an exterior-square matrix.
        A = evaluate_state_jacobian(sys,x,α)
        poles,_ = _eq_modes(_eq_spectrum(A,method),_eq_spectol(A))
        candidates = [(a,b) for a in poles for b in poles if a < 0 < b]
        isempty(candidates) && throw(ArgumentError("Expected two opposite real eigenvalues."))
        a,b = argmin(z -> abs(sum(z)),candidates)
        x,α,_,err,it = _eq_newton(sys,x,α,(j,),:squared,T[a*b],nothing,30)
    else
        x,α,_,err,it = _eq_newton(sys,x,α,(j,),:bialternate,T[],nothing,30)
    end
    A = evaluate_state_jacobian(sys,x,α)
    t = _eq_spectol(A)
    r,_ = _eq_modes(_eq_spectrum(A,method),t)
    any(a>t && b < -t && abs(a+b)<=t for a in r for b in r) ||
        throw(ArgumentError("No opposite pair of real eigenvalues at the refined point."))
    return _eq_point(sys,:neutral_saddle,x,α,j,zero(T),err,it,false,method)
end

function _eq_regular_event(sys,x,α,j,kind,w,method,compute)
    if kind === :neutral_saddle
        return _eq_neutral(sys,x,α,j,method)
    elseif kind === :H
        return _eq_locate(sys,:H,x,α,j,w,method,nothing,30,compute)
    end
    try
        return _eq_locate(sys,kind,x,α,j,nothing,method,nothing,30,compute)
    catch err
        err isa Union{ArgumentError,BifurcationConvergenceError} || rethrow()
        alt = kind === :LP ? :BP : :LP
        return _eq_locate(sys,alt,x,α,j,nothing,method,nothing,30,compute)
    end
end

"""
    detect_equilibrium_bifurcations(sys, branch, base_params, param_index = 1;
                                    method = :auto, refine = true, compute_normal_forms = true)

Track real eigenvalues, positive frequencies and opposite real pairs on
successive valid points. Turning and branching points are distinguished
by the augmented derivative as in [Govaerts (2000)](@cite:Govaerts2000),
pp. 74 and 248–249. Neutral saddles have their own tag. Unrefined records
are interpolated guesses with `converged = false`. Sampling must resolve
each crossing. Krylov detection is restricted to the retained modes.

```jldoctest
julia> using WaveBifurcations, WaveContinuation

julia> f = BifurcationSystem((u,a) -> [u[1]*(a[1]-u[1])]; state_dim=1);

julia> br = continue_branch(equilibrium_zero_problem(f,[0.0]),[0.0],-0.05,PALC(step=0.1,max_steps=2));

julia> only(detect_equilibrium_bifurcations(f,br,[0.0])).kind
:BP
```
"""
function detect_equilibrium_bifurcations(sys::BifurcationSystem,branch::WaveBranch{T},
        base_params,param_index = 1; method = :auto,refine = true,compute_normal_forms = true) where {T}
    j = _check_param_index(param_dimension(sys),param_index)
    base = _as_float_vec(T,base_params)
    length(base)==param_dimension(sys) || throw(DimensionMismatch("Wrong parameter dimension."))
    out = Codim1Point{T}[]
    previous = nothing
    for pt in branch.points
        if !pt.valid
            previous = nothing
            continue
        end
        α = copy(base)
        α[j] = pt.parameter
        A = evaluate_state_jacobian(sys,pt.state,α)
        vals = _eq_spectrum(A,method)
        if !isnothing(previous)
            left,λ = previous
            t = _tight_tol(T)*max(one(T),norm(A,Inf))
            events = _eq_crossings(λ,vals,t)
            for (kind,h,w) in events
                x = _eq_mix(left.state,pt.state,h)
                a = copy(α)
                a[j] = _eq_mix(left.parameter,pt.parameter,h)
                if kind === :zero
                    turn = left.tangent_param*pt.tangent_param <= 0
                    kind = turn ? :LP : :BP
                end
                if refine
                    point = _eq_regular_event(sys,x,a,j,kind,w,method,compute_normal_forms)
                else
                    spectrum = _eq_spectrum(evaluate_state_jacobian(sys,x,a),method)
                    point = Codim1Point(kind,x,a,j,w,spectrum,Complex{T}[],Complex{T}[],
                        norm(evaluate_rhs(sys,x,a),Inf),false,nothing,Dict{Symbol,Any}())
                end
                point.metadata[:bracket] = (left.index,pt.index)
                _eq_unique!(out,point,8t)
            end
        end
        previous = (pt,vals)
    end
    return out
end

# Recover the signed product κ of the selected opposite eigenvalues.
# For the bialternate formulation this is the characteristic constant
# on the critical plane (Govaerts, equation (4.110)).
function _eq_kappa(vals, lastκ)
    ids = [(i,j) for i in 2:length(vals) for j in 1:i-1]
    i,j = argmin(ids) do (i,j)
        a,b = vals[i],vals[j]
        abs(a+b) + sqrt(eps(real(eltype(vals))))*abs(a*b-lastκ)
    end
    return real(vals[i]*vals[j])
end

function _eq_trace_sample(sys,kind,x,α,κ,prev)
    T = eltype(x)
    A = evaluate_state_jacobian(sys,x,α)
    t = _eq_spectol(A)
    vals = _eq_values(A)
    if kind === :LP
        q = _eq_basis(A,1)[:,1]
        p = _eq_basis(A',1)[:,1]
        if !isnothing(prev)
            dot(prev.q,q)<0 && (q = -q)
            dot(prev.p,p)<0 && (p = -p)
        end
        cp = dot(p,multilinear_B(sys,x,α,q,q))/2
        deleteat!(vals,argmin(abs.(vals)))
        return (; q,p,cp,bt=dot(p,q),vals,w=zero(T),gh=T(NaN))
    end
    w = sqrt(max(zero(T),κ))
    target = κ >= 0 ? im*w : complex(sqrt(-κ))
    deleteat!(vals,argmin(abs.(vals .- target)))
    deleteat!(vals,argmin(abs.(vals .+ target)))
    gh = T(NaN)
    if w>t && all(z -> min(abs(z),abs(z-im*w),abs(z-2im*w))>t,vals)
        q,p = _eq_imag_pair(A,w)
        gh = real(_eq_cubic(sys,x,α,A,w,q,p).c1)/w
    end
    return (; cp=T(NaN),bt=κ,vals,w,gh)
end

function _eq_events(kind,prev,cur,t)
    T = typeof(t)
    events = Tuple{Symbol,T,Any}[]
    if _eq_cross(prev.bt,cur.bt,t)
        push!(events,(:BT,_eq_fraction(prev.bt,cur.bt),nothing))
    end
    if kind === :LP && _eq_cross(prev.cp,cur.cp,t)
        push!(events,(:CP,_eq_fraction(prev.cp,cur.cp),nothing))
    end
    for (k,h,w) in _eq_crossings(prev.vals,cur.vals,t)
        if kind === :LP
            k === :H && push!(events,(:ZH,h,w))
        else
            freq = _eq_mix(prev.w,cur.w,h)
            freq > t || continue
            if k === :zero
                push!(events,(:ZH,h,freq))
            elseif k === :H
                if abs(freq-w) <= sqrt(t)
                    push!(events,(:DH,h,freq))
                else
                    push!(events,(:HH,h,(freq,w)))
                end
            end
        end
    end
    if kind === :H
        # A pole of the Lyapunov coefficient at a zero eigenvalue or a
        # collapsing frequency is not a generalized Hopf crossing.
        if isempty(events) && _eq_cross(prev.gh,cur.gh,t)
            h = _eq_fraction(prev.gh,cur.gh)
            push!(events,(:GH,h,_eq_mix(prev.w,cur.w,h)))
        end
        if cur.w>t && any(z -> abs(z-im*cur.w)<=sqrt(t),cur.vals)
            push!(events,(:DH,one(T),cur.w))
        end
    end
    return sort!(events;by = e -> e[2])
end

function _eq_continue(sys,kind,u0,params,param_indices,method,detect,form,omega0;
                      tangent = nothing,kwargs...)
    x,base = _eq_input(sys,u0,params)
    T = eltype(x)
    ij = _check_param_pair(length(base),param_indices)
    method isa PALC || throw(ArgumentError("Bordered curves require a PALC method."))
    if !isempty(kwargs)
        opts = NamedTuple{fieldnames(typeof(method))}(ntuple(i->getfield(method,i),fieldcount(typeof(method))))
        method = PALC(;opts...,kwargs...)
    end
    n = length(x)
    charts = Dict{Symbol,Any}()
    aux0 = T[]
    κ = zero(T)
    if kind === :H
        form in (:squared,:bialternate) || throw(ArgumentError("Use :squared or :bialternate."))
        n >= 2 || throw(ArgumentError("Hopf continuation requires at least two states."))
        κ = _eq_frequency(evaluate_state_jacobian(sys,x,base),omega0)^2
        form === :squared && push!(aux0,κ)
    elseif kind === :BP
        push!(aux0,zero(T))
    end
    residual(u,p) = _eq_defining(sys,base,ij,form,[u;p],charts,false)
    function jacobian(u,p)
        _,J = _eq_defining(sys,base,ij,form,[u;p],charts,true)
        return J[:,1:end-1],J[:,end]
    end
    prob = ZeroProblem(residual; jacobian,parameter_name = sys.param_names[ij[2]])
    branch = continue_branch(prob,[x;aux0;base[ij[1]]],base[ij[2]],method;tangent)
    xs = Vector{T}[]
    ps = Vector{T}[]
    aux = Vector{T}[]
    points = Codim2Point{T}[]
    previous = nothing
    t = _default_tol(T)
    for pt in branch.points
        pt.valid || continue
        u,α,y = _eq_split([pt.state;pt.parameter],base,ij,n)
        if kind === :H
            κ = form === :squared ? only(y) : _eq_kappa(_eq_values(evaluate_state_jacobian(sys,u,α)),κ)
            y = T[κ]
        elseif kind === :BP && abs(only(y)) > t
            throw(ArgumentError("The branch point does not persist in this two-parameter family."))
        end
        if detect && kind !== :BP
            cur = _eq_trace_sample(sys,kind,u,α,κ,previous)
            if !isnothing(previous)
                for (event,h,w) in _eq_events(kind,previous,cur,t)
                    seed = _eq_mix(last(xs),u,h)
                    pars = _eq_mix(last(ps),α,h)
                    point = locate_codim2(sys,event,seed,pars,ij;omega0=w)
                    point.metadata[:bracket] = (pt.index-1,pt.index)
                    _eq_unique!(points,point,8t)
                end
            end
            previous = cur
        end
        push!(xs,u)
        push!(ps,α)
        push!(aux,y)
    end
    return BifurcationCurve(kind,ij,xs,ps,aux,points,branch,
        Dict{Symbol,Any}(:formulation=>form,:status=>branch.status))
end

"""
    continue_fold(sys, u0, params, param_indices; method = PALC(),
                  detect_codim2 = true, kwargs...)

Continue the scalar bordered fold system from [Govaerts (2000)](@cite:Govaerts2000),
pp. 73–75 and 127–132. The second parameter determines the initial
orientation. Additional keywords override `PALC` settings or supply a
tangent. The curve contains full parameter vectors and refined cusp,
double-zero and zero–Hopf crossings.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [a[1]+u[1]^2]; state_dim=1,param_dim=2);

julia> length(continue_fold(f,[0.0],zeros(2),(1,2);max_steps=2).states)
3
```
"""
function continue_fold(sys::BifurcationSystem,u0,params,param_indices;method = PALC(),
                       detect_codim2 = true,kwargs...)
    return _eq_continue(sys,:LP,u0,params,param_indices,method,detect_codim2,:LP,nothing;kwargs...)
end

"""
    continue_hopf(sys, u0, params, param_indices; omega0 = nothing, method = PALC(),
                  formulation = :squared, detect_codim2 = true, kwargs...)

Trace the two-border squared system or the `:bialternate` system of
[Govaerts (2000)](@cite:Govaerts2000), pp. 84–87 and 102–104.
Each `aux` entry contains the signed squared angular frequency. Negative
values continue the neutral saddle beyond a double zero. Only positive
values describe oscillatory pairs. A second pair can produce a crossing
of bialternate branches. The squared system tracks one selected frequency.
Additional keywords are passed as for `continue_fold`.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [-u[2],u[1]]+a[1]*u; state_dim=2,param_dim=2);

julia> c = continue_hopf(f,zeros(2),zeros(2),(1,2);max_steps=2);

julia> only(last(c.aux)) ≈ 1
true
```
"""
function continue_hopf(sys::BifurcationSystem,u0,params,param_indices;omega0 = nothing,
                       method = PALC(),formulation = :squared,detect_codim2 = true,kwargs...)
    return _eq_continue(sys,:H,u0,params,param_indices,method,detect_codim2,formulation,omega0;kwargs...)
end

"""
    continue_branch_point(sys, u0, params, param_indices; method = PALC(), kwargs...)

Continue persistent simple branching points of equilibria using the
rectangular rank test of [Govaerts (2000)](@cite:Govaerts2000), p. 249.
The first parameter is distinguished. The method rejects a nonzero
artificial unfolding, which indicates that branching fails to persist.
Additional keywords are passed as for `continue_fold`.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((u,a) -> [(a[1]-a[2])*u[1]-u[1]^3]; state_dim=1,param_dim=2);

julia> c = continue_branch_point(f,[0.0],zeros(2),(1,2);max_steps=2);

julia> last(c.params)[1] ≈ last(c.params)[2]
true
```
"""
function continue_branch_point(sys::BifurcationSystem,u0,params,param_indices;method = PALC(),kwargs...)
    return _eq_continue(sys,:BP,u0,params,param_indices,method,false,:BP,nothing;kwargs...)
end
