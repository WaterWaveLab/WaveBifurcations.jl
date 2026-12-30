# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

export detect_cycle_bifurcations, locate_cycle_bifurcation, lpc_normal_form,
       pd_normal_form, ns_normal_form, switch_period_doubling, continue_lpc,
       continue_pd, continue_ns, cycle_codim2_monitors, compute_prc,
       bt_homoclinic_predictor, bt_to_homoclinic_problem

# The mesh stores interpolation nodes. The variational equations, multilinear
# forms and integrals all use the interior Gauss stages, also on adapted grids.
function _cy_grid(sys,orbit::PeriodicOrbit{T},params) where T
    s = orbit.segment
    d,m = sys.state_dim,s.mesh.degree
    d == size(s.values,1) || throw(DimensionMismatch("Wrong cycle dimension."))
    p = _cm_params(sys,params,T)
    P = s.period
    ops = collocation_matrices(T,m;base_nodes=s.base_nodes)
    h = repeat(diff(s.mesh.nodes);inner=m)
    w = h .* repeat(ops.w,n_intervals(s.mesh))
    n = length(s.values)
    base = mesh_base_grid(s.mesh;base_nodes=s.base_nodes)
    g = (;sys,s,p,d,m,P,ops,h,w,n,base)
    u = _cy_sample(g,s.values)
    A = [evaluate_state_jacobian(sys,v,p) for v in eachcol(u)]
    f = hcat((evaluate_rhs(sys,v,p) for v in eachcol(u))...)
    return (;g...,u,A,f)
end

function _cy_sample(g,V,mat=g.ops.L)
    Y = similar(V,g.d,length(g.h))
    for i in 0:g.m:length(g.h)-1
        Y[:,i+1:i+g.m] = view(V,:,i+1:i+g.m+1)*transpose(mat)
    end
    return Y
end

# Return a nodal row (before conjugation) for the quadrature applied to
# the test function Z. Weights w are in normalized time.
function _cy_row(g,Z)
    row = zeros(eltype(Z),size(g.s.values))
    for i in 0:g.m:length(g.h)-1
        j = i+1:i+g.m
        row[:,i+1:i+g.m+1] .+= (Z[:,j].*transpose(g.w[j]))*g.ops.L
    end
    return vec(row)
end
_cy_dot(g,V,W) = g.P*sum(g.w[k]*dot(view(V,:,k),view(W,:,k)) for k in eachindex(g.w))
_cy_rhs(g,Y) = [vec(Y.*transpose(g.P*g.h));zeros(eltype(Y),g.d)]
_cy_apply(g,V) = hcat((g.A[k]*V[:,k] for k in eachindex(g.h))...)

function _cy_tensor(g,fn,Vs...)
    return hcat((fn(g.sys,g.u[:,k],g.p,(V[:,k] for V in Vs)...) for k in eachindex(g.h))...)
end

# In the twisted representation the adjoint has the same unitary boundary
# condition as the direct mode. The last d equations are v(1) − μ v(0).
function _cy_op(g,μ;dual=false)
    (;d,m,n,ops,h,P,A) = g
    E = promote_type(eltype(h),typeof(μ))
    L = zeros(E,n,n)
    for k in eachindex(h)
        j = mod1(k,m)
        a = (k-j)*d
        r = (k-1)*d+1:k*d
        M = dual ? -transpose(A[k]) : A[k]
        for l in 1:m+1
            col = a+(l-1)*d
            L[r,col+1:col+d] .= (-h[k]*P*ops.L[j,l])*M
            for i in 1:d
                L[(k-1)*d+i,col+i] += ops.D[j,l]
            end
        end
    end
    for i in 1:d
        L[n-d+i,n-d+i] = 1
        L[n-d+i,i] = -μ
    end
    return L
end

# Condense the interior columns of each interval before solving the small
# endpoint and border system. No products of inverse flow maps are formed.
function _cy_solve(g,K,b)
    (;m,d,n) = g
    m==1 && return K \ b
    E = eltype(K)
    N = n_intervals(g.s.mesh)
    r = size(K,1)-n
    tail = n+1:n+r
    last = N*d+d
    cols = last+1:last+r
    S = zeros(E,last+r,last+r+1)
    pieces = Matrix{E}[]
    for j in 1:N
        a = (j-1)*m*d
        rows = a+1:a+m*d
        source = [K[rows,a+1:a+d] K[rows,tail] b[rows]]
        localmap = K[rows,a+d+1:a+m*d+d] \ source
        push!(pieces,localmap)
        left = (j-1)*d+1:j*d
        S[left,left] .= localmap[end-d+1:end,1:d]
        S[left,last+1:end] .= localmap[end-d+1:end,d+1:end]
        for k in left
            S[k,k+d] = 1
        end
        # Substitute the interior nodes into all global constraints.
        block = K[n-d+1:end,a+d+1:a+m*d]
        adjust = block*localmap[1:end-d,:]
        S[N*d+1:end,left] .+= K[n-d+1:end,a+1:a+d]-adjust[:,1:d]
        S[N*d+1:end,cols] .-= adjust[:,d+1:end-1]
        S[N*d+1:end,end] .-= adjust[:,end]
    end
    S[N*d+1:end,N*d+1:last] .= K[n-d+1:end,n-d+1:n]
    S[N*d+1:end,cols] .+= K[n-d+1:end,tail]
    S[N*d+1:end,end] .+= b[n-d+1:end]
    y = S[:,1:end-1] \ S[:,end]
    x = similar(b,E,size(K,1))
    x[tail] = y[cols]
    for j in 1:N
        a = (j-1)*m*d
        left = y[(j-1)*d+1:j*d]
        x[a+1:a+d] = left
        x[a+d+1:a+m*d] = pieces[j][1:end-d,:]*[-left;-y[cols];one(E)]
    end
    x[n-d+1:n] = y[N*d+1:last]
    return x
end

function _cy_phase(g,scale)
    T = eltype(g.h)
    L = _cy_op(g,one(T);dual=true)
    K = _cm_border(L,_cy_rhs(g,g.f),_cy_row(g,g.f))
    z = _cy_solve(g,K,[zeros(T,g.n);scale])
    return reshape(z[1:g.n],g.d,:),L
end

"""
    compute_prc(sys::BifurcationSystem, orbit::PeriodicOrbit, params; angular=false)
    compute_prc(prob::PeriodicOrbitProblem, orbit::PeriodicOrbit, p; angular=false)

Solve the periodic adjoint on an autonomous cycle with a simple neutral mode.
The pairing with the velocity is one in time units, or `2π/T` in radians.
Columns follow the orbit nodes. The derivative is with respect to normalized
time `τ`. The residual measures the collocation equations and endpoint mismatch
independently of the nodal normalization error. See
[Dhooge et al. (2008)](@cite:Dhooge2008), Section 5, and
[Pietras and Daffertshofer (2019)](@cite:Pietras2019), equations (3.4)–(3.6).
For the fractional phase convention of
[Govaerts and Sautois (2006)](@cite:Govaerts2006), pp. 392–393, divide
the time response by the period. A directional pulse selects the projection
onto its input vector.

```jldoctest
julia> using WaveBifurcations, WaveOrbits

julia> f = BifurcationSystem((u,p)->(p[1]-sum(abs2,u))*u+[-u[2],u[1]];state_dim=2);

julia> m = CollocationMesh(10,6); t = 2π*mesh_base_grid(m);

julia> o = PeriodicOrbit(OrbitSegment(m,[cos.(t) sin.(t)]',2π,1.));

julia> compute_prc(f,o,[1.]).normalization_error < 1e-6
true
```
"""
function compute_prc(sys::BifurcationSystem,orbit::PeriodicOrbit{T},params;angular=false) where T
    g = _cy_grid(sys,orbit,params)
    scale = angular ? 2T(π)/g.P : one(T)
    z,L = _cy_phase(g,scale)
    dz = similar(z)
    err = zero(T)
    for (k,u) in enumerate(eachcol(g.s.values))
        A = evaluate_state_jacobian(sys,u,g.p)
        dz[:,k] = -g.P*(transpose(A)*z[:,k])
        err = max(err,abs(dot(z[:,k],evaluate_rhs(sys,u,g.p))-scale))
    end
    defect = L*vec(z)
    for k in eachindex(g.h)
        defect[(k-1)*g.d+1:k*g.d] ./= g.h[k]
    end
    return PRCResult(g.base,z,dz,g.P,err,norm(defect,Inf),angular)
end

function compute_prc(prob::PeriodicOrbitProblem,orbit::PeriodicOrbit{T},p;angular=false) where T
    !prob.nonautonomous && isnothing(prob.unfolding) ||
        throw(ArgumentError("Use an autonomous, unfolded-free periodic problem."))
    jac = isnothing(prob.jacobian) ? nothing : (u,a)->prob.jacobian(u,a[1])
    sys = BifurcationSystem((u,a)->prob.rhs(u,a[1]);state_dim=prob.state_dim,jacobian=jac)
    return compute_prc(sys,orbit,T[p];angular)
end

function _cy_problem(sys,p,i)
    return PeriodicOrbitProblem((u,a)->evaluate_rhs(sys,u,_cm_set(p,i,a));
        state_dim=sys.state_dim,parameter_name=sys.param_names[i],
        jacobian=(u,a)->evaluate_state_jacobian(sys,u,_cm_set(p,i,a)),
        param_jacobian=(u,a)->evaluate_param_jacobian(sys,u,_cm_set(p,i,a),i))
end

# A Householder frame eliminates the time direction at the section. The
# transverse matrix remains well defined for a Jordan block at multiplier one.
function _cy_frame(f)
    n = length(f)
    norm(f)>0 && n>1 || throw(ArgumentError("Expected a nonstationary orbit."))
    a = f/norm(f)
    a[1] += copysign(one(eltype(a)),a[1])
    H = I - (2/dot(a,a))*(a*a')
    return H[:,2:end]
end

function _cy_transverse(g)
    R = _cy_frame(evaluate_rhs(g.sys,g.s.values[:,1],g.p))
    fixed = PeriodicOrbitProblem((u,_) -> evaluate_rhs(g.sys,u,g.p);state_dim=g.d,
        jacobian=(u,_) -> evaluate_state_jacobian(g.sys,u,g.p))
    M = monodromy_matrix(fixed,g.s)
    return R,M
end

function _cy_pin(g,q,l,r)
    E = eltype(q)
    c = zeros(E,g.n+r)
    b = similar(c)
    fill!(b,zero(E))
    c[1:g.d] = q
    b[g.n-g.d+1:g.n] = l
    return b,c
end

function _cy_modes(g,λ,M)
    q,l = _cm_pair(M,λ)
    b,c = _cy_pin(g,q,l,0)
    rhs = [zeros(eltype(q),g.n);one(eltype(q))]
    v = _cy_solve(g,_cm_border(_cy_op(g,λ),b,c),rhs)[1:g.n]
    b,c = _cy_pin(g,l,q,0)
    p = _cy_solve(g,_cm_border(_cy_op(g,λ;dual=true),b,c),rhs)[1:g.n]
    V,Z = reshape(v,g.d,:),reshape(p,g.d,:)
    W = _cy_sample(g,V)
    V ./= sqrt(real(_cy_dot(g,W,W)))
    W = _cy_sample(g,V)
    Z ./= _cy_dot(g,W,_cy_sample(g,Z))
    return V,Z,W,_cy_sample(g,Z)
end

function _cy_lpc(g)
    T = eltype(g.h)
    R,M = _cy_transverse(g)
    q,l = _cm_pair(R'*M*R,one(T))
    b,c = _cy_pin(g,R*q,R*l,1)
    phase = _cy_row(g,g.f)
    col = _cy_rhs(g,g.f)
    L = _cm_border(_cy_op(g,one(T)),-col,phase)
    v = _cy_solve(g,_cm_border(L,b,c),[zeros(T,g.n+1);one(T)])
    V = reshape(v[1:g.n],g.d,:)
    W = _cy_sample(g,V)
    # At an isochronous fold the multiplier is semisimple. The equation
    # Lv=f has no solution there, so use unit transverse rms instead.
    # Compare the drift over one period with the boundary mismatch and
    # interpolation defect of the time mode. On a fixed mesh this defect
    # remains even when increasing the arithmetic precision.
    σ = v[g.n+1]
    F = hcat((evaluate_rhs(g.sys,u,g.p) for u in eachcol(g.s.values))...)
    δf = g.f - _cy_sample(g,F)
    velocity = sqrt(_cy_dot(g,g.f,g.f)/g.P)
    rms = sqrt(_cy_dot(g,W,W)/g.P)
    mesh_error = sqrt(_cy_dot(g,δf,δf)/g.P)/velocity
    if abs(σ)*g.P*velocity <= 8*(abs(v[end])+rms*(mesh_error+16eps(T)))
        V ./= rms
        V[argmax(abs.(V[:,1])),1] < 0 && (V .*= -1)
        σ = zero(T)
    else
        V ./= σ
        σ = one(T)
    end
    W = _cy_sample(g,V)
    b,c = _cy_pin(g,R*l,R*q,1)
    Ls = _cm_border(_cy_op(g,one(T);dual=true),col,phase)
    z = _cy_solve(g,_cm_border(Ls,b,c),[zeros(T,g.n+1);one(T)])
    Z = reshape(z[1:g.n],g.d,:)
    Z ./= _cy_dot(g,W,_cy_sample(g,Z))
    Y = _cy_tensor(g,multilinear_B,W,W)/2 + σ*_cy_apply(g,W)
    bfold = _cy_dot(g,_cy_sample(g,Z),Y)
    return FoldCycleNormalForm(bfold,abs(bfold)>_default_tol(T),V,Z)
end

"""
    lpc_normal_form(sys, orbit::PeriodicOrbit, params)

Compute the fold coefficient in physical time from the generalized periodic
mode `v′ − A v = f` and its adjoint. For an isochronous fold, or when the
period drift is below the mesh resolution, the independent
transverse eigenfunction has unit root mean square and positive largest
initial physical component. See [Kuznetsov (2023)](@cite:Kuznetsov2023a),
equations (A.15)–(A.19), pp. 216–217.

```jldoctest
julia> using WaveBifurcations, WaveOrbits

julia> f = BifurcationSystem((u,p)->[-u[2],u[1]]-(sum(abs2,u)-1)^2*u;state_dim=2);

julia> m = CollocationMesh(10,6); t = 2π*mesh_base_grid(m);

julia> o = PeriodicOrbit(OrbitSegment(m,[cos.(t) sin.(t)]',2π,0.));

julia> abs(abs(lpc_normal_form(f,o,[0.]).b)-4) < 1e-5
true
```
"""
lpc_normal_form(sys::BifurcationSystem,orbit::PeriodicOrbit,params) =
    _cy_lpc(_cy_grid(sys,orbit,params))

# Solve the periodic, resonantly forced quadratic equation with its
# unknown phase drift. The last row fixes the neutral component of h.
function _cy_h11(g,Y)
    T = eltype(g.h)
    z,_ = _cy_phase(g,inv(g.P))
    K = _cm_border(_cy_op(g,one(T)),_cy_rhs(g,g.f),_cy_row(g,_cy_sample(g,z)))
    h = _cy_solve(g,K,[_cy_rhs(g,real.(Y));zero(T)])
    return _cy_sample(g,reshape(h[1:g.n],g.d,:)),h[end]
end

"""
    pd_normal_form(sys, orbit::PeriodicOrbit, params)

Return the physical-time coefficient of the cubic on the double cover.
The antiperiodic mode has unit squared integral over one period and the
adjoint pairs to one on that interval. The `6c` term in the homological
equation (A.28) of [Kuznetsov (2023)](@cite:Kuznetsov2023a), p. 218,
therefore gives a divisor of six. Negative `c` is supercritical.

```jldoctest
julia> using WaveBifurcations, WaveOrbits

julia> f = BifurcationSystem((u,p)->[(1-u[1]^2-u[2]^2)*u[1]-u[2],(1-u[1]^2-u[2]^2)*u[2]+u[1],((u[1]-1)*u[3]+(u[2]-1)*u[4])/2-u[3]^3,((u[2]+1)*u[3]-(1+u[1])*u[4])/2-u[4]^3];state_dim=4);

julia> m = CollocationMesh(8,5); t = 2π*mesh_base_grid(m);

julia> o = PeriodicOrbit(OrbitSegment(m,[cos.(t) sin.(t) zeros(length(t),2)]',2π,0.));

julia> pd_normal_form(f,o,[0.]).supercritical
true
```
"""
function pd_normal_form(sys::BifurcationSystem,orbit::PeriodicOrbit{T},params) where T
    g = _cy_grid(sys,orbit,params)
    _,M = _cy_transverse(g)
    V,Z,W,L = _cy_modes(g,-one(T),M)
    h,twice_a = _cy_h11(g,_cy_tensor(g,multilinear_B,W,W))
    r = _cy_tensor(g,multilinear_C,W,W,W)+3*_cy_tensor(g,multilinear_B,W,h)-
        3twice_a*_cy_apply(g,W)
    c = _cy_dot(g,L,r)/6
    return PeriodDoublingNormalForm(c,c<0,V,Z)
end

"""
    ns_normal_form(sys, orbit::PeriodicOrbit, params; theta=nothing)

Return the complex cubic `c1` and its real part `d` for a simple Floquet
pair. Both modes acquire the phase `exp(iθ)` over one period. The right mode
has unit squared integral in physical time. The homological equation for
`h₂₁` in [Kuznetsov (2023)](@cite:Kuznetsov2023a), p. 221, contains two
copies of `B(v,h₁₁)`. Strong resonances preclude the usual sign criterion.

```jldoctest
julia> using WaveBifurcations, WaveOrbits

julia> f = BifurcationSystem((u,p)->[(1-u[1]^2-u[2]^2)*u[1]-u[2],(1-u[1]^2-u[2]^2)*u[2]+u[1],-u[4]/4,u[3]/4];state_dim=4);

julia> m = CollocationMesh(8,5); t = 2π*mesh_base_grid(m);

julia> o = PeriodicOrbit(OrbitSegment(m,[cos.(t) sin.(t) zeros(length(t),2)]',2π,0.));

julia> ns_normal_form(f,o,[0.]).resonance
:R4
```
"""
function ns_normal_form(sys::BifurcationSystem,orbit::PeriodicOrbit{T},params;theta=nothing) where T
    g = _cy_grid(sys,orbit,params)
    R,M = _cy_transverse(g)
    θ = _cm_ns_angle(generic_eigen(R'*M*R;vectors=false).values,theta)
    tag = _cm_resonance(θ)
    if tag in (:R1,:R2)
        z = fill(complex(T(NaN)),size(g.s.values))
        return NeimarkSackerNormalForm(θ,T(NaN),z[1],false,tag,z,copy(z))
    end
    0 < θ < T(π) || throw(ArgumentError("Use the upper half of the unit circle."))
    λ = cis(θ)
    V,Z,W,L = _cy_modes(g,λ,M)
    if tag===:R3
        # Here the second harmonic itself is critical.
        return NeimarkSackerNormalForm(θ,T(NaN),complex(T(NaN)),false,tag,V,Z)
    end
    Wbar = conj.(W)
    h11,a = _cy_h11(g,_cy_tensor(g,multilinear_B,W,Wbar))
    h20 = _cy_solve(g,_cy_op(g,λ^2),_cy_rhs(g,_cy_tensor(g,multilinear_B,W,W)))
    H = _cy_sample(g,reshape(h20,g.d,:))
    r = _cy_tensor(g,multilinear_C,W,W,Wbar)+_cy_tensor(g,multilinear_B,Wbar,H)+
        2*_cy_tensor(g,multilinear_B,W,h11)
    c = _cy_dot(g,L,r)/2-a*(_cy_dot(g,L,_cy_apply(g,W))-im*θ/g.P)
    return NeimarkSackerNormalForm(θ,real(c),c,real(c)<0 && tag===:none,tag,V,Z)
end

function _cy_context(sys,kind,orbit,params,indices,disc,theta)
    kind in (:LPC,:BPC,:PD,:NS) || throw(ArgumentError("Unknown cycle bifurcation $kind."))
    s = orbit.segment
    if disc !== nothing
        s = WaveOrbits.resample_segment(s,disc.mesh;base_nodes=disc.base_nodes)
    end
    g = _cy_grid(sys,PeriodicOrbit(s),params)
    T = eltype(g.h)
    R,M = _cy_transverse(g)
    ns,fold,bp = kind===:NS,kind in (:LPC,:BPC),kind===:BPC
    extras = T[]
    if fold
        q,l = _cm_pair(R'*M*R,one(T))
        b,c = _cy_pin(g,R*q,R*l,1)
        bp && push!(extras,zero(T))
    else
        if ns
            push!(extras,_cm_ns_angle(generic_eigen(R'*M*R;vectors=false).values,theta))
        end
        q,l = _cm_pair(M,ns ? cis(extras[1]) : -one(T))
        b,c = _cy_pin(g,q,l,0)
    end
    phase = _cy_row(g,g.f)
    y0 = [vec(s.values);s.period;extras;g.p[collect(indices)]]
    return (;sys,kind,s,α=g.p,indices,b,c,phase,ns,fold,bp,n=g.n,y0)
end

function _cy_unpack(ctx,y)
    (;s,n,α,indices) = ctx
    p = copy(α)
    p[collect(indices)] = y[end-length(indices)+1:end]
    seg = OrbitSegment(s.mesh,reshape(y[1:n],size(s.values)),y[n+1],p[first(indices)];
                       base_nodes=s.base_nodes)
    return PeriodicOrbit(seg),p
end

# A contraction with the left bordered solution computes the entire test
# row. The last term is needed only for the second branch-point test, in
# which the right variation also includes the active parameter.
function _cy_test_row(g,v,w,idx,fold,bp,ns,λ)
    (;d,m,n,P,ops,h,u,A,sys,p) = g
    V = _cy_sample(g,reshape(v[1:n],d,:))
    dv = fold ? v[n+1] : zero(P)
    da = bp ? v[n+2] : zero(P)
    row = zeros(eltype(v),n+1+bp+ns+length(idx))
    for k in eachindex(h)
        x,z = u[:,k],V[:,k]
        l = w[(k-1)*d+1:k*d]
        fp = evaluate_param_jacobian(sys,x,p)
        row[n+1] += h[k]*dot(l,A[k]*z+da*fp[:,idx[1]])
        j = mod1(k,m)
        for r in 1:d
            e = zeros(eltype(h),d)
            e[r] = 1
            term = P*multilinear_B(sys,x,p,e,z)+dv*A[k][:,r]
            if !iszero(da)
                term += P*da*mixed_df_du_dalpha(sys,x,p,e,idx[1])
            end
            a = h[k]*dot(l,term)
            for t in 0:m
                row[(k-j+t)*d+r] += a*ops.L[j,t+1]
            end
        end
        for (t,i) in enumerate(idx)
            term = P*mixed_df_du_dalpha(sys,x,p,z,i)+dv*fp[:,i]
            if !iszero(da)
                term += P*da*mixed_d2f_dalpha2(sys,x,p,idx[1],i)
            end
            row[end-length(idx)+t] += h[k]*dot(l,term)
        end
    end
    ns && (row[n+2] = im*λ*dot(w[n-d+1:n],v[1:d]))
    return row
end

function _cy_system(ctx,y,lin)
    (;sys,n,indices,b,c,phase,fold,bp,ns) = ctx
    o,p = _cy_unpack(ctx,y)
    g = _cy_grid(sys,o,p)
    (;s,P,d,h,f,u) = g
    T = eltype(y)
    vel = _cy_sample(g,s.values,g.ops.D)
    r = [vec(vel-f.*transpose(P*h));s.values[:,end]-s.values[:,1];
         dot(phase,vec(s.values-ctx.s.values))]
    J0 = _cm_border(_cy_op(g,one(T)),-_cy_rhs(g,f)/P,phase)
    np = length(indices)
    Fp = zeros(T,n+1,np)
    if lin || bp
        for k in eachindex(h)
            Fp[(k-1)*d+1:k*d,:] = -h[k]*P*evaluate_param_jacobian(sys,u[:,k],p)[:,collect(indices)]
        end
    end
    J = lin ? zeros(T,length(r)+1+ns+bp,length(y)) : nothing
    if lin
        J[1:n+1,1:n+1] .= J0
        J[1:n+1,end-np+1:end] .= Fp
    end
    λ = ns ? cis(y[n+2]) : -one(T)
    if bp
        # The two scalars measure loss of rank of [F_(u,T) F_α].
        # A single unfolding variable restores a square Newton system.
        r .+= y[n+2]*b
        lin && (J[1:n+1,n+2] = b)
        K = [J0 Fp[:,1] b; c' zero(T) zero(T); zeros(T,1,n+1) one(T) zero(T)]
        F = lu(K)
        E = zeros(T,n+3,2)
        E[end-1,1] = E[end,2] = 1
        V = F \ E
        append!(r,V[end,:])
        if lin
            z = zeros(T,n+3)
            z[end] = 1
            w = F' \ z
            for i in 1:2
                J[n+1+i,:] = _cy_test_row(g,V[:,i],w,indices,fold,bp,ns,λ)
            end
        end
    else
        L = fold ? J0 : _cy_op(g,λ)
        a,v,w = _cm_test(L,b,c,lin)
        push!(r,real(a))
        ns && push!(r,imag(a))
        if lin
            row = _cy_test_row(g,v,w,indices,fold,bp,ns,λ)
            J[n+2,:] = real.(row)
            ns && (J[end,:] = imag.(row))
        end
    end
    return r,J
end

function _cy_values(sys,o,p)
    g = _cy_grid(sys,o,p)
    R,M = _cy_transverse(g)
    return generic_eigen(R'*M*R;vectors=false).values
end

function _cy_point(sys,kind,o,p,i,err,ok,compute,it;theta=nothing)
    T = eltype(p)
    vals = _cy_values(sys,o,p)
    θ = kind===:NS ? _cm_ns_angle(vals,theta) : kind===:PD ? T(π) : zero(T)
    z = vals[argmin(abs.(vals .- cis(θ)))]
    nf = if compute
        kind===:LPC ? lpc_normal_form(sys,o,p) :
        kind===:PD ? pd_normal_form(sys,o,p) :
        kind===:NS ? ns_normal_form(sys,o,p;theta=θ) : nothing
    end
    meta = Dict{Symbol,Any}(:iterations=>it,:transverse_multipliers=>vals)
    return CycleBifurcationPoint(kind,o,p,i,z,θ,err,ok,nf,meta)
end

"""
    locate_cycle_bifurcation(sys, kind, orbit, base_params, param_index=1; disc=nothing, tol=nothing, maxiter=25)

Correct a periodic collocation solution and a frozen bordered test for
`:LPC`, `:PD`, `:NS` or `:BPC`. The orbit supplies the initial active
parameter. A branch point requires a second rank condition on the parameter
column. See [Govaerts et al. (2005)](@cite:Govaerts2005), Sections 2–6,
and [Dhooge et al. (2008)](@cite:Dhooge2008), Section 7.2.

```jldoctest
julia> using WaveBifurcations, WaveOrbits

julia> f = BifurcationSystem((u,p)->[-u[2],u[1]]+(p[1]-(sum(abs2,u)-1)^2)*u;state_dim=2);

julia> m = CollocationMesh(8,5); t = 2π*mesh_base_grid(m);

julia> o = PeriodicOrbit(OrbitSegment(m,[cos.(t) sin.(t)]',2π,0.01));

julia> abs(locate_cycle_bifurcation(f,:LPC,o,[0.]).params[1]) < 1e-7
true
```
"""
function locate_cycle_bifurcation(sys::BifurcationSystem,kind::Symbol,orbit::PeriodicOrbit{T},
        base_params,param_index=1;disc=nothing,tol=nothing,maxiter=25,
        compute_normal_forms=true,theta=nothing) where T
    i = _check_param_index(sys.param_dim,param_index)
    p = _cm_params(sys,base_params,T)
    p[i] = orbit.segment.parameter
    ctx = _cy_context(sys,kind,orbit,p,(i,),disc,theta)
    fun(y,lin) = _cy_system(ctx,y,lin)
    admissible(y) = all(isfinite,y) && y[ctx.n+1]>0
    y,err,it,ok = _cm_newton(fun,ctx.y0,tol,maxiter;admissible)
    o,p = _cy_unpack(ctx,y)
    if ctx.bp
        err = max(err,abs(y[ctx.n+2]))
        ok &= err <= (isnothing(tol) ? _default_tol(T) : T(tol))
    end
    θ = ctx.ns ? y[ctx.n+2] : nothing
    ctx.ns && !(0<θ<T(π)) && (ok=false)
    s = o.segment
    result = PeriodicOrbit(OrbitSegment(s.mesh,s.values,s.period,s.parameter;
        base_nodes=s.base_nodes,residual_norm=err,converged=ok))
    return _cy_point(sys,kind,result,p,i,err,ok,ok && compute_normal_forms,it;theta=θ)
end

# The left nullvector of the phase-fixed orbit Jacobian annihilates
# the parameter column at a branch point. This distinguishes a symmetry
# breaking from an isochronous but transverse fold.
function _cy_branch_test(sys,o,p,i)
    ctx = _cy_context(sys,:LPC,o,p,(i,),nothing,nothing)
    g = _cy_grid(sys,o,p)
    K = _cm_border(_cy_op(g,one(eltype(p))),-_cy_rhs(g,g.f)/g.P,ctx.phase)
    _,_,w = _cm_test(K,ctx.b,ctx.c,true)
    dp = hcat((evaluate_param_jacobian(sys,u,p,i) for u in eachcol(g.u))...)
    col = [_cy_rhs(g,dp);zero(eltype(p))]
    return abs(dot(w,col))/max(one(eltype(p)),norm(w)*norm(col))
end

"""
    detect_cycle_bifurcations(sys, branch, base_params, param_index=1; refine=true, compute_normal_forms=true)

Remove the time direction on a transverse section, then bracket positive
and negative unit roots, nonreal unit pairs and parameter turns. Test
branching by the parameter column of the phase-fixed problem. See
[Dhooge et al. (2008)](@cite:Dhooge2008), Sections 6–7.

```jldoctest
julia> using WaveBifurcations, WaveOrbits, WaveContinuation

julia> f = BifurcationSystem((u,p)->[-u[2],u[1]]+(p[1]-sum(abs2,u))*u;state_dim=2);

julia> m = CollocationMesh(8,5); t = 2π*mesh_base_grid(m);

julia> s = OrbitSegment(m,[cos.(t) sin.(t)]',2π,1.);

julia> b = continue_orbit(PeriodicOrbitProblem((x,p)->f.rhs(x,[p]);state_dim=2),s,1.,PALC(max_steps=1));

julia> isempty(detect_cycle_bifurcations(f,b,[1.]))
true
```
"""
function detect_cycle_bifurcations(sys::BifurcationSystem,branch::OrbitBranch{T},
        base_params,param_index=1;refine=true,compute_normal_forms=true) where T
    i = _check_param_index(sys.param_dim,param_index)
    base = _cm_params(sys,base_params,T)
    out = CycleBifurcationPoint{T}[]
    prev = nothing
    for (index,o) in enumerate(branch.orbits)
        point = branch.branch.points[index]
        if !point.valid
            prev = nothing
            continue
        end
        p = _cm_set(base,i,o.segment.parameter)
        tests = _cm_tests(_cy_values(sys,o,p))
        tangent = point.tangent_param
        if prev !== nothing
            for (j,tag) in enumerate((:LPC,:PD,:NS))
                a,b = prev.tests[j],tests[j]
                turn = j==1 && prev.tangent*tangent<0
                (_cm_cross(a,b) || turn) || continue
                seed = abs(a)<abs(b) ? prev.o : o
                α = _cm_set(base,i,seed.segment.parameter)
                # Away from the bifurcation even a branch point can have
                # a nonzero parameter projection. Test both rank conditions
                # at the corrected point when the branch has no turn.
                kind = if tag===:LPC && !turn && (refine || _cy_branch_test(sys,seed,α,i)<32sqrt(eps(T)))
                    :BPC
                else
                    tag
                end
                res = if refine
                    candidate = locate_cycle_bifurcation(sys,kind,seed,α,i;compute_normal_forms)
                    if kind===:BPC && !candidate.converged
                        kind = :LPC
                        locate_cycle_bifurcation(sys,kind,seed,α,i;compute_normal_forms)
                    else
                        candidate
                    end
                else
                    _cy_point(sys,kind,seed,α,i,min(abs(a),abs(b)),false,compute_normal_forms,0)
                end
                any(r -> r.kind===kind && norm(r.params-res.params)<32sqrt(eps(T)) &&
                      norm(r.orbit.segment.values[:,1]-res.orbit.segment.values[:,1])<32sqrt(eps(T)),
                    out) || push!(out,res)
            end
        end
        prev = (;o,tests,tangent)
    end
    return out
end

"""
    switch_period_doubling(sys, pd, eps_amp; disc=nothing)

Seed a period `2T` orbit with opposite signs of the antiperiodic mode on
successive traversals. Correct the active parameter at fixed signed amplitude
before returning the seed for `WaveOrbits.solve_orbit`. An optional `disc`
describes the whole doubled orbit. See [Kuznetsov (2023)](@cite:Kuznetsov2023a),
equations (A.20)–(A.23) and (10.87).

```jldoctest
julia> using WaveBifurcations, WaveOrbits

julia> f = BifurcationSystem((u,p)->[(1-u[1]^2-u[2]^2)*u[1]-u[2],(1-u[1]^2-u[2]^2)*u[2]+u[1],((u[1]-1)*u[3]+(u[2]-1)*u[4])/2+(p[1]-u[3]^2-u[4]^2)*u[3],((u[2]+1)*u[3]-(1+u[1])*u[4])/2+(p[1]-u[3]^2-u[4]^2)*u[4]];state_dim=4);

julia> m = CollocationMesh(8,5); t = 2π*mesh_base_grid(m);

julia> o = PeriodicOrbit(OrbitSegment(m,[cos.(t) sin.(t) zeros(length(t),2)]',2π,0.));

julia> pd = locate_cycle_bifurcation(f,:PD,o,[0.]);

julia> switch_period_doubling(f,pd,0.1).period ≈ 4π
true
```
"""
function switch_period_doubling(sys::BifurcationSystem,pd::CycleBifurcationPoint{T},eps_amp;
                                disc=nothing) where T
    pd.kind===:PD && pd.converged || throw(ArgumentError("Locate a period doubling first."))
    a = T(eps_amp)
    isfinite(a) && !iszero(a) || throw(ArgumentError("Use a finite nonzero amplitude."))
    s,i = pd.orbit.segment,pd.param_index
    nf = isnothing(pd.normal_form) ? pd_normal_form(sys,pd.orbit,pd.params) : pd.normal_form
    mesh = CollocationMesh([s.mesh.nodes[1:end-1];s.mesh.nodes .+ one(T)]/2,s.mesh.degree)
    D = isnothing(disc) ? CollocationDiscretization(mesh;base_nodes=s.base_nodes) : disc
    function twice(V,sign)
        seg = OrbitSegment(mesh,[V[:,1:end-1] sign*V],2s.period,s.parameter;base_nodes=s.base_nodes)
        return WaveOrbits.resample_segment(seg,D.mesh;base_nodes=D.base_nodes).values
    end
    U,V = twice(s.values,1),twice(nf.eigenfunction,-1)
    problem = _cy_problem(sys,pd.params,i)
    pc = build_integral_phase_condition(U,D.mesh;base_nodes=D.base_nodes)
    row = vec(V)/sum(abs2,V)
    n = length(U)
    function fun(y,lin)
        x = y[1:end-1]
        r = collocation_residual(problem,D,x,y[end];phase_condition=pc)
        push!(r,dot(row,x[1:n]-vec(U))-a)
        lin || return r,nothing
        J,b = collocation_jacobian(problem,D,x,y[end];phase_condition=pc)
        return r,[Matrix(J) b;row' zero(T) zero(T)]
    end
    y,err,it,ok = _cm_newton(fun,[vec(U+a*V);2s.period;s.parameter],nothing,20;
                             admissible=v->all(isfinite,v) && v[n+1]>0)
    ok || throw(BifurcationConvergenceError(:switch_period_doubling,:newton,
        "Could not correct the doubled cycle.",it,err))
    period,parameter = y[n+1],y[end]
    segment = OrbitSegment(D.mesh,reshape(y[1:n],size(U)),period,parameter;
                            base_nodes=D.base_nodes,residual_norm=err)
    return (;problem,segment,period,parameter)
end

"""
    cycle_codim2_monitors(sys, kind, orbit, params; theta=nothing)

Remove the time direction and the tracked root or pair before testing for
a second critical mode. Return the relevant subset of the eleven singularities
in [Kuznetsov (2023)](@cite:Kuznetsov2023a), Sections 9.1 and 9.10.
The eight cases with center manifold dimension at most three are treated
by [De Witte et al. (2013)](@cite:Witte2013), Table 1 on p. 726.
Resonance distances on a torus curve are signed angles in radians. An absent
extra complex pair or an undefined simple-mode coefficient gives `NaN`.

```jldoctest
julia> using WaveBifurcations, WaveOrbits

julia> f = BifurcationSystem((u,p)->[-u[2],u[1]]-(sum(abs2,u)-1)^2*u;state_dim=2);

julia> m = CollocationMesh(8,5); t = 2π*mesh_base_grid(m);

julia> o = PeriodicOrbit(OrbitSegment(m,[cos.(t) sin.(t)]',2π,0.));

julia> haskey(cycle_codim2_monitors(f,:LPC,o,[0.]),:CP_LC)
true
```
"""
function cycle_codim2_monitors(sys::BifurcationSystem,kind::Symbol,orbit::PeriodicOrbit{T},
                               params;theta=nothing) where T
    vals = _cy_values(sys,orbit,params)
    return _cy_monitors(sys,kind,orbit,params,theta,vals)
end

function _cy_monitors(sys,kind,o,p,theta,vals)
    T = real(eltype(vals))
    kind in (:LPC,:PD,:NS) || throw(ArgumentError("Use :LPC, :PD or :NS."))
    θ = kind===:NS ? _cm_ns_angle(vals,theta) : zero(T)
    tests = _cm_monitors(kind,vals,θ,T(NaN))
    tiny = 64eps(T)
    coef = if kind === :LPC
        abs(tests[:R1]) <= tiny ? T(NaN) : lpc_normal_form(sys,o,p).b
    elseif kind === :PD
        min(abs(tests[:LPPD]),abs(tests[:R2])) <= tiny ? T(NaN) : pd_normal_form(sys,o,p).c
    else
        !(0<θ<T(π)) || abs(tests[:LPNS]) <= tiny ? T(NaN) :
            ns_normal_form(sys,o,p;theta=θ).d
    end
    return _cm_monitors(kind,vals,θ,coef)
end

function _cy_continue(sys,kind,orbit::PeriodicOrbit{T},params,indices;
        method=PALC(),detect_codim2=true,theta0=nothing,disc=nothing,kwargs...) where T
    idx = _check_param_pair(sys.param_dim,Tuple(indices))
    ctx = _cy_context(sys,kind,orbit,params,idx,disc,theta0)
    fun(y,lin) = _cy_system(ctx,y,lin)
    function describe(y,check)
        o,p = _cy_unpack(ctx,y)
        state = vec(o.segment.values)
        aux = y[ctx.n+1:end-2]
        values = check ? _cy_values(sys,o,p) : Complex{T}[]
        tests = check ? _cy_monitors(sys,kind,o,p,ctx.ns ? aux[2] : nothing,values) :
                Dict{Symbol,T}()
        return (;state,params=p,aux,values,tests)
    end
    metadata = Dict{Symbol,Any}(:mesh=>ctx.s.mesh,:base_nodes=>ctx.s.base_nodes)
    curve = _cm_curve(kind,idx,ctx.y0,method,detect_codim2,fun,describe,
                      sys.param_names[idx[2]],metadata;kwargs...)
    metadata[:orbits] = [first(_cy_unpack(ctx,[pt.state;pt.parameter])) for pt in curve.branch.points]
    return curve
end

"""
    continue_lpc(sys, orbit, params, param_indices; method=PALC(), detect_codim2=true, kwargs...)

Continue a cycle fold with the phase-fixed bordered system of
[Govaerts et al. (2005)](@cite:Govaerts2005), Section 5. Monitor a cusp,
a double transverse unit root, a flip and a second unit-circle pair. Each
auxiliary vector holds the physical period.

```jldoctest
julia> using WaveBifurcations, WaveOrbits, WaveContinuation

julia> f = BifurcationSystem((u,p)->[-u[2],u[1]]+(p[1]-(sum(abs2,u)-p[2])^2)*u;state_dim=2,param_dim=2);

julia> m = CollocationMesh(8,5); t = 2π*mesh_base_grid(m);

julia> o = PeriodicOrbit(OrbitSegment(m,[cos.(t) sin.(t)]',2π,0.));

julia> continue_lpc(f,o,[0.,1.],(1,2);method=PALC(max_steps=1)).kind
:LPC
```
"""
continue_lpc(sys::BifurcationSystem,orbit::PeriodicOrbit,params,param_indices;kwargs...) =
    _cy_continue(sys,:LPC,orbit,params,param_indices;kwargs...)

"""
    continue_pd(sys, orbit, params, param_indices; method=PALC(), detect_codim2=true, kwargs...)

Continue period doublings with the antiperiodic border of
[Govaerts et al. (2005)](@cite:Govaerts2005), Section 4. Monitor generalized
flips, double negative unit roots, fold–flip and flip–torus points.

```jldoctest
julia> using WaveBifurcations, WaveOrbits, WaveContinuation

julia> f = BifurcationSystem((u,p)->[(1-u[1]^2-u[2]^2)*u[1]-u[2],(1-u[1]^2-u[2]^2)*u[2]+u[1],((u[1]-1)*u[3]+(u[2]-1)*u[4])/2+p[1]*u[3],((u[2]+1)*u[3]-(1+u[1])*u[4])/2+p[1]*u[4]];state_dim=4,param_dim=2);

julia> m = CollocationMesh(8,5); t = 2π*mesh_base_grid(m);

julia> o = PeriodicOrbit(OrbitSegment(m,[cos.(t) sin.(t) zeros(length(t),2)]',2π,0.));

julia> continue_pd(f,o,[0.,0.],(1,2);method=PALC(max_steps=1)).kind
:PD
```
"""
continue_pd(sys::BifurcationSystem,orbit::PeriodicOrbit,params,param_indices;kwargs...) =
    _cy_continue(sys,:PD,orbit,params,param_indices;kwargs...)

"""
    continue_ns(sys, orbit, params, param_indices; theta0=nothing, method=PALC(), detect_codim2=true, kwargs...)

Continue the complex boundary condition of [Kuznetsov (2023)](@cite:Kuznetsov2023a),
equation (10.88), with one complex border. The auxiliary vector contains
the physical period and the Floquet angle in radians. Test four resonances,
Chenciner, fold–torus, flip–torus and double torus points.

```jldoctest
julia> using WaveBifurcations, WaveOrbits, WaveContinuation

julia> f = BifurcationSystem((u,p)->[(1-u[1]^2-u[2]^2)*u[1]-u[2],(1-u[1]^2-u[2]^2)*u[2]+u[1],p[1]*u[3]-p[2]*u[4],p[1]*u[4]+p[2]*u[3]];state_dim=4,param_dim=2);

julia> m = CollocationMesh(8,5); t = 2π*mesh_base_grid(m);

julia> o = PeriodicOrbit(OrbitSegment(m,[cos.(t) sin.(t) zeros(length(t),2)]',2π,0.));

julia> continue_ns(f,o,[0.,0.2],(1,2);method=PALC(max_steps=1)).kind
:NS
```
"""
continue_ns(sys::BifurcationSystem,orbit::PeriodicOrbit,params,param_indices;kwargs...) =
    _cy_continue(sys,:NS,orbit,params,param_indices;kwargs...)

# The equilibrium normal form uses β₂ w₁ in the second equation. Recover
# H₀₀₀₁ from A H + f_α K₀₁ = 0 and cancellation of the β₂ w₀ term.
# Dropping this translation would give the wrong saddle in physical units.
function _cy_bt_shift(sys,bt)
    (;u,params,param_indices,q0,p1,K01,a) = bt
    A = evaluate_state_jacobian(sys,u,params)
    k = zero(params)
    k[collect(param_indices)] = K01
    v = _cm_projected(A,p1,q0,-evaluate_param_jacobian(sys,u,params)*k)
    r = multilinear_B(sys,u,params,q0,v)+mixed_df_du_dalpha(sys,u,params,q0,k)
    return v - (dot(p1,r)/(2a))*q0
end

"""
    bt_homoclinic_predictor(sys, bt, eps_scale; half_period=nothing, n_intervals=30, degree=4, order=3)

Construct the small loop near a nondegenerate Bogdanov–Takens point.
Here `s = ε t`, and `order` counts powers of `ε` in the physical state.
Order two retains the leading displacement. Order three adds the velocity
and the odd logarithmic correction at fixed turning time. The parameter
map includes the quadratic displacement in the second unfolding parameter.
The default half-length is six slow time units. The profile uses the terms
through physical order three of [Al-Hdaibat et al. (2016)](@cite:Al-Hdaibat2016),
equations (27), (30), (36) and (70). The unfolding retains the leading terms
in both parameters and their quadratic change of coordinates. See also
[Beyn (1994)](@cite:BEYN1994),
equation (3.12), [Bosschaert and Kuznetsov (2024)](@cite:Bosschaert2024),
Section 3.1, and [Kuznetsov (2023)](@cite:Kuznetsov2023a), Theorem 8.9.

```jldoctest
julia> using WaveBifurcations

julia> f = BifurcationSystem((x,p)->[x[2],p[1]+p[2]*x[1]+x[1]^2-x[1]*x[2]];state_dim=2,param_dim=2);

julia> bt = bogdanov_takens_normal_form(f,zeros(2),zeros(2));

julia> h = bt_homoclinic_predictor(f,bt,0.05);

julia> h.params[1]/h.params[2]^2 ≈ -6/25
true
```
"""
function bt_homoclinic_predictor(sys::BifurcationSystem,bt::BogdanovTakensNormalForm{T},
        eps_scale;half_period=nothing,n_intervals=30,degree=4,order=3) where T
    bt.nondegenerate || throw(ArgumentError("Use a nondegenerate Bogdanov–Takens point."))
    order in (2,3) || throw(ArgumentError("Choose physical order two or three."))
    e = _check_pos_real(T,"eps_scale",eps_scale)
    L = isnothing(half_period) ? 6/e : _check_pos_real(T,"half_period",half_period)
    mesh = CollocationMesh(n_intervals,degree;T)
    (;a,b,q0,q1,K10,K01,K02) = bt
    β1 = -4e^4/a
    β2 = (10b/(7a))*e^2
    p = copy(bt.params)
    ij = collect(bt.param_indices)
    p[ij] += β1*K10 + β2*K01 + (β2^2/2)*K02
    saddle = bt.u + β2*_cy_bt_shift(sys,bt) + (2e^2/a)*q0
    function profile(τ)
        s = e*L*(2τ-1)
        S = inv(cosh(s))^2
        x = saddle - (6e^2/a)*S*q0
        if order==3
            # For U=2−6sech²s, (∂²−2U)(U′ log cosh s) =
            # (−4+7sech²s)U′. This fixes the sign and 6/7 factor.
            v = (12e^3/a)*S*tanh(s)
            x += v*(q1 - (6b/(7a))*log(cosh(s))*q0)
        end
        return x
    end
    values = hcat(map(profile,mesh_base_grid(mesh))...)
    seg = OrbitSegment(mesh,values,2L,p[ij[1]];converged=false)
    return BTHomoclinicPredictor(seg,saddle,p,bt.param_indices,e,L,Int(order),bt)
end

"""
    bt_to_homoclinic_problem(sys, pred; active_param=1)

Prepare a `WaveOrbits.HomoclinicProblem` at fixed truncation time. Select
the first or second member of the unfolding pair. Correct that parameter
together with the saddle and the trajectory by setting the scalar connection
defect to zero. The returned guess can then be solved at fixed parameter.
See [Kuznetsov (2023)](@cite:Kuznetsov2023a), equations (10.92)–(10.97)
and [Beyn (1994)](@cite:BEYN1994), Section 4.

```jldoctest
julia> using WaveBifurcations, WaveOrbits

julia> f = BifurcationSystem((x,p)->[x[2],p[1]+p[2]*x[1]+x[1]^2-x[1]*x[2]];state_dim=2,param_dim=2);

julia> bt = bogdanov_takens_normal_form(f,zeros(2),zeros(2));

julia> h = bt_to_homoclinic_problem(f,bt_homoclinic_predictor(f,bt,0.05));

julia> solve_connecting_orbit(h.problem,h.guess,h.parameter).segment.converged
true
```
"""
function bt_to_homoclinic_problem(sys::BifurcationSystem,pred::BTHomoclinicPredictor{T};
                                  active_param=1) where T
    i = pred.param_indices[_check_param_index(2,active_param,"active_param")]
    p,s = pred.params,pred.segment
    function make_problem(eq)
        return HomoclinicProblem((u,a)->evaluate_rhs(sys,u,_cm_set(p,i,a));
            state_dim=sys.state_dim,parameter_name=sys.param_names[i],
            jacobian=(u,a)->evaluate_state_jacobian(sys,u,_cm_set(p,i,a)),
            param_jacobian=(u,a)->evaluate_param_jacobian(sys,u,_cm_set(p,i,a),i),
            equilibrium=eq,solve_equilibrium=true,half_length=pred.half_period)
    end
    D = CollocationDiscretization(s.mesh;base_nodes=s.base_nodes)
    seed = OrbitSegment(s.mesh,s.values,s.period,p[i];base_nodes=s.base_nodes,converged=false)
    prob = build_zero_problem(make_problem(pred.u_saddle),D;guess=seed)
    k = length(s.values)+1
    function fun(y,lin)
        z = copy(y)
        z[k] = 0
        r = evaluate_residual(prob,z,y[k])
        lin || return r,nothing
        J,dp = evaluate_jacobian(prob,z,y[k])
        J[:,k] = dp
        return r,J
    end
    y,err,it,ok = _cm_newton(fun,[vec(s.values);p[i];pred.u_saddle],64eps(T),25)
    ok || throw(BifurcationConvergenceError(:bt_to_homoclinic_problem,:newton,
        "The free-parameter connection correction failed.",it,err))
    parameter = y[k]
    u_saddle = y[k+1:end]
    values = reshape(y[1:k-1],size(s.values))
    excursion = maximum(norm(u-u_saddle) for u in eachcol(values))
    excursion > pred.epsilon^2*norm(pred.bt.q0)/abs(pred.bt.a) ||
        throw(BifurcationConvergenceError(:bt_to_homoclinic_problem,:trivial,
             "The corrected connection collapsed to the saddle.",it,err))
    guess = OrbitSegment(s.mesh,values,s.period,parameter;base_nodes=s.base_nodes,
                         residual_norm=err,aux_params=[zero(T);u_saddle])
    return (;problem=make_problem(u_saddle),guess,u_saddle,parameter,params=_cm_set(p,i,parameter))
end
