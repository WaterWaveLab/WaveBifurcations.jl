# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

export z2_group, o2_group, dn_group, d4_square_group, d6_hex_group, check_equivariance,
       kernel_isotropy_subgroups, algebraic_bifurcation_equations,
       switch_equivariant_branch, swift_hohenberg_1d_system,
       swift_hohenberg_2d_system, continue_snaking_1d

"""
    z2_group(action)
    z2_group(n::Integer)

Specify an involution by a matrix or a linear function. A dimension requests
sign reversal on the entire state, as in the sign symmetry of equation (1.5)
of [Lloyd et al. (2008)](@cite:Lloyd2008).

```jldoctest
julia> using WaveBifurcations

julia> z2_group(3).order
2
```
"""
z2_group(action) = SymmetryGroupSpec(:Z2, (:flip=>action,); order=2)
function z2_group(n::Integer)
    _check_pos_int("n",n)
    return z2_group(u -> (length(u)==n ? -u : throw(DimensionMismatch("Expected $n entries."))))
end

"""
    o2_group(n::Integer; grid = :periodic)

Give the one-cell translation and reflection about the first sample.
These generate the grid subgroup of the circle action in
[Golubitsky, Stewart and Schaeffer (1988)](@cite:Golubitsky1988),
Chapter XX, equations (1.4)–(1.6). The continuous symmetry is recorded
separately as `Translation1D()`.

```jldoctest
julia> using WaveBifurcations

julia> o2_group(8).kind
:O2
```
"""
function o2_group(n::Integer; grid=:periodic)
    _check_pos_int("n",n; min_val=3)
    grid === :periodic || throw(ArgumentError("Use a periodic grid."))
    idx = [mod(-j,n)+1 for j in 0:n-1]
    return SymmetryGroupSpec(:O2, (:shift=>(u->circshift(u,1)), :reflect=>(u->u[idx]));
        continuous_generators=(Translation1D(),), description="Translation and reflection on $n samples")
end

"""
    dn_group(m::Integer, action_r, action_s)

Specify a rotation of order `m` and a reflection conjugating it to its
inverse, following [Golubitsky, Stewart and Schaeffer (1988)](@cite:Golubitsky1988),
Chapter XIII, p. 70. The caller supplies a linear representation.

```jldoctest
julia> using WaveBifurcations

julia> dn_group(4, [0 -1;1 0], [1 0;0 -1]).order
8
```
"""
function dn_group(m::Integer,action_r,action_s)
    _check_pos_int("m",m; min_val=2)
    return SymmetryGroupSpec(:Dn,(:rotate=>action_r,:reflect=>action_s); order=2m)
end

function _eq_grid_action(f,nx,ny)
    idx = [mod(a,nx)+1+nx*mod(b,ny) for j in 0:ny-1 for i in 0:nx-1
           for (a,b) in (f(i,j),)]
    return u -> u[idx]
end

"""
    d4_square_group(nx::Integer, ny::Integer)

Act by a quarter turn and a mirror on a periodic square in Julia column
order, with the first coordinate varying fastest. Equal grid counts are
required. See [Golubitsky, Stewart and Schaeffer (1988)](@cite:Golubitsky1988),
Chapter XIII, Section 1.

```jldoctest
julia> using WaveBifurcations

julia> d4_square_group(8,8).order
8
```
"""
function d4_square_group(nx::Integer,ny::Integer)
    nx == ny && nx >= 3 || throw(ArgumentError("D4 requires an equal grid of size at least three."))
    r = _eq_grid_action((i,j)->(j,-i),nx,ny)
    s = _eq_grid_action((i,j)->(i,-j),nx,ny)
    return SymmetryGroupSpec(:D4,(:rotate=>r,:reflect=>s); order=8)
end

"""
    d6_hex_group(nx::Integer, ny::Integer)

Act by a sixth turn and reflection on an equal-count rhombic grid in the
primitive lattice coordinates of [Lloyd et al. (2008)](@cite:Lloyd2008),
Section 2.2. The first index varies fastest. A rectangular array of Cartesian
samples does not in general carry this action.

```jldoctest
julia> using WaveBifurcations

julia> d6_hex_group(7,7).order
12
```
"""
function d6_hex_group(nx::Integer,ny::Integer)
    nx == ny && nx >= 3 || throw(ArgumentError("D6 requires equal counts along both lattice vectors."))
    r = _eq_grid_action((i,j)->(i+j,-i),nx,ny)
    s = _eq_grid_action((i,j)->(j,i),nx,ny)
    return SymmetryGroupSpec(:D6,(:rotate=>r,:reflect=>s); order=12)
end

_eq_apply(g::AbstractMatrix,x) = g*x
_eq_apply(g,x) = g(x)

"""
    check_equivariance(sys::EquivariantPDESystem, u, params)

Test `F(gu) = gF(u)` at the supplied state, returning the named tuple
`(; max_error, is_equivariant, generator_errors)` with the worst infinity-norm
defect across all group generators, a tolerance check `is_equivariant`, and
the per-generator defect dictionary `generator_errors`. See
[Golubitsky, Stewart and Schaeffer (1988)](@cite:Golubitsky1988),
Chapter XIII, equation (3.1).

```jldoctest
julia> using WaveBifurcations

julia> s = EquivariantPDESystem((x,p)->x.^3, z2_group(1); state_dim=1);

julia> check_equivariance(s,[1.],[0.]).is_equivariant
true
```
"""
function check_equivariance(sys::EquivariantPDESystem,u,params)
    T = _promote_float_type(u,params)
    x,p = _as_float_vec(T,u),_as_float_vec(T,params)
    f = evaluate_rhs(sys,x,p)
    generator_errors = Dict{Symbol,T}()
    for (key,g) in sys.group.generators
        generator_errors[key] = norm(evaluate_rhs(sys,_eq_apply(g,x),p)-_eq_apply(g,f),Inf)
    end
    max_error = maximum(values(generator_errors); init=zero(T))
    scale = get(sys.metadata,:linear_scale,one(T))
    tol = 64eps(T)*(one(T)+norm(f,Inf)+scale*norm(x,Inf))
    return (; max_error, is_equivariant=max_error<=tol, generator_errors)
end

# P evaluates the retained real Fourier modes on the quadrature grid.
# The product P' N(Pu) uses a quadrature exact for the nonlinear projection.
struct _SHField{T}
    linear::Matrix{T}
    interp::Union{Nothing,Matrix{T}}
    cq::Bool
end

_sh_nonlinear(x,b,cq) = cq ? b*x^3-x^5 : b*x^2-x^3
_sh_derivative(x,b,cq) = cq ? 3b*x^2-5*x^4 : 2b*x-3*x^2
_sh_eval(f,u) = isnothing(f.interp) ? u : f.interp*u
function _sh_project(f,u)
    P = f.interp
    return isnothing(P) ? u : (P'*u).*size(P,2)./size(P,1)
end

function (f::_SHField)(u,p)
    v = _sh_eval(f,u)
    g = _sh_nonlinear.(v,p[2],f.cq)
    return f.linear*u + p[1]*u + _sh_project(f,g)
end

function _sh_jacobian(f,u,p)
    d = _sh_derivative.(_sh_eval(f,u),p[2],f.cq)
    P = f.interp
    J = isnothing(P) ? Diagonal(d) : (P'*(d.*P))*(size(P,2)//size(P,1))
    return (f.linear+J) + p[1]*I
end

function _sh_system(f,group,metadata,sym)
    jac(u,p) = _sh_jacobian(f,u,p)
    pjac(u,p) = hcat(u,_sh_project(f,_sh_eval(f,u).^(f.cq ? 3 : 2)))
    return EquivariantPDESystem(f,group; state_dim=size(f.linear,1),param_dim=2,
        param_names=[:r, f.cq ? :b3 : :nu],jacobian=jac,param_jacobian=pjac,
        waterwave_symmetries=sym,metadata)
end

# The mean column has squared norm n/2 just like every sine and cosine.
function _sh_basis(T,n,k)
    E = [cospi(T(2j*l)/n) for j in 0:n-1, l in 0:k]
    E[:,1] ./= sqrt(T(2))
    O = [sinpi(T(2j*l)/n) for j in 0:n-1, l in 1:k]
    return E,O
end

"""
    swift_hohenberg_1d_system(N; L = 20π, T = Float64, model = :cubic_quintic)

Discretize the periodic stationary equation
`r u − (1 + ∂ₓ²)²u + b₃u³ − u⁵ = 0` with parameters `[r,b₃]`.
Alternatively `model=:quadratic_cubic` uses `νu² − u³` with `[r,ν]`.
See [Lloyd et al. (2008)](@cite:Lloyd2008), equations (1.2) and (1.5),
with `r = −μ`. Fourier differentiation follows
[Trefethen (2000)](@cite:Trefethen2000), Chapter 3. Samples start at zero.
Exact product quadrature preserves translations on the retained modes.
An even grid leaves the unpaired Nyquist mode linear.

```jldoctest
julia> using WaveBifurcations

julia> s = swift_hohenberg_1d_system(17; L=2π);

julia> check_equivariance(s, ones(17), [0.,2.]).is_equivariant
true
```
"""
function swift_hohenberg_1d_system(N::Integer; T=Float64,L=20*T(π),model=:cubic_quintic)
    n = _check_pos_int("N",N; min_val=5)
    len = _check_pos_real(T,"L",L)
    model in (:cubic_quintic,:quadratic_cubic) || throw(ArgumentError("Unknown nonlinearity."))
    cq = model === :cubic_quintic
    k = (n-1)÷2
    E,O = _sh_basis(T,n,k)
    modes = T(2)*T(π)/len .* T.(0:k)
    spec = @. -(1-modes^2)^2
    V = hcat(E,O)
    linear = (V*Diagonal(vcat(spec,spec[2:end]))*V') .* (T(2)/n)
    if iseven(n)
        v = [isodd(i) ? one(T) : -one(T) for i in 1:n]
        linear -= ((1-(n*T(π)/len)^2)^2/n)*(v*v')
    end
    M = (cq ? 6 : 4)*k+1
    P = (hcat(_sh_basis(T,M,k)...)*V') .* (T(2)/n)
    group = o2_group(n)
    if cq
        group = SymmetryGroupSpec(:O2,(group.generators...,:flip=>(u->-u));
            continuous_generators=group.continuous_generators,description="Circle action and sign reversal")
    end
    metadata = Dict{Symbol,Any}(:dimension=>1,:N=>n,:L=>len,:model=>model,
        :x=>[len*i/n for i in 0:n-1],:even=>E,:odd=>O,:wavenumbers=>modes,
        :spectrum=>spec,:linear_scale=>maximum(abs,linear))
    return _sh_system(_SHField(linear,P,cq),group,metadata,(Translation1D(),SpatialReflection()))
end

"""
    swift_hohenberg_2d_system(nx, ny; Lx = 4π, Ly = 4π, T = Float64, lattice = :auto)

Discretize `r u − (1 + Δ)²u + νu² − u³` by periodic Fourier collocation
with parameters `[r,ν]` and the first grid index varying fastest.
The square has quarter-turn symmetry. The choice `Ly=Lx/√3` with equal
counts selects the primitive cell spanned by `(Lx/2,Ly/2)` and `(0,Ly)`
of [Lloyd et al. (2008)](@cite:Lloyd2008), equations (2.3)–(2.5).
Use `lattice=:rectangle` to keep a Cartesian rectangle at this aspect
ratio. The arrays `metadata[:x]` and `metadata[:y]` are physical coordinates.
Pointwise products on coarse grids can alias higher harmonics. Use at
least nine points per direction to resolve the critical cubic projections
on the default square.

```jldoctest
julia> using WaveBifurcations

julia> swift_hohenberg_2d_system(9,9; Ly=4π/sqrt(3)).group.kind
:D6
```
"""
function swift_hohenberg_2d_system(nx::Integer,ny::Integer; T=Float64,Lx=4*T(π),
                                    Ly=4*T(π),lattice=:auto)
    nx = _check_pos_int("nx",nx; min_val=3)
    ny = _check_pos_int("ny",ny; min_val=3)
    X,Y = _check_pos_real(T,"Lx",Lx),_check_pos_real(T,"Ly",Ly)
    lattice in (:auto,:hexagonal,:rectangle,:square) || throw(ArgumentError("Unknown lattice."))
    hexratio = isapprox(X,sqrt(T(3))*Y; rtol=max(16eps(T),T(4eps(Float64))))
    hex = lattice == :hexagonal || (lattice==:auto && hexratio && nx==ny)
    square = !hex && X==Y && nx==ny
    lattice==:square && !square && throw(ArgumentError("A square needs equal grid counts and lengths."))
    hex && !hexratio && throw(ArgumentError("The hexagonal lattice needs Ly=Lx/√3."))
    group = if hex
        d6_hex_group(nx,ny)
    elseif square
        d4_square_group(nx,ny)
    else
        sx = _eq_grid_action((i,j)->(-i,j),nx,ny)
        sy = _eq_grid_action((i,j)->(i,-j),nx,ny)
        SymmetryGroupSpec(:D2,(:mirror_x=>sx,:mirror_y=>sy); order=4)
    end
    ij = [(i,j) for j in 0:ny-1 for i in 0:nx-1]
    x = [X*i/(hex ? 2nx : nx) for (i,j) in ij]
    y = [Y*(T(j)/ny + (hex ? T(i)/(2nx) : zero(T))) for (i,j) in ij]
    # Select the shortest reciprocal representative in each residue class.
    # Folding each coordinate separately would break the sixth turn.
    function symbol(i,j)
        if hex
            q = minimum(a*a-a*b+b*b for a in (i,i-nx), b in (j,j-ny))
            return -(1-(4*T(π)/X)^2*q)^2
        end
        return -(1-(2*T(π)*min(i,nx-i)/X)^2-(2*T(π)*min(j,ny-j)/Y)^2)^2
    end
    n = nx*ny
    spec = [symbol(i,j) for (i,j) in ij]
    co = [cospi(T(2l)/n) for l in 0:n-1]
    col = [sum(spec[h]*co[mod(i*a*ny+j*b*nx,n)+1] for (h,(a,b)) in enumerate(ij))/n
           for (i,j) in ij]
    linear = [col[mod(i-a,nx)+nx*mod(j-b,ny)+1] for (i,j) in ij, (a,b) in ij]
    metadata = Dict{Symbol,Any}(:dimension=>2,:nx=>nx,:ny=>ny,:Lx=>X,:Ly=>Y,
        :x=>x,:y=>y,:indices=>ij,:spectrum=>spec,:linear_scale=>maximum(abs,linear),
        :lattice=>hex ? :hexagonal : square ? :square : :rectangle)
    return _sh_system(_SHField(linear,nothing,false),group,metadata,(Translation2D(),))
end

# Restrict the dealiased Galerkin equations to one reflection class. The
# opposing class omits a carrier component to fix the translation phase.
function _snake_coordinates(sys,p,kind)
    T = eltype(p)
    m = sys.metadata
    n,L = m[:N],m[:L]
    k = (n-1)÷2
    j = round(Int,L/(2*T(π)))
    1 <= j < k || throw(ArgumentError("Resolve the carrier and its sidebands."))
    E,O = _sh_basis(T,size(sys.rhs.interp,1),k)
    e,o = m[:even],m[:odd]
    even = kind === :L0 || !sys.rhs.cq
    idx = [i for i in 1:k if i != j]
    spec = m[:spectrum]
    if even
        return (; V=E, W=O[:,idx], lift=e, opposite=o[:,idx], d=spec, other=spec[idx.+1],
                carrier=j+1, b=p[2], cq=sys.rhs.cq)
    end
    idx = [i for i in 1:k+1 if i != j+1]
    return (; V=O, W=E[:,idx], lift=o, opposite=e[:,idx], d=spec[2:end], other=spec[idx],
            carrier=j, b=p[2], cq=sys.rhs.cq)
end

function _snake_problem(V,d,b,cq)
    scale = 2*one(eltype(V))/size(V,1)
    # Scale each equation by a fixed positive constant. Without this
    # equilibration the largest eigenvalue grows as the fourth power of
    # the cutoff and can mask a simple fold in the numerical rank test.
    rows = inv.(max.(one(eltype(d)),abs.(d)))
    F(u,r) = rows.*((d .+ r).*u + scale*(V'*_sh_nonlinear.(V*u,b,cq)))
    function J(u,r)
        t = _sh_derivative.(V*u,b,cq)
        return (rows.*(Diagonal(d .+ r) + scale*(V'*(t.*V))), rows.*u)
    end
    # Keep the Fourier transforms outside scalar jet arithmetic during fold
    # location. Each column is an ordinary power-series coefficient.
    function taylor(u,r)
        y = map(a -> V*a,u)
        product(a,b) = ntuple(i -> sum(a[j].*b[i+1-j] for j in 1:i),length(u))
        y2 = product(y,y)
        y3 = product(y,y2)
        low,high = cq ? (y3,product(y2,y3)) : (y2,y3)
        return ntuple(length(u)) do i
            rows.*(d.*u[i] + sum(r[j]*u[i+1-j] for j in 1:i) + scale*(V'*(b*low[i]-high[i])))
        end
    end
    return ZeroProblem(F; jacobian=J, taylor, parameter_name=:r)
end

function _snake_start(sys,C,r,kind)
    T = typeof(r)
    r < 0 || throw(ArgumentError("Start a localized branch at negative r."))
    g = C.cq ? 3*C.b : 38*C.b^2/9-3
    g > 0 || throw(ArgumentError("The roll bifurcation must be subcritical."))
    L = sys.metadata[:L]
    x = [t <= L/2 ? t : t-L for t in sys.metadata[:x]]
    carrier = kind === :L0 ? cos.(x) : C.cq ? sin.(x) : -cos.(x)
    u = sqrt(-8r/g) .* carrier ./ cosh.(sqrt(-r).*x./2)
    return (2*(C.lift'*u))/length(x)
end

function _snake_opposite(C,a,r)
    t = _sh_derivative.(C.V*a,C.b,C.cq)
    return Diagonal(C.other .+ r) + (2*(C.W'*(t.*C.W)))/length(t)
end

# Localize an antisymmetric zero crossing by solving the equilibrium and
# normalized null-vector equations together. The Jacobian is analytic.
function _snake_pitchfork(C,prob,left,right,tol)
    T = eltype(C.d)
    a = (left.state+right.state)/2
    r = (left.parameter+right.parameter)/2
    J = _snake_opposite(C,a,r)
    F = generic_eigen(J)
    v = F.vectors[:,argmin(abs.(F.values))]
    v = real.(v/v[argmax(abs.(v))])
    v /= norm(v)
    n,h = length(a),length(v)
    for _ in 1:12
        J = _snake_opposite(C,a,r)
        f = vcat(prob.residual(a,r),J*v,(dot(v,v)-1)/2)
        if norm(f,Inf) <= tol
            dist = norm(a-left.state)+norm(a-right.state)
            dist <= 2norm(right.state-left.state) || return nothing
            return (; a,r,v,error=norm(f,Inf))
        end
        t = C.V*a
        dd = C.cq ? (6*C.b).*t-20*t.^3 : 2*C.b .- 6*t
        K = 2*(C.W'*((dd.*(C.W*v)).*C.V))/length(t)
        Ja,Jr = prob.jacobian(a,r)
        A = [Ja zeros(T,n,h) Jr
             K J v
             zeros(T,1,n) v' zero(T)]
        fac = lu(A; check=false)
        issuccess(fac) || return nothing
        step = fac \ f
        a -= step[1:n]
        v -= step[n+1:n+h]
        r -= step[end]
    end
    return nothing
end

function _snake_lift_point(P,V,policy)
    T = eltype(P.state)
    verdict = WaterWaveBase.assess_precision(T,policy;
        condition_number=max(one(T),P.condition_estimate))
    return BranchPoint(V*P.state,P.parameter,V*P.tangent_state,P.tangent_param,P.arclength,
        P.monitors,P.residual_norm,P.plane_residual,P.step_size,P.newton_iters,
        P.linear_residual,P.condition_estimate,verdict,P.event,P.index,P.valid)
end

function _snake_continue(prob,a::Vector{T},r,V,tangent;kwargs...) where T
    method = PALC(;kwargs...)
    # A precision warning changes the tuple type of a verdict. The internal
    # PALC array has a single concrete type. Apply the requested policy on
    # lifting, using each individual condition estimate and a wider array.
    work = PALC(;kwargs...,precision_policy=WaterWaveBase.PrecisionPolicy(;mode=:off))
    br = continue_branch(prob,a,r,work;tangent)
    lift(pt) = _snake_lift_point(pt,V,method.precision_policy)
    points = BranchPoint{T}[lift(pt) for pt in br]
    specials = SpecialPoint{T}[SpecialPoint(q.kind,lift(q.point),q.bracket,
        q.residual,q.converged,q.label,q.diagnostics) for q in br.specials]
    return br,WaveBranch(points,specials,br.arcs,method,br.status,br.parameter_name,
                         br.factorizations,br.linear_solves,br.residual_evals,br.metadata)
end

function _snake_rung(C,bp,tol,rung_steps,ds)
    T = eltype(C.d)
    V = hcat(C.V,C.W)
    prob = _snake_problem(V,vcat(C.d,C.other),C.b,C.cq)
    w = vcat(zero(bp.a),bp.v)
    amp = min(ds/4,norm(bp.a)/40)
    for _ in 1:6
        u = vcat(bp.a,amp*bp.v)
        r = bp.r
        for _ in 1:12
            f = prob.residual(u,r)
            defect = dot(w,u)-amp
            if max(norm(f,Inf),abs(defect)) <= tol
                _,path = _snake_continue(prob,u,r,hcat(C.lift,C.opposite),(w,zero(T));
                    step=ds/2,max_step=ds,max_steps=rung_steps,
                    detect_folds=false,newton_tol=tol,step_tol=tol,linear_solver=DirectBordered())
                return length(path)>1 && path[1].valid ? path : nothing
            end
            J,g = prob.jacobian(u,r)
            fac = lu([J g; w' zero(T)];check=false)
            issuccess(fac) || break
            step = fac \ vcat(f,defect)
            u -= step[1:end-1]
            r -= step[end]
        end
        amp /= 2
    end
    return nothing
end

function _snake_rungs!(events,kind,C,prob,br,tol,rung_steps,ds)
    prior = last(logabsdet(_snake_opposite(C,br[1].state,br[1].parameter)))
    for j in 2:length(br)
        pt = br[j]
        current = last(logabsdet(_snake_opposite(C,pt.state,pt.parameter)))
        if prior*current <= 0
            bp = _snake_pitchfork(C,prob,br[j-1],pt,tol)
            if bp !== nothing && abs(bp.a[C.carrier]) > sqrt(tol)
                rung = _snake_rung(C,bp,tol,rung_steps,ds)
                push!(events,(; kind=:pitchfork,branch=kind,bracket=(j-1,j),
                    parameter=bp.r,state=C.lift*bp.a,direction=C.opposite*bp.v,
                    residual=bp.error,switched=rung!==nothing,rung))
            end
        end
        prior = current
    end
end

"""
    continue_snaking_1d(sys, params; branch_kinds = (:L0,:Lpi), param_index = 1,
                        max_steps = 80, detect_rungs = true, step = 0.05,
                        rung_steps = 16, initial_states = nothing, tol = nothing)

Follow localized periodic-domain solutions in the control parameter `r`.
Supply `[r,b₃]` or `[r,ν]` starting on the small negative side of onset.
The cubic–quintic representatives are even and odd, respectively. With
quadratic forcing both are even, with opposite centre extrema as in
[Burke and Knobloch (2006)](@cite:Burke2006), equations (17)–(18) and
Figure 8. Supply optional nodal profiles in a dictionary keyed by branch.

Pseudo-arclength continuation follows [Uecker et al. (2014)](@cite:Uecker2014),
Section 2.1. The phase condition uses the carrier as a fixed reference
profile in the periodic inner product of [Dohnal et al. (2014)](@cite:Dohnal2014),
Section 2.5. The opposite-parity Jacobian tests for the symmetry breaking described by
[Govaerts (2000)](@cite:Govaerts2000), Sections 8.1.2 and 8.1.6. Each resolved
crossing records an attempted branch switch and the resulting path in
`rung`. The flag `connected` reports a numerical match to an independently
located pitchfork on the other branch after phase alignment. The distance
from that pitchfork to an interpolated point, in Fourier amplitude and
parameter, must be less than one fifth of the local step in amplitude.
The entry `endpoint.distance` gives this mismatch. A short rung may miss
the other branch. The window estimates the range of observed folds on the
finite domain, with NaNs if none were resolved.

The branch states contain nodal samples. Arclength, tangents and equation
defects use real Fourier amplitudes, with each residual divided by the
larger of one and the absolute linear Fourier symbol at onset. The
condition estimate and the associated precision warning refer to this
scaled system. Single precision can miss shallow folds.

```jldoctest
julia> using WaveBifurcations

julia> s = swift_hohenberg_1d_system(101);

julia> b = continue_snaking_1d(s,[-0.2,2.]; max_steps=2,detect_rungs=false);

julia> length(b.branches[:L0]) == 3
true
```
"""
function continue_snaking_1d(sys::EquivariantPDESystem,params; branch_kinds=(:L0,:Lpi),
        param_index=1,max_steps=80,detect_rungs=true,step=0.05,rung_steps=16,
        initial_states=nothing,tol=nothing,kwargs...)
    sys.rhs isa _SHField && get(sys.metadata,:dimension,0)==1 ||
        throw(ArgumentError("Use a one-dimensional Swift–Hohenberg system."))
    param_index==1 && length(params)==2 || throw(ArgumentError("Continue r with [r, coefficient]."))
    T = eltype(sys.rhs.linear)
    p = T.(params)
    ds = _check_pos_real(T,"step",step)
    ε = isnothing(tol) ? (T==Float32 ? 8eps(T) : 4eps(T)^(T(4)/5)) : _check_pos_real(T,"tol",tol)
    branches = Dict{Symbol,WaveBranch{T}}()
    folds = Dict{Symbol,Vector{SpecialPoint{T}}}()
    events = NamedTuple[]
    values_r = T[]
    for kind in branch_kinds
        kind in (:L0,:Lpi) || throw(ArgumentError("Use :L0 or :Lpi."))
        C = _snake_coordinates(sys,p,kind)
        prob = _snake_problem(C.V,C.d,C.b,C.cq)
        a = isnothing(initial_states) ? _snake_start(sys,C,p[1],kind) :
            (2*(C.lift'*initial_states[kind]))/sys.state_dim
        # This seed is on a regular graph over r. Orient the initial
        # bordered solve with r so the large fourth-order symbol does
        # not enter a global numerical-rank test in single precision.
        direction = get(kwargs,:direction,-1)
        br,path = _snake_continue(prob,a,p[1],C.lift,(zero(a),T(direction));
            step=ds/2,max_step=ds,max_steps,direction,
            linear_solver=DirectBordered(),newton_tol=ε,step_tol=ε,max_newton=30,kwargs...)
        br[1].valid && norm(br[1].state)>sqrt(ε) ||
            throw(ArgumentError("The localized seed failed. Supply initial_states or start nearer onset."))
        branches[kind] = path
        folds[kind] = SpecialPoint{T}[q for q in branches[kind].specials if q.kind==:LP && q.converged]
        append!(values_r,[q.point.parameter for q in folds[kind]])
        detect_rungs && _snake_rungs!(events,kind,C,prob,br,ε,rung_steps,ds)
    end
    events = NamedTuple[_snake_match(sys,event,events) for event in events]
    window = isempty(values_r) ? (T(NaN),T(NaN)) : extrema(values_r)
    metadata = Dict{Symbol,Any}(:domain=>sys.metadata[:L],:N=>sys.state_dim,
        :model=>sys.metadata[:model],:tolerance=>ε,:phase_fixed=>true)
    return SnakingBranchResult{T}(branches,folds,events,window,metadata)
end

# Exact differentiation of the pointwise polynomial avoids differentiating a
# dense, constant Fourier transform one scalar operation at a time.
function _B_fn(sys::EquivariantPDESystem{<:_SHField})
    f = sys.rhs
    return function (u,p,h,k)
        t = _sh_eval(f,u)
        d = f.cq ? 6*p[2]*t-20*t.^3 : 2*p[2] .- 6*t
        _sh_project(f,d.*_sh_eval(f,h).*_sh_eval(f,k))
    end
end

function _C_fn(sys::EquivariantPDESystem{<:_SHField})
    f = sys.rhs
    return function (u,p,h,k,l)
        t = _sh_eval(f,u)
        d = f.cq ? 6*p[2] .- 60*t.^2 : -6
        _sh_project(f,d.*_sh_eval(f,h).*_sh_eval(f,k).*_sh_eval(f,l))
    end
end

function _sh_kernel(sys,p,tol)
    m = sys.metadata
    T = eltype(p)
    cols = Vector{T}[]
    for h in findall(q -> abs(p[1]+q)<=tol,m[:spectrum])
        if m[:dimension]==1
            push!(cols,m[:even][:,h])
            h > 1 && push!(cols,m[:odd][:,h-1])
        else
            a,b = m[:indices][h]
            nx,ny = m[:nx],m[:ny]
            h > 1+mod(-a,nx)+nx*mod(-b,ny) && continue
            θ = [2*(T(a*i)/nx + T(b*j)/ny) for (i,j) in m[:indices]]
            push!(cols,cospi.(θ))
            if !iszero(mod(2a,nx)) || !iszero(mod(2b,ny))
                push!(cols,sinpi.(θ))
            end
        end
    end
    return isempty(cols) ? zeros(T,sys.state_dim,0) : reduce(hcat,cols)
end

function _pde_basis(sys,x,p,L,kernel,tol; spectral_tol=nothing)
    T = eltype(x)
    if !isnothing(kernel)
        V = kernel isa AbstractVector ? reshape(T.(kernel),:,1) : Matrix{T}(kernel)
    elseif sys isa EquivariantPDESystem && sys.rhs isa _SHField && iszero(x)
        # Near onset the low spectral symbols have unit scale even if the
        # stiffness of the highest harmonics grows like the fourth power of N.
        τ = isnothing(spectral_tol) ? 64eps(T)*max(one(T),abs(p[1])) : spectral_tol
        V = _sh_kernel(sys,p,τ)
    else
        V = generic_nullspace(L; atol=tol)
    end
    size(V,1)==length(x) || throw(DimensionMismatch("Kernel columns must be state vectors."))
    norm(L*V) <= 4tol*(1+norm(V)) || throw(ArgumentError("The supplied directions are outside the kernel."))
    issuccess(lu(V'*V;check=false)) || throw(ArgumentError("Dependent kernel columns."))
    return V
end

function _pde_tolerance(A)
    T = eltype(A)
    return 32eps(T)*max(one(T),opnorm(A,Inf))
end

# Enumerate the finite image on the kernel, then close the list of fixed
# spaces under intersections. Repetitions from nonfaithful actions disappear.
function _pde_isotropy(sys,V,tol)
    T = eltype(V)
    k = size(V,2)
    result = IsotropySubgroup{T}[]
    iszero(k) && return result
    group = sys.group
    Id = Matrix{T}(I,k,k)
    reduced = Matrix{T}[]
    dual = (V'*V) \ V'
    for (_,g) in group.generators
        U = reduce(hcat,[_eq_apply(g,V[:,i]) for i in 1:k])
        H = dual*U
        norm(V*H-U)<=tol*(1+norm(U)) || throw(ArgumentError("The group does not preserve this kernel."))
        push!(reduced,H)
    end
    elements = [Id]
    limit = isnothing(group.order) ? 4*sys.state_dim : group.order
    for M in elements, g in reduced
        h = g*M
        any(q -> norm(q-h)<=tol,elements) && continue
        length(elements)<limit || throw(ArgumentError("The generators exceed the declared finite grid group."))
        push!(elements,h)
    end
    spaces = [Id]
    for Q in spaces
        for g in elements
            defect = (g-Id)*Q
            norm(defect) <= tol && continue
            H = Q*generic_nullspace(defect;atol=tol)
            any(B -> size(B,2)==size(H,2) && norm(H-B*(B'*H))<=tol,spaces) || push!(spaces,H)
        end
    end
    for (i,Q) in enumerate(spaces)
        name = i==1 ? :trivial : size(Q,2)==0 ? :full : Symbol(:fixed_,i)
        X = V*Q
        push!(result,IsotropySubgroup(name,group.kind,X,size(X,2)==1,
              "Fixed space of the pointwise stabilizer in the kernel"))
    end
    return result
end

"""
    kernel_isotropy_subgroups(sys, u, params; kernel = nothing, tol = nothing)

Find distinct fixed spaces of the finite group image on the kernel,
including intersections, by equation (2.1) of Chapter XIII in
[Golubitsky, Stewart and Schaeffer (1988)](@cite:Golubitsky1988).
The columns of `fixed_basis` are in physical coordinates. An axial space
has dimension one. The branching lemma also requires absolute irreducibility
and a transverse crossing. Circle translations here are sampled on the grid.

```jldoctest
julia> using WaveBifurcations

julia> s = EquivariantPDESystem((x,p)->p[1]*x-x.^3,z2_group(1);state_dim=1);

julia> count(sg->sg.axial,kernel_isotropy_subgroups(s,[0.],[0.]))
1
```
"""
function kernel_isotropy_subgroups(sys::EquivariantPDESystem,u,params; kernel=nothing,tol=nothing)
    T = _promote_float_type(u,params)
    x,p = _as_float_vec(T,u),_as_float_vec(T,params)
    L = evaluate_state_jacobian(sys,x,p)
    τ = isnothing(tol) ? _pde_tolerance(L) : _check_pos_real(T,"tol",tol)
    V = _pde_basis(sys,x,p,L,kernel,τ;spectral_tol=tol)
    return _pde_isotropy(sys,V,max(something(tol,zero(T)),256eps(T)*sys.state_dim))
end

# Solve the complement equations by a single factorization. The tensor w
# stores second derivatives, so its contribution to the lift has weight 1/2.
function _pde_tensors(sys,x,p,j,kernel)
    T = eltype(x)
    _check_param_index(param_dimension(sys),j)
    L = evaluate_state_jacobian(sys,x,p)
    tol = _pde_tolerance(L)
    norm(evaluate_rhs(sys,x,p)) <= tol*(1+norm(x)) || throw(ArgumentError("Expected an equilibrium."))
    V = _pde_basis(sys,x,p,L,kernel,tol)
    n,k = size(V)
    k>0 || throw(ArgumentError("The state Jacobian has trivial kernel."))
    W = norm(L-L')<=tol ? V : generic_nullspace(L';atol=tol)
    size(W,2)==k || throw(ArgumentError("Supply the complete kernel."))
    H = lu(W'*V;check=false)
    issuccess(H) || throw(ArgumentError("The zero eigenvalue must be semisimple."))
    dual = H \ W'
    F = lu([L V; dual zeros(T,k,k)];check=false)
    issuccess(F) || throw(ArgumentError("The supplied kernel is incomplete."))
    complement(f) = (F \ vcat(-f,zeros(T,k)))[1:n]
    fp = evaluate_param_jacobian(sys,x,p,j)
    norm(dual*fp)<=tol*(1+norm(fp)) || throw(ArgumentError("A primary branch tangent is required."))
    tangent = complement(fp)
    B(a,b) = multilinear_B(sys,x,p,a,b)
    phi = [V[:,i] for i in 1:k]
    q,m,c,w = zeros(T,k,k,k),zeros(T,k,k),zeros(T,k,k,k,k),zeros(T,n,k,k)
    for a in 1:k
        m[:,a] = dual*(mixed_df_du_dalpha(sys,x,p,phi[a],j)+B(phi[a],tangent))
        for b in 1:a
            f = B(phi[a],phi[b])
            q[:,b,a] = q[:,a,b] = dual*f
            w[:,b,a] = w[:,a,b] = complement(f)
        end
    end
    for a in 1:k, b in 1:a, l in 1:b
        f = multilinear_C(sys,x,p,phi[a],phi[b],phi[l]) +
            B(phi[a],w[:,b,l]) + B(phi[b],w[:,a,l]) + B(phi[l],w[:,a,b])
        g = dual*f
        for (i1,i2,i3) in ((a,b,l),(a,l,b),(b,a,l),(b,l,a),(l,a,b),(l,b,a))
            c[:,i1,i2,i3] = g
        end
    end
    return (; q,m,c,w,kernel=V,adjoint=Matrix(dual'),tangent)
end

# The small univariate polynomials below are in increasing power order.
# Isolate real roots between consecutive derivative roots, including tangencies.
function _sp_real_roots(c::Vector{T}) where T
    scale = maximum(abs,c)
    iszero(scale) && return T[]
    c = c/scale
    while length(c)>1 && abs(last(c))<=64eps(T)
        pop!(c)
    end
    length(c)==1 && return T[]
    length(c)==2 && return T[-c[1]/c[2]]
    bound = 1+maximum(abs,c[1:end-1])/abs(c[end])
    crit = _sp_real_roots([j*c[j+1] for j in 1:length(c)-1])
    grid = vcat(-bound,filter(t->abs(t)<bound,crit),bound)
    f(y) = evalpoly(y,c)
    small(y) = abs(f(y)) <= 256eps(T)*evalpoly(abs(y),abs.(c))
    roots = filter(small,grid)
    for (a,b) in zip(grid,grid[2:end])
        (small(a) || small(b) || sign(f(a))==sign(f(b))) && continue
        for _ in 1:512
            h = (a+b)/2
            if a==h || b==h || iszero(f(h))
                a=b=h
                break
            end
            if sign(f(h))==sign(f(a))
                a=h
            else
                b=h
            end
        end
        push!(roots,(a+b)/2)
    end
    return sort!(roots)
end

function _pde_bilinear(B,a,b)
    T = eltype(B)
    y = zeros(T,size(B,1))
    for j in eachindex(a),l in eachindex(b)
        @views y .+= (a[j]*b[l]).*B[:,j,l]
    end
    return y
end
function _pde_cubic(C,a)
    y = zero(a)
    for i in eachindex(a),j in eachindex(a),l in eachindex(a)
        @views y .+= (a[i]*a[j]*a[l]).*C[:,i,j,l]
    end
    return y
end

function _pde_binary_rays(t,tol)
    # Eliminate the parameter slope from the two equations by a determinant.
    T = eltype(t.m)
    quadratic = norm(t.q)>tol
    order = quadratic ? 2 : 3
    tensor = quadratic ? t.q : t.c
    poly = zeros(T,order+2)
    for I in CartesianIndices(tensor)
        i,idx... = Tuple(I)
        q = 1+count(==(2),idx)
        for l in 1:2
            poly[q+l-1] += (i==1 ? 1 : -1)*tensor[I]*t.m[3-i,l]
        end
    end
    maximum(abs,poly)<=tol && return Vector{T}[]
    return [T[1,z] for z in _sp_real_roots(poly)]
end

# On the unit sphere the unknowns are the k amplitudes and the parameter
# slope. Homogeneity gives f(a) = Df(a)*a/order and avoids a second
# contraction. Test the projected equations again before accepting a ray.
function _pde_mixed_ray(t,a,quadratic,tol)
    T = eltype(a)
    k = length(a)
    degree = quadratic ? 2 : 3
    a = a/norm(a)
    slope = zero(T)
    for i in 1:24
        D = if quadratic
            reshape(reshape(t.q,k*k,k)*a,k,k)
        else
            reshape(reshape(t.c,k*k,k*k)*vec(a*a'),k,k)/2
        end
        v = t.m*a
        iszero(v) && return nothing
        f = D*a/degree
        i==1 && (slope = -dot(v,f)/dot(v,v))
        b = vcat(f+slope*v,(dot(a,a)-1)/2)
        all(isfinite,b) || return nothing
        J = [D+slope*t.m v; a' zero(T)]
        if norm(b) <= tol
            # A continuum can have infinitely many solutions in one orbit.
            # Only retain isolated directions from this extra search.
            isempty(generic_nullspace(J;atol=tol)) || return nothing
            return a/norm(a)
        end
        F = lu(J;check=false)
        issuccess(F) || return nothing
        step = F \ b
        a -= step[1:k]
        slope -= step[end]
    end
    return nothing
end

function _pde_mixed_rays!(candidates,t,tol)
    T = eltype(t.m)
    k = size(t.m,1)
    quadratic = norm(t.q)>tol
    # Weight the initial amplitudes by the single-mode solutions. This
    # recovers every support and sign pattern in a decoupled cubic system.
    weights = ones(T,k)
    for j in 1:k
        m = norm(t.m[:,j])
        f = quadratic ? norm(t.q[:,j,j])/2 : norm(t.c[:,j,j,j])/6
        if min(m,f)>tol
            weights[j] = quadratic ? m/f : sqrt(m/f)
        end
    end
    function search(a)
        v = _pde_mixed_ray(t,weights.*a,quadratic,tol/16)
        isnothing(v) || push!(candidates,(:mixed,v))
    end
    if k<=6
        for I in CartesianIndices(ntuple(_ -> -1:1,k))
            a = collect(Tuple(I))
            j = findfirst(!iszero,a)
            (isnothing(j) || a[j]<0) && continue
            search(a)
        end
    else
        # Bound the number of starts for large multiplicities.
        for i in 1:k, j in 1:i, s in (-1,1)
            a = zeros(T,k)
            a[i],a[j] = one(T),T(s)
            search(a)
        end
        search(ones(T,k))
    end
end

function _pde_rays(sys,t)
    V = t.kernel
    T = eltype(V)
    k = size(V,2)
    tol = 1024eps(T)*max(1,norm(t.q),norm(t.c),norm(t.m))
    candidates = Tuple{Symbol,Vector{T}}[]
    md = sys.metadata
    if sys.rhs isa _SHField
        # Use physical cosine amplitudes, even when a rotated basis was supplied.
        U = get(md,:dimension,0)==1 ? md[:even] : nothing
        if !isnothing(U)
            for (label,M) in ((:even,U),(:odd,md[:odd])), j in axes(M,2)
                v = M[:,j]
                a = V\v
                norm(V*a-v) <= sqrt(tol)*norm(v) && push!(candidates,(label,a))
            end
        else
            cols = Vector{T}[]
            nx,ny = md[:nx],md[:ny]
            for (i,j) in md[:indices]
                (i==0 && j==0) && continue
                d = [cospi(2*(T(a*i)/nx+T(b*j)/ny)) for (a,b) in md[:indices]]
                norm(V*(V\d)-d)<=sqrt(tol)*norm(d) || continue
                any(x->norm(x-d)<sqrt(tol),cols) || push!(cols,d)
            end
            for (i,d) in enumerate(cols)
                push!(candidates,(Symbol(:roll_,i),V\d))
            end
            if length(cols)==2
                push!(candidates,(:squares,V\sum(cols)))
                push!(candidates,(:squares_shifted,V\(cols[1]-cols[2])))
            elseif length(cols)==3 && sys.group.kind==:D6
                push!(candidates,(:hexagons,V\sum(cols)))
                if norm(t.q)<=tol
                    for i in 1:3, j in 1:i-1
                        push!(candidates,(Symbol(:rhomb_,i,:_,j),V\(cols[i]+cols[j])))
                    end
                end
            end
        end
    end
    if isempty(candidates)
        for sg in _pde_isotropy(sys,V,256eps(T)*sys.state_dim)
            sg.axial && push!(candidates,(sg.name,V\sg.fixed_basis[:,1]))
        end
        for i in 1:k
            push!(candidates,(Symbol(:mode_,i),Matrix{T}(I,k,k)[:,i]))
        end
        if k==2
            for a in _pde_binary_rays(t,tol)
                push!(candidates,(:mixed,a/norm(a)))
            end
        elseif k>2
            _pde_mixed_rays!(candidates,t,tol)
        end
    end
    rays = NamedTuple[]
    for (name,a) in candidates
        norm(a)>tol || continue
        d = V*a
        any(r -> abs(dot(r.direction,d)) >= (1-128eps(T))*norm(d)*norm(r.direction),rays) && continue
        m = t.m*a
        norm(m)>tol || continue
        q = _pde_bilinear(t.q,a,a)/2
        c = _pde_cubic(t.c,a)/6
        trans = norm(q)>tol*norm(a)^2
        f = trans ? q : c
        slope = -dot(m,f)/dot(m,m)
        residual = norm(f+slope*m)
        residual <= tol*(1+norm(f)) && norm(f)>tol || continue
        kind = trans ? :transcritical : :pitchfork
        push!(rays,(; name,amplitudes=a,direction=d,slope,kind,residual))
    end
    return rays
end

"""
    algebraic_bifurcation_equations(sys, u, params, param_index = 1; kernel = nothing)

Return the projected Taylor coefficients and emerging directions for a
semisimple zero eigenvalue. The reduced equation begins with
`δ m a + q[a,a]/2 + c[a,a,a]/6`. The complementary correction is
`w[a,a]/2`. Differentiating equations (6.5)–(6.6) of
[Govaerts (2000)](@cite:Govaerts2000) yields all three permutations of the
quadratic feedback. The two-dimensional solver eliminates the parameter
slope. Higher-dimensional kernels use axial representatives and the
roll, square and hexagon families of [Lloyd et al. (2008)](@cite:Lloyd2008),
Section 2.2. For other systems a Newton search on the unit sphere also
seeks isolated mixed directions. It starts from all signed supports up to
dimension six and from individual modes, pairs and the diagonal above six.
Each ray represents a line up to sign. The search cannot certify that it
has found every direction in an arbitrary coupled system. Higher-order
degeneracies require additional terms.

```jldoctest
julia> using WaveBifurcations

julia> s = EquivariantPDESystem((x,p)->p[1]*x-x.^3,z2_group(1);state_dim=1);

julia> algebraic_bifurcation_equations(s,[0.],[0.]).c[1,1,1,1]
-6.0
```
"""
function algebraic_bifurcation_equations(sys::EquivariantPDESystem,u,params,param_index=1;
                                          kernel=nothing)
    T = _promote_float_type(u,params)
    x,p = _as_float_vec(T,u),_as_float_vec(T,params)
    t = _pde_tensors(sys,x,p,param_index,kernel)
    return (; t...,rays=_pde_rays(sys,t))
end

"""
    switch_equivariant_branch(sys, u, params, param_index = 1; eps_amp = 0.05, kernel = nothing)

Lift both sides of each reduced branch using the primary tangent and
the quadratic complement. A pitchfork changes the parameter by
`amplitude_coefficient * eps_amp²`, a transcritical branch by
`param_direction * eps_amp`. The two signs of the hexagonal pattern are
labelled `:Hplus` and `:Hminus` following [Lloyd et al. (2008)](@cite:Lloyd2008),
equations (2.6)–(2.7). These local predictors require correction away
from onset, as in [Uecker et al. (2014)](@cite:Uecker2014), Section 2.1.

```jldoctest
julia> using WaveBifurcations

julia> s = EquivariantPDESystem((x,p)->p[1]*x-x.^3,z2_group(1);state_dim=1);

julia> length(switch_equivariant_branch(s,[0.],[0.]))
2
```
"""
function switch_equivariant_branch(sys::EquivariantPDESystem,u,params,param_index=1;
                                     eps_amp=0.05,kernel=nothing)
    t = algebraic_bifurcation_equations(sys,u,params,param_index;kernel)
    T = eltype(t.m)
    a = _check_pos_real(T,"eps_amp",eps_amp)
    seeds = EquivariantBranchSeed{T}[]
    tol = 256eps(T)*sys.state_dim
    spaces = _pde_isotropy(sys,t.kernel,tol)
    sort!(spaces;by=sg->size(sg.fixed_basis,2))
    for ray in t.rays, sign in (1,-1)
        name = ray.name == :hexagons ? (sign==1 ? :Hplus : :Hminus) : ray.name
        d = sign*ray.direction
        slope = ray.kind==:pitchfork ? zero(T) : sign*ray.slope
        δ = ray.kind==:pitchfork ? a^2*ray.slope : a*slope
        p = _as_float_vec(T,params)
        p[param_index] += δ
        w = _pde_bilinear(t.w,ray.amplitudes,ray.amplitudes)
        y = T.(u) + a*d + δ*t.tangent + (a^2/2)*w
        # The pointwise stabilizer fixes the smallest space containing d.
        # In a reducible representation even an isolated ray may be nonaxial.
        i = findfirst(spaces) do space
            X = space.fixed_basis
            !isempty(X) && norm(X*(X\d)-d)<=tol*norm(d)
        end
        fixed = spaces[i]
        sg = IsotropySubgroup(name,sys.group.kind,fixed.fixed_basis,fixed.axial,fixed.description)
        push!(seeds,EquivariantBranchSeed(sg,y,p,Int(param_index),d,slope,ray.kind,ray.slope))
    end
    return seeds
end

# Compare a continued rung with independently located pitchforks after
# translating the second solution into the same carrier phase section.
function _snake_translate(sys,u,θ)
    E,O = sys.metadata[:even],sys.metadata[:odd]
    a,b = 2*(E'*u)/length(u),2*(O'*u)/length(u)
    c = cos.(θ.*collect(eachindex(b)))
    s = sin.(θ.*collect(eachindex(b)))
    return E*vcat(a[1],a[2:end].*c+b.*s) + O*(b.*c-a[2:end].*s)
end

function _snake_match(sys,event,targets)
    T = eltype(event.state)
    br = event.rung
    best = nothing
    if !isnothing(br)
        carrier = round(Int,sys.metadata[:L]/(2*T(π)))
        shift = T(π)/(carrier*(sys.rhs.cq ? 2 : 1))
        scale = sqrt(T(length(event.state))/2)
        for other in targets
            other.branch==event.branch && continue
            for angle in (-shift,shift)
                y = _snake_translate(sys,other.state,angle)
                if sys.rhs.cq && dot(y,event.state)<0
                    y = -y
                end
                # A true connection crosses the transverse plane through the
                # second pitchfork. Require the chord error to be small as well.
                for i in 2:length(br)
                    u,v = br[i-1].state,br[i].state
                    Δ = v-u
                    τ = dot(y-u,Δ)/dot(Δ,Δ)
                    0<=τ<=1 || continue
                    δ = norm(Δ)/scale
                    distance = hypot(norm(u+τ*Δ-y)/scale,
                        (1-τ)*br[i-1].parameter+τ*br[i].parameter-other.parameter)
                    if distance < δ/5 && (isnothing(best) || i < best.index ||
                            (i==best.index && distance<best.distance))
                        best = (; index=i,distance,state=y,parameter=other.parameter,
                            branch=other.branch,residual=other.residual,angle)
                    end
                end
            end
        end
    end
    return merge(event,(; connected=!isnothing(best),endpoint=best))
end
