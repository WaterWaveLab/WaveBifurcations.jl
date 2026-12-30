# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# The orbit tests use true projected boundary conditions on a half interval.
# A small defect alone would also accept the zero solution.
function _test_spatial_connection(s,guess,p)
    h = HomoclinicProblem((u,a) -> s.rhs(u,[a]); state_dim=s.state_dim,
        equilibrium=zeros(typeof(p),s.state_dim),half_length=guess.period,
        reversibility=ReversibleSymmetry(s.involution))
    return solve_connecting_orbit(h,guess,p;tol=typeof(p)(5)/10^14).segment
end

@testset "Zero chains and a coupled imaginary pair in $T" for T in (Float32,Float64,Double64,BigFloat)
    tol = 256eps(T)
    kdv = kdv_spatial_system(;T)
    @test check_reversibility(kdv,T[1,-2],T[1]).is_reversible
    nf = reversible_02_normal_form(kdv,zeros(T,2),T[0])
    @test nf isa Reversible02NormalForm{T}
    @test nf.kind == :plus
    @test (nf.c1,nf.c2,nf.c3)==(1,-3//2,0)
    @test all(iszero,(nf.phi20,nf.phi11,nf.phi02,nf.phi101))
    @test [nf.eta0 nf.eta1]'*[nf.zeta0 nf.zeta1] ≈ I
    g = reversible_02_solitary_predictor(nf,one(T))
    @test g isa OrbitSegment{T}
    @test !g.converged && g.values[:,1]==T[1,0]
    @test g.values[1,:] ≈ inv.(cosh.(10mesh_base_grid(g.mesh)).^2)
    @test_throws ArgumentError reversible_02_solitary_predictor(nf,-1)
    if T != Float32
        sol = _test_spatial_connection(kdv,g,one(T))
        @test sol.converged && sol.residual_norm < 1e-13
        @test abs(sol.values[1,1]-1) < 2e-6
        @test norm(sol.values[:,end]) < 2e-8
    end

    # Exercise 1.12 of Haragus and Iooss. A velocity square changes the
    # coordinate map but its two contributions to the cubic cancel.
    f(u,p) = [u[2],p[1]*u[1]+3*u[1]^2+4*u[2]^2-2*u[1]^3]
    s = SpatialDynamicsSystem(f,Diagonal(T[1,-1]))
    q = reversible_02_normal_form(s,zeros(T,2),T[0])
    @test q.phi20 ≈ T[2,0] && q.phi11 ≈ T[0,4]
    @test q.c2 ≈ T(3) && q.c3 ≈ T(-2)
    # The eliminated variable satisfies w″−4w = −8u²+μu. Matching the
    # second derivative of 2A² gives both the AB and B² corrections.
    fb(u,p) = [u[2],u[1]*(p[1]+u[1]+u[3]),u[4],4*u[3]-8*u[1]^2+p[1]*u[1]]
    aux = SpatialDynamicsSystem(fb,Diagonal(T[1,-1,1,-1]))
    a = reversible_02_normal_form(aux,zeros(T,4),T[0])
    @test a.phi20 ≈ T[0,0,2,0] && a.phi11 ≈ T[0,0,0,4]
    @test a.phi02 ≈ T[0,0,1,0] && a.phi101 ≈ T[0,0,-1//4,0]
    @test [a.c1,a.c2,a.c3] ≈ T[1,1,2]
    minus = SpatialDynamicsSystem((u,p)->[u[2],p[1]*u[1]-2*u[1]^3],Diagonal(T[-1,1]))
    m = reversible_02_normal_form(minus,zeros(T,2),T[0])
    @test m.kind == :minus && m.c2==0 && m.c3 ≈ -2
    @test minus.involution*m.zeta0 ≈ -m.zeta0
    @test minus.involution*m.zeta1 ≈ m.zeta1
    sm = reversible_02_solitary_predictor(m,1)
    @test sm.values[1,:] ≈ inv.(cosh.(20mesh_base_grid(sm.mesh)))
    drift = SpatialDynamicsSystem((u,p)->[u[2],p[1]*u[1]+u[1]*u[2]-u[1]^3],minus.involution)
    @test_throws ArgumentError reversible_02_solitary_predictor(
        reversible_02_normal_form(drift,zeros(T,2),T[0]),1)
    wrong = SpatialDynamicsSystem((u,p)->u,Diagonal(T[1,-1]))
    @test !check_reversibility(wrong,T[1,2],T[0]).is_reversible
    @test_throws ArgumentError reversible_02_normal_form(wrong,zeros(T,2),T[0])

    function coupled(u,p)
        ω = 2+p[1]+2*u[1]
        return [u[2],p[1]*u[1]-3*u[1]^2/2+4*(u[3]^2+u[4]^2),ω*u[4],-ω*u[3]]
    end
    h = SpatialDynamicsSystem(coupled,Diagonal(T[1,-1,1,-1]))
    nh = reversible_02_hopf_normal_form(h,zeros(T,4),T[0])
    @test nh isa Reversible02HopfNormalForm{T}
    @test nh.k0 ≈ 2
    @test [nh.c1,nh.c2,nh.c3,nh.d1,nh.d2] ≈ T[1,-3//2,16,1,2] atol=tol
    @test h.involution*nh.xi0 ≈ conj(nh.xi0)
    water = water_wave_reversible_system(;T)
    L = evaluate_state_jacobian(water,zeros(T,4),T[1,1//3])
    @test norm(L^4) <= tol && norm(L^3)>T(1)/2
    @test_throws ArgumentError hamiltonian_hopf_normal_form(water,zeros(T,4),T[1,1//3])
    gravity = reversible_02_normal_form(water,zeros(T,4),T[1,2//5])
    @test gravity.kind==:plus && gravity.c1≈-30 && gravity.c2≈T(45)/2
    @test reversible_02_hopf_normal_form(water,zeros(T,4),T[1,3//10]).k0 ≈ sqrt(T(3)/2)
end

@testset "The oscillatory collision in $T" for T in (Float32,Float64,Double64,BigFloat)
    s = kawahara_spatial_system(;T)
    x,p = zeros(T,4),T[2]
    @test check_reversibility(s,T[1,2,3,4],p).is_reversible
    @test_throws ArgumentError hamiltonian_hopf_normal_form(s,x,T[-2])
    @test_throws ArgumentError hamiltonian_hopf_normal_form(s,x,T[-2];k0=1)
    nf = hamiltonian_hopf_normal_form(s,x,p)
    @test nf isa HamiltonianHopfNormalForm{T} && nf.focusing && nf.k0 ≈ 1
    L = evaluate_state_jacobian(s,x,p)
    Z,H = [nf.zeta0 nf.zeta1],[nf.eta0 nf.eta1]
    @test Z[:,1] ≈ Complex{T}[1,im,-1,-im]
    @test Z[:,2] ≈ Complex{T}[0,1,2im,-3]
    @test H'*Z ≈ I
    @test norm(H'*conj(Z)) < 512eps(T)
    @test s.involution*Z ≈ conj(Z)*Diagonal(T[1,-1])
    @test L*Z ≈ Z*Complex{T}[im 1;0 im]
    @test L'*H ≈ H*Complex{T}[-im 0;1 -im]
    # The two linear shifts follow from the characteristic polynomial.
    # The cubic coefficients follow independently from equations (22b,c)
    # of Burke and Knobloch with critical wavenumber one.
    @test [nf.q1,nf.p1] ≈ T[-1//4,1//8] atol=256eps(T) rtol=0
    @test [nf.q2,nf.q3,nf.p2,nf.p3] ≈ T[-19//18,-41//108,-187//216,-8//9] atol=512eps(T) rtol=0
    # Scaling x by two takes the linear operator to (∂²+4)².
    h2 = hamiltonian_hopf_normal_form(kawahara_spatial_system(;T,mu=15),x,T[8])
    @test h2.k0 ≈ 2 && h2.q1 ≈ -T(1)/4 && h2.p1 ≈ T(1)/16
    @test h2.q2 ≈ -T(19)/(18*64)
    g = hamiltonian_hopf_envelope_predictor(nf,-T(1)/5)
    @test g isa OrbitSegment{T} && !g.converged
    @test g.values[1,1] ≈ 2sqrt(-2*nf.q1*(-T(1)/5)/nf.q2)
    @test norm(g.values[[2,4],1]) <= 512eps(T)
    @test hamiltonian_hopf_envelope_predictor(nf,-T(1)/5;phase=π).values ≈ -g.values
    @test_throws ArgumentError hamiltonian_hopf_envelope_predictor(nf,T(1)/5)
    if T != Float32
        sol = _test_spatial_connection(s,g,T(9)/5)
        @test sol.converged && sol.residual_norm < 1e-13
        @test T(6)/10 < sol.values[1,1] < T(7)/10
        @test norm(sol.values[:,end]) < T(4)/1000
    end
    for ν in (zero(T),T(4)/5,one(T),sqrt(T(27)/38))
        h = hamiltonian_hopf_normal_form(s,x,T[2,0,ν,1];param_index=2,k0=1)
        @test h.q1 ≈ T(1)/4 && h.p1 ≈ T(1)/8
        @test h.q2 ≈ T(3)/4-19ν^2/18 atol=512eps(T) rtol=0
        @test h.q3 ≈ T(3)/8-41ν^2/108 atol=512eps(T) rtol=0
        @test h.p2 ≈ T(9)/16-187ν^2/216 atol=512eps(T) rtol=0
        @test h.p3 ≈ -8ν^2/9 atol=512eps(T) rtol=0
        if abs(h.q2)>512eps(T)
            @test h.focusing == (ν^2>T(27)/38)
            if !h.focusing
                @test_throws ArgumentError hamiltonian_hopf_envelope_predictor(h,T(1)/5)
            end
        end
    end
end

@testset "Wilton resonances and the two speed corrections in $T" for T in (Float32,Float64,Double64,BigFloat)
    @test wilton_critical_bond(2;kd=T(Inf))==T(1)/2
    @test wilton_critical_bond(3;kd=T(Inf))==T(1)/3
    for h in (T(1)/100000,T(1)/3,T(1),T(120)), m in (2,3,5)
        τ = wilton_critical_bond(m;kd=h)
        @test τ>0 && isapprox((1+τ)*tanh(h),(1+m^2*τ)*tanh(m*h)/m;rtol=100eps(T))
        m==2 && @test τ ≈ tanh(h)^2/(3-tanh(h)^2)
    end
    @test wilton_critical_bond(3;kd=T(120)) ≈ T(1)/3
    a = T(1)/20
    w = wilton_ripple_normal_form(;T,eps_amp=a)
    @test w isa WiltonRippleNormalForm{T} && w.resonance==(1,2)
    @test w.phase_speed ≈ sqrt(T(3)/2)
    @test w.alpha ≈ w.phase_speed/2 && w.beta ≈ w.phase_speed/8
    @test Set(b.kind for b in w.branches)==Set((:elevation,:dimpled))
    for (b,sign) in zip(w.branches,(-1,1))
        @test b.a2 ≈ sign*a/2 && b.a1==a
        @test b.speed_correction ≈ sign*w.phase_speed*a/4
        @test b.phase_speed ≈ w.phase_speed+b.speed_correction
    end
    for m in 2:4
        v = wilton_ripple_normal_form(;m,T,kd=T(1))
        @test v.alpha/v.beta ≈ m^2*tanh(one(T))/tanh(T(m))
        @test !isempty(v.branches)
        @test v.phase_speed^2 ≈ (1+v.bond_critical)*tanh(one(T))
    end
    @test length(wilton_ripple_normal_form(;T,m=3).branches)==3
    @test_throws ArgumentError wilton_critical_bond(1)
    @test_throws ArgumentError wilton_critical_bond(3;kd=0)
end

@testset "A projected resonance with nonresonant feedback" begin
    s = BifurcationSystem((u,p)->[p[1]*u[1]-u[1]*u[2]+u[3]*u[1],
        p[1]*u[2]-u[1]^2/4, u[3]-2*u[1]^2];state_dim=3)
    w = wilton_ripple_normal_form(s,zeros(3),[0.];kernel=[1. 0.;0. 1.;0. 0.])
    @test w.alpha ≈ 1 && w.beta ≈ 1/4
    @test w.gamma1 ≈ -2
    @test [b.ratio for b in w.branches] ≈ [-0.5,0.5]
    f = BifurcationSystem((u,p)->[p[1]*u[1]-u[1]^3*u[2],p[1]*u[2]-2*u[1]^4];state_dim=2)
    h = wilton_ripple_normal_form(f,zeros(2),[0.];m=4)
    @test h.alpha ≈ 1 && h.beta ≈ 2
    # The full rotation action uses both phases of the two harmonics.
    function interaction(u,p)
        x,y,v,z = u
        return p[1]*u-[x*v+y*z,x*z-y*v,(x^2-y^2)/4,x*y/2]
    end
    both = BifurcationSystem(interaction;state_dim=4)
    full = wilton_ripple_normal_form(both,zeros(4),[0.])
    @test full.alpha ≈ w.alpha && full.beta ≈ w.beta
    @test [b.ratio for b in full.branches] ≈ [-0.5,0.5]
    @test_throws ArgumentError wilton_ripple_normal_form(both,zeros(4),[0.];
        kernel=Matrix{Float64}(I,4,4)[:,[1,3,2,4]])
end

@testset "Group actions and symmetry-breaking directions" begin
    z = z2_group(2)
    @test z.order == 2 && last(first(z.generators))([1.,2.]) == [-1.,-2.]
    @test_throws ArgumentError d6_hex_group(6,7)
    @test_throws ArgumentError d4_square_group(7,6)
    @test_throws ArgumentError o2_group(5; grid=:open)
    # The fourth derivative makes the largest symbol about a million.
    # The critical space still consists of exactly the two first harmonics.
    stiff = swift_hohenberg_1d_system(65;L=2π,T=Float32)
    spaces = kernel_isotropy_subgroups(stiff,zeros(Float32,65),Float32[0,2])
    @test size(first(spaces).fixed_basis,2)==2
    @test count(g->g.axial,spaces)==130
    for (group,m) in ((d4_square_group(7,7),4),(d6_hex_group(7,7),6))
        r,s = last.(group.generators)
        u = collect(1:49)
        @test s(s(u))==u && r(s(r(s(u))))==u
        @test all(reduce(∘,fill(r,k))(u) != u for k in 1:m-1)
        @test reduce(∘,fill(r,m))(u)==u
    end
    dn = dn_group(4,[0 -1;1 0],[1 0;0 -1])
    F = EquivariantPDESystem((x,p)->p[1]*x-x.^3,dn;state_dim=2)
    iso = kernel_isotropy_subgroups(F,zeros(2),[0.])
    @test count(sg->sg.axial,iso)==4
    @test all(sg.axial==(size(sg.fixed_basis,2)==1) for sg in iso)
    rays = algebraic_bifurcation_equations(F,zeros(2),[0.]).rays
    @test length(rays)==4 && all(r->r.residual < 1e-13,rays)
    @test sort([r.slope for r in rays]) ≈ [0.5,0.5,1.,1.]
    @test check_equivariance(F,[0.3,-0.7],[0.1]).is_equivariant
    bad = EquivariantPDESystem((x,p)->x.^2,z2_group(2);state_dim=2)
    @test !check_equivariance(bad,[0.3,0.8],[0.]).is_equivariant
    @test_throws ArgumentError switch_equivariant_branch(F,zeros(2),[0.1])
    @test_throws ArgumentError switch_equivariant_branch(F,zeros(2),[0.];eps_amp=-1)

    # The trivial group of directions of an odd problem need not consist
    # only of coordinate axes. Here the mixed rays have slopes ±sqrt(2).
    H = EquivariantPDESystem((x,p)->[p[1]*x[1]-2*x[1]^3,p[1]*x[2]-x[2]^3],z;state_dim=2)
    mixed = algebraic_bifurcation_equations(H,zeros(2),[0.]).rays
    @test length(mixed)==4
    @test count(r->abs(r.direction[2])≈sqrt(2)*abs(r.direction[1]),mixed)==2

    # Each of the three modes is zero, positive or negative. Removing the
    # origin leaves 26 directed solutions, with no axial sign stabilizer.
    D = EquivariantPDESystem((x,p)->p[1]*x-[1,2,3].*x.^3,z2_group(3);state_dim=3)
    ss = switch_equivariant_branch(D,zeros(3),[0.])
    @test length(ss)==26
    @test all(r->!r.subgroup.axial && size(r.subgroup.fixed_basis,2)==3,ss)
    @test all(r->norm(D.rhs(r.u0,r.params))<1e-14,ss)
    @test length(Set(Tuple(sign.(r.direction)) for r in ss))==26
end

@testset "Projected jets and phase selection in $T" for T in (Float32,Float64,Double64,BigFloat)
    P = EquivariantPDESystem((u,p)->p[1]*u-u.^3,z2_group(1);state_dim=1)
    t = algebraic_bifurcation_equations(P,T[0],T[0])
    @test t.m[1,1]≈1 && t.q[1,1,1]==0 && t.c[1,1,1,1]≈-6
    ss = switch_equivariant_branch(P,T[0],T[0];eps_amp=T(1)/8)
    @test length(ss)==2 && all(y->y isa EquivariantBranchSeed{T},ss)
    @test ss[1].u0 ≈ -ss[2].u0
    @test all(y->y.params[1]≈T(1)/64 && iszero(P.rhs(y.u0,y.params)),ss)

    # The nonnormal state Jacobian and the moving primary branch exercise
    # the left projection and the correction to F_{uα}.
    G = EquivariantPDESystem((u,p)->[u[1]*(u[2]+p[1]),p[1]+u[1]^2-u[2]],
                          z2_group(Diagonal(T[-1,1]));state_dim=2)
    g = algebraic_bifurcation_equations(G,zeros(T,2),T[0];kernel=T[1,0])
    @test g.tangent ≈ T[0,1] && g.w[:,1,1] ≈ T[0,2]
    @test g.c[1,1,1,1]≈6 && g.m[1,1]≈2
    @test only(g.rays).slope ≈ -T(1)/2

    # In the physical cosine convention the cubic projection is 3b₃/4.
    # The quintic first affects the parameter at fourth amplitude order.
    s = swift_hohenberg_1d_system(17;T,L=2*T(π))
    x,p = zeros(T,17),T[0,2]
    @test check_equivariance(s,T.(1:17),p).is_equivariant
    V = hcat(cos.(s.metadata[:x]),sin.(s.metadata[:x]))
    L = evaluate_state_jacobian(s,x,p)
    @test norm(L*V,Inf) < 100000eps(T)
    a = algebraic_bifurcation_equations(s,x,p)
    @test size(a.m)==(2,2) && a.m≈I
    @test Set(r.name for r in a.rays)==Set((:even,:odd))
    @test all(r->isapprox(r.slope,-T(3)/2;atol=1024eps(T)),a.rays)
    @test all(r->r.kind==:pitchfork,a.rays)
    P2 = swift_hohenberg_1d_system(17;T,L=2*T(π),model=:quadratic_cubic)
    q = algebraic_bifurcation_equations(P2,x,T[0,1])
    @test all(r->isapprox(r.slope,-T(11)/36;atol=50000eps(T)),q.rays)
end

@testset "Planar rolls, squares and resonant hexagons in $T" for T in (Float32,Float64,Double64,BigFloat)
    for (group,nk) in ((:D4,4),(:D6,6))
        L = 4*T(π)
        s = swift_hohenberg_2d_system(9,9;T,Lx=L,Ly=group==:D4 ? L : L/sqrt(T(3)))
        x,p = zeros(T,81),T[0,1]
        @test s.group.kind == group
        @test check_equivariance(s,cos.(T.(1:81)),p).is_equivariant
        a = algebraic_bifurcation_equations(s,x,p)
        @test size(a.m)==(nk,nk)
        @test a.adjoint'*a.kernel ≈ I
        @test a.c ≈ permutedims(a.c,(1,3,4,2))
        @test count(r->startswith(string(r.name),"roll_"),a.rays)==nk÷2
        @test all(r->r.residual < 2048eps(T),a.rays)
        @test first(a.rays).slope ≈ -T(11)/36 atol=16384eps(T) rtol=0
        seeds = switch_equivariant_branch(s,x,p;eps_amp=T(1)/100)
        @test all(y->norm(s.rhs(y.u0,y.params),Inf)<T(2)/100000,seeds)
        if group==:D4
            @test any(y->y.subgroup.name==:squares,seeds)
            @test all(y->y.subgroup.axial==(y.subgroup.name==:squares),seeds)
            @test all(y->y.bifurcation_type==:pitchfork,seeds)
            @test only(filter(r->r.name==:squares,a.rays)).slope ≈ -T(65)/36 atol=16384eps(T) rtol=0
        else
            h = filter(y->y.bifurcation_type==:transcritical,seeds)
            @test Set(y.subgroup.name for y in h)==Set((:Hplus,:Hminus))
            @test all(y->y.subgroup.axial,h)
            @test h[1].params[1] ≈ -T(1)/100 && h[2].params[1] ≈ T(1)/100
            @test h[1].direction ≈ -h[2].direction
            odd = algebraic_bifurcation_equations(s,x,T[0,0])
            @test length(odd.rays)==7 && all(r->r.kind==:pitchfork,odd.rays)
            @test sort([r.slope for r in odd.rays]) ≈ T[3,3,3,9,9,9,15]/4
        end
    end
end

@testset "Localized patterns, turning points and asymmetric connections" begin
    s = swift_hohenberg_1d_system(121)
    b = continue_snaking_1d(s,[-0.2,2.];max_steps=33,rung_steps=12)
    @test b isa SnakingBranchResult{Float64}
    @test keys(b.branches)==Set((:L0,:Lpi))
    reflect = last(s.group.generators[2])
    for (name,sign) in ((:L0,1),(:Lpi,-1))
        br = b.branches[name]
        @test length(br)==34 && length(b.folds[name])>=3
        @test all(q->q.converged && q.kind===:LP,b.folds[name])
        @test all(pt->norm(pt.state-sign*reflect(pt.state))<1e-9,br)
        @test all(pt->norm(s.rhs(pt.state,[pt.parameter,2.]),Inf)<1e-8,br)
        @test norm(br[end].state)>1.5norm(br[1].state)>1
    end
    turns = [q.point.parameter for f in values(b.folds) for q in f]
    @test b.snaking_window == extrema(turns)
    @test -0.73 < minimum(turns) < -0.69 && -0.64 < maximum(turns) < -0.60
    @test count(q->q.switched,b.rung_bifurcations)>=4
    @test count(q->q.connected,b.rung_bifurcations)>=2
    for q in b.rung_bifurcations
        @test q.residual<1e-9
        q.switched || continue
        @test all(pt->norm(s.rhs(pt.state,[pt.parameter,2.]),Inf)<1e-8,q.rung)
        u = q.rung[1].state
        @test min(norm(u-reflect(u)),norm(u+reflect(u)))>1e-3
        q.connected || continue
        @test q.endpoint.branch != q.branch && q.endpoint.distance < 0.01
        @test norm(s.rhs(q.endpoint.state,[q.endpoint.parameter,2.]),Inf) < 1e-8
    end
    short = continue_snaking_1d(s,[-0.2,2.];branch_kinds=(:L0,),max_steps=2,detect_rungs=false)
    @test all(isnan,short.snaking_window) && isempty(short.rung_bifurcations)
    @test_throws ArgumentError continue_snaking_1d(s,[1.,2.])

    # Repeat on a coarser grid in single precision. Compare observed
    # extrema rather than numbers of crossings at an arclength cutoff.
    s32 = swift_hohenberg_1d_system(101;T=Float32)
    low = continue_snaking_1d(s32,Float32[-0.2,2];max_steps=33,rung_steps=12)
    @test low isa SnakingBranchResult{Float32}
    @test all(v->length(v)>=3,values(low.folds))
    @test maximum(abs.(low.snaking_window .- b.snaking_window)) < 2e-4
    @test count(q->q.connected,low.rung_bifurcations)>=2
    function expected_flags(pt,br)
        policy = br.method.precision_policy
        verdict = WaveBifurcations.WaterWaveBase.assess_precision(Float32,policy;
            condition_number=max(1f0,pt.condition_estimate))
        return policy.mode==:warn && pt.precision_verdict.reasons==verdict.reasons
    end
    @test all(expected_flags(pt,q.rung) for q in low.rung_bifurcations if q.switched for pt in q.rung)
end
