# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Analytical benchmarks for the conventions of Kuznetsov (2023), Sections
# 5.4.2, 5.6.3 and 9.9. All comparison values are obtained from the scalar
# or polar equations, independently of the projection algorithms.

function _cm_rotation(x,p)
    a,b = x
    r2 = a*a+b*b
    s = 1+p[1]+p[3]*r2+p[4]*r2^2
    t = p[5]*r2
    v,w = s*a-t*b,s*b+t*a
    return [cos(p[2])*v-sin(p[2])*w,sin(p[2])*v+cos(p[2])*w]
end

function _cm_sheared_rotation(x,p)
    # Conjugacy by (x,y) ↦ (x,y+x²) leaves the first nonzero radial
    # coefficient unchanged but excites the quadratic homological terms.
    a,b = _cm_rotation([x[1],x[2]+x[1]^2],p)
    return [a,b-a^2]
end

function _cm_quarter(x,p)
    a,b = x
    r = a*a+b*b
    # The complex map is i(z + p₁ z²z̄ + p₂ z̄³).
    return [-b-p[1]*r*b+p[2]*(3a*a*b-b^3),a+p[1]*r*a+p[2]*(a^3-3a*b*b)]
end

function _cm_third(x,p)
    a,b = x
    return [cos(p[1])*a-sin(p[1])*b+a^2-b^2,sin(p[1])*a+cos(p[1])*b-2a*b]
end

_cm_logistic(x,p) = [p[1]*x[1]*(1-x[1])]
_cm_henon(x,p) = [p[1]-x[1]^2+p[2]*x[2],x[1]]

@testset "Map iterates, folds, flips and the two-cycle" begin
    g = DiscreteMapSystem(_cm_logistic;state_dim=1)
    f = DiscreteMapSystem((x,p)->[p[1]+x[1]+p[2]*x[1]^2-x[1]^3];state_dim=1,param_dim=2)
    h = DiscreteMapSystem(_cm_henon;state_dim=2,param_dim=2)
    gpd = DiscreteMapSystem((x,p)->[-x[1]+x[1]^2-x[1]^3+p[1]*x[1]^4+5x[1]^5];state_dim=1)
    for T in (Float32,Float64,Double64,BigFloat)
        tol = 512eps(T)
        x,p,e = T[2//3],T[3],ones(T,1)
        @test iterate_map(g,x,p,0)==x
        @test iterate_map(g,x,p) ≈ x atol=tol
        gg = iterated_map_system(g,2)
        # The second iterate at zero is 9x − 36x² + 54x³ − 27x⁴.
        u = zeros(T,1)
        @test evaluate_state_jacobian(gg,u,p)[1] ≈ T(9) atol=tol
        @test multilinear_B(gg,u,p,e,e) ≈ T[-72] atol=tol
        @test multilinear_C(gg,u,p,e,e,e) ≈ T[324] atol=tol
        @test multilinear_D(gg,u,p,e,e,e,e) ≈ T[-648] atol=tol
        @test multilinear_E(gg,u,p,e,e,e,e,e) == u
        prob = map_fixed_point_problem(g,p;iterate=2)
        A,b = evaluate_jacobian(prob,u,p[1])
        @test A[1] == 8 && b == u
        @test evaluate_residual(prob,x,p[1]) ≈ u atol=tol
        @test map_fold_normal_form(g,u,T[1]).a == -1
        fold = map_fold_normal_form(f,u,T[0,0])
        @test !fold.nondegenerate
        @test fold.c_cusp ≈ -one(T) atol=tol
        nf = map_flip_normal_form(g,x,p)
        @test nf isa MapFlipNormalForm{T}
        @test nf.b ≈ T(9) atol=tol
        @test nf.supercritical
        quintic = map_flip_normal_form(gpd,u,T[2])
        @test abs(quintic.b)<tol
        @test quintic.c_gpd ≈ T(9) atol=tol
    end
    pd = locate_map_bifurcation(g,:PD_map,[0.64],[2.95])
    @test pd.converged && pd.params[1] ≈ 3 && pd.x[1] ≈ 2/3
    pair = switch_map_period_doubling(g,pd,0.02)
    @test pair.iterate == 2 && pair.params[1]>3
    @test pair.x_plus[1]-pair.x_minus[1] ≈ 0.04
    @test iterate_map(g,pair.x_plus,pair.params) ≈ pair.x_minus atol=1e-12
    @test iterate_map(g,pair.x_minus,pair.params) ≈ pair.x_plus atol=1e-12
    r = pair.params[1]
    @test pair.x_plus[1] ≈ (r+1+sqrt((r-3)*(r+1)))/(2r) atol=1e-11
    logbranch = continue_branch(map_fixed_point_problem(g,[2.9]),[1-1/2.9],2.9,
                                PALC(step=0.04,max_steps=5))
    hit = only(detect_map_bifurcations(g,logbranch,[2.9]))
    @test hit.kind===:PD_map && hit.converged && hit.normal_form.b ≈ 9
    raw = only(detect_map_bifurcations(g,logbranch,[2.9];refine=false,compute_normal_forms=false))
    @test !raw.converged && isnothing(raw.normal_form)
    # Hénon's map is in reversed state order with β = −b in Example 4.1.
    for b in (-0.3,0.2)
        for (kind,s,r) in ((:LP_map,-1,-1),(:PD_map,1,3))
            x0 = s*(1-b)/2
            a = r*(1-b)^2/4
            hpt = locate_map_bifurcation(h,kind,fill(x0+0.01,2),[a-0.01,b])
            @test hpt.converged
            @test hpt.params ≈ [a,b] atol=1e-12
            @test hpt.x ≈ fill(x0,2) atol=1e-12
        end
    end
    @test_throws ArgumentError iterated_map_system(g,0)
    @test_throws ArgumentError iterate_map(g,[1.],[2.],-1)
    @test_throws ArgumentError switch_map_period_doubling(g,pd,0)
    @test_throws ArgumentError locate_map_bifurcation(g,:bad,[1.],[2.])
end

@testset "Complex map coefficients and strong resonances" begin
    rot = DiscreteMapSystem(_cm_rotation;state_dim=2,param_dim=5)
    shear = DiscreteMapSystem(_cm_sheared_rotation;state_dim=2,param_dim=5)
    r1 = DiscreteMapSystem((x,p)->[x[1]+x[2],x[2]+2x[1]^2-3x[1]*x[2]];state_dim=2)
    r2 = DiscreteMapSystem((x,p)->[-x[1]+x[2],-x[2]+2x[1]^3-3x[1]^2*x[2]];state_dim=2)
    r3 = DiscreteMapSystem(_cm_third;state_dim=2)
    r4 = DiscreteMapSystem(_cm_quarter;state_dim=2,param_dim=2)
    for T in (Float32,Float64,Double64,BigFloat)
        z = zeros(T,2)
        θ = T(7)/10
        tol = 3000eps(T)
        p = T[0,θ,-2,0,0]
        nf = map_neimark_sacker_normal_form(rot,z,p)
        @test nf isa MapNeimarkSackerNormalForm{T}
        @test nf.resonance===:none && nf.supercritical && isnothing(nf.l2_chenciner)
        @test nf.theta ≈ θ atol=tol
        @test dot(nf.p,nf.q) ≈ one(T) atol=tol
        @test dot(nf.q,nf.q) ≈ T(1)/2 atol=tol
        @test nf.c1 ≈ -2cis(θ) atol=tol
        @test nf.d ≈ -T(2) atol=tol
        ch = map_neimark_sacker_normal_form(rot,z,T[0,θ,0,-3,2];compute_chenciner=true)
        @test abs(ch.d)<tol
        # The radial multiplier |1 + 2i r² − 3 r⁴| = 1 − r⁴ + O(r⁸).
        @test ch.l2_chenciner ≈ -one(T) atol=tol
        transformed = map_neimark_sacker_normal_form(shear,z,T[0,θ,0,-3,2];compute_chenciner=true)
        @test abs(transformed.d)<tol
        @test transformed.l2_chenciner ≈ -one(T) atol=tol
        f1 = map_resonance_normal_form(r1,:R1,z,T[0])
        @test f1.coefficients[:a] ≈ T(2) atol=tol
        @test f1.coefficients[:b] ≈ T(-3) atol=tol
        f2 = map_resonance_normal_form(r2,:R2,z,T[0])
        @test f2.coefficients[:c] ≈ T(2) atol=tol
        @test f2.coefficients[:d] ≈ T(-3) atol=tol
        t3 = 2T(π)/3
        f3 = map_resonance_normal_form(r3,:R3,z,T[t3])
        @test abs(f3.coefficients[:b]) ≈ one(T) atol=tol
        @test abs(f3.coefficients[:c])<tol
        @test map_neimark_sacker_normal_form(r3,z,T[t3]).resonance===:R3
        for (a,cls) in ((T(1)/2,:inside),(one(T),:boundary),(T(2),:outside))
            f4 = map_resonance_normal_form(r4,:R4,z,T[a,1])
            @test f4.arnold_A ≈ a atol=tol
            @test f4.classification===cls
            @test abs(f4.coefficients[:b1]) ≈ T(4) atol=tol
        end
    end
    @test_throws ArgumentError map_neimark_sacker_normal_form(r4,zeros(2),[1.,1.];compute_chenciner=true)
    @test_throws ArgumentError map_resonance_normal_form(r4,:R5,zeros(2),[1.,1.])
    p = [0.02,0.7,-1.,0.,0.]
    ns = locate_map_bifurcation(rot,:NS_map,[0.01,0.],p)
    @test ns.converged && abs(ns.params[1])<1e-12
    @test ns.theta ≈ 0.7 && ns.normal_form.d ≈ -1
    saddle = DiscreteMapSystem((x,p)->[2x[1],p[1]*x[2]];state_dim=2)
    b = continue_branch(map_fixed_point_problem(saddle,[0.45]),zeros(2),0.45,PALC(max_steps=2))
    @test isempty(detect_map_bifurcations(saddle,b,[0.45]))
    @test_throws ArgumentError locate_map_bifurcation(saddle,:NS_map,zeros(2),[0.5])
    b = continue_branch(map_fixed_point_problem(rot,p),zeros(2),-0.05,PALC(max_steps=2))
    @test only(detect_map_bifurcations(rot,b,p)).kind===:NS_map
end

@testset "Two-parameter map curves" begin
    h = DiscreteMapSystem(_cm_henon;state_dim=2,param_dim=2)
    m = PALC(step=0.06,max_steps=3)
    for (cont,s,r) in ((continue_map_fold,-1,-1),(continue_map_flip,1,3))
        c = cont(h,fill(0.4s,2),[0.16r,0.2],(1,2);method=m)
        @test length(c.params)==4
        @test all(abs(p[1]-r*(1-p[2])^2/4)<1e-11 for p in c.params)
        @test all(norm(x.-s*(1-p[2])/2)<1e-11 for (x,p) in zip(c.states,c.params))
    end
    g = DiscreteMapSystem((x,p)->[-p[1]*x[1]+p[2]*x[1]^3+x[1]^5];state_dim=1,param_dim=2)
    c = continue_map_flip(g,[0.],[1.,-0.04],(1,2);method=m)
    @test only(c.codim2_points).kind===:GPD_map
    @test only(c.codim2_points).converged
    rot = DiscreteMapSystem(_cm_rotation;state_dim=2,param_dim=5)
    c = continue_map_neimark_sacker(rot,zeros(2),[0.,0.7,-0.04,-1.,0.],(1,3);method=m)
    @test length(c.params)==4
    @test only(c.codim2_points).kind===:CH_map
    @test abs(only(c.codim2_points).params[3])<1e-11
    c = continue_map_neimark_sacker(rot,zeros(2),[0.,1.55,-1.,0.,0.],(1,2);method=m)
    @test only(c.codim2_points).kind===:R4
    @test only(c.codim2_points).params[2] ≈ π/2
    @test all(abs(aux[1]-p[2])<1e-11 for (aux,p) in zip(c.aux,c.params))
    @test_throws ArgumentError continue_map_fold(h,[0.,0.],[0.,0.],(1,1))
end

function _cm_circle(T,n,m,d,p; radius=one(T),speed=one(T),base_nodes=:lobatto)
    mesh = CollocationMesh(n,m;T)
    t = (2T(π))*mesh_base_grid(mesh;base_nodes)
    u = zeros(T,d,length(t))
    u[1,:] = radius*cos.(t)
    u[2,:] = radius*sin.(t)
    return PeriodicOrbit(OrbitSegment(mesh,u,2T(π)/speed,p;base_nodes)),t
end

function _cm_stuart(u,p)
    x,y = u
    h = p[1]-x*x-y*y
    return [h*x-p[2]*y,h*y+p[2]*x]
end

@testset "Time and angle phase responses on the Stuart–Landau cycle" begin
    sys = BifurcationSystem(_cm_stuart;state_dim=2,param_dim=2)
    for (T,n,m,err) in ((Float32,8,6,5e-5),(Float64,12,10,1e-13),
                         (Double64,16,18,1e-28),(BigFloat,15,16,1e-29))
        r = T(3)/4
        o,t = _cm_circle(T,n,m,2,r^2;radius=r)
        ans = compute_prc(sys,o,T[r^2,1])
        @test ans isa PRCResult{T}
        @test !ans.angular && ans.period==o.segment.period
        @test ans.tau==mesh_base_grid(o.segment.mesh)
        expected = transpose([-sin.(t) cos.(t)])/r
        derivative = (-2T(π)/r)*transpose([cos.(t) sin.(t)])
        @test maximum(abs,ans.prc-expected)<err
        @test maximum(abs,ans.dprc-derivative)<err
        @test ans.normalization_error < err
        @test ans.adjoint_residual < 20err
        @test norm(ans.prc[:,1]-ans.prc[:,end]) < err
    end
    o,t = _cm_circle(Float64,16,7,2,1.;speed=2.,base_nodes=:equidistant)
    prob = PeriodicOrbitProblem((u,p)->_cm_stuart(u,[p,2]);state_dim=2)
    pr = compute_prc(prob,o,1.)
    ar = compute_prc(sys,o,[1.,2.];angular=true)
    @test ar.angular && ar.normalization_error<1e-10
    @test maximum(abs,ar.prc-transpose([-sin.(t) cos.(t)]))<1e-10
    @test maximum(abs,ar.prc-2pr.prc)<1e-11
    @test maximum(abs,ar.dprc-2pr.dprc)<1e-11
end

@testset "Poincaré return, event time and transverse derivatives" begin
    sys = BifurcationSystem(_cm_stuart;state_dim=2,param_dim=2)
    for T in (Float64,Double64,BigFloat)
        r = T(1)/3
        p = T[r^2,1]
        g = poincare_map_system(sys,T[r,0],T[0,1];dt=T(1)/100)
        μ = exp(-4T(π)*p[1])
        @test g.state_dim==1
        @test abs(iterate_map(g,[r],p)[1]-r)<1e-9
        @test abs(evaluate_state_jacobian(g,[r],p)[1]-μ)<1e-8
        @test abs(multilinear_B(g,[r],p,T[1],T[1])[1]+3μ*(1-μ)/r)<1e-7
    end
    # A state-dependent angular speed moves the event in physical time.
    # In angle as independent variable the transverse equation is unchanged.
    shear = BifurcationSystem((u,p)->(1+sum(abs2,u))*_cm_stuart(u,p);state_dim=2,param_dim=2)
    g = poincare_map_system(shear,[0.5,0.],[0.,-2.];dt=0.005)
    @test abs(evaluate_state_jacobian(g,[0.5],[0.25,1.])[1]-exp(-π))<1e-8
    @test_throws ArgumentError poincare_map_system(sys,[0.,0.],zeros(2))
    @test_throws ArgumentError poincare_map_system(sys,[1.,0.],[0.,1.];rk_order=2)
    short = poincare_map_system(sys,[1.,0.],[0.,1.];max_time=0.1)
    @test_throws BifurcationConvergenceError iterate_map(short,[1.],[1.,1.])
end

# The Bautin radial law has second derivative −8 at the unit fold.
function _cm_bautin(u,p)
    x,y = u
    r = x*x+y*y
    h = p[1]+p[2]*r-r*r
    w = 1+p[3]*(r-1)
    return [x*h-w*y,y*h+w*x]
end

# The transverse frame rotates at half the oscillator speed. Its first axis
# is antiperiodic, with signed amplitude satisfying a′ = μ a − γ a³.
function _cm_flip(u,p)
    x,y,z,w = u
    h = 1-x*x-y*y
    t = p[1]-p[2]*(z*z+w*w)
    return [h*x-y,h*y+x,((x-1)*z+(y-1)*w)/2+t*z,((y+1)*z-(1+x)*w)/2+t*w]
end

# With r the transverse radius, the fifth variable obeys h′ = −h + r².
# At criticality h = r² + O(r⁴), hence the radial cubic is exactly −1.
# The entire term comes from B(v,h₁₁) in the equation for h₂₁.
function _cm_torus(u,p)
    x,y,z,w,h = u
    a = 1-x*x-y*y
    b = p[1]-p[3]*h
    return [a*x-y,a*y+x,b*z-p[2]*w,b*w+p[2]*z,z*z+w*w-h]
end

@testset "Isochronous and sheared folds, branch point of cycles" begin
    sys = BifurcationSystem(_cm_bautin;state_dim=2,param_dim=3)
    for T in (Float64,Double64,BigFloat)
        o,_ = _cm_circle(T,8,6,2,-one(T))
        p = T[-1,2,0]
        fold = lpc_normal_form(sys,o,p)
        @test fold isa FoldCycleNormalForm{T}
        @test abs(fold.b+4)<1e-9
        @test fold.nondegenerate
        @test norm(fold.eigenfunction[:,1]-fold.eigenfunction[:,end]) < 1e-9
        # In the generalized normalization, v_r = −1/(2κ).
        shear = lpc_normal_form(sys,o,T[-1,2,1])
        @test abs(shear.b-2)<1e-8
    end
    o,_ = _cm_circle(Float64,9,5,2,-1.01)
    lp = locate_cycle_bifurcation(sys,:LPC,o,[-1.,2.,0.])
    @test lp.converged && lp.residual_norm<1e-11
    @test abs(lp.params[1]+1)<1e-10
    @test lp.normal_form.b ≈ -4
    @test real(lp.critical_multiplier) ≈ 1
    c = continue_lpc(sys,lp.orbit,lp.params,(1,2);method=PALC(step=0.025,max_steps=2))
    @test length(c.params)==3 && all(abs(4p[1]+p[2]^2)<1e-9 for p in c.params)
    @test all(abs(aux[1]-2π)<1e-8 for aux in c.aux)
    @test Set(keys(first(c.metadata[:monitors])))==Set((:CP_LC,:R1,:LPPD,:LPNS))
    bp = BifurcationSystem((u,p)->[-u[2],u[1]]+
        (p[1]*(sum(abs2,u)-1)-(sum(abs2,u)-1)^3)*u;state_dim=2)
    seed,_ = _cm_circle(Float64,9,5,2,0.01)
    point = locate_cycle_bifurcation(bp,:BPC,seed,[0.])
    @test point.converged && abs(point.params[1])<1e-9
    @test point.kind===:BPC && isnothing(point.normal_form)
    @test_throws ArgumentError locate_cycle_bifurcation(bp,:invalid,seed,[0.])
end

@testset "Antiperiodic critical mode and a genuinely doubled orbit" begin
    sys = BifurcationSystem(_cm_flip;state_dim=4,param_dim=2)
    for T in (Float64,Double64,BigFloat)
        o,_ = _cm_circle(T,8,5,4,zero(T))
        nf = pd_normal_form(sys,o,T[0,1])
        @test nf isa PeriodDoublingNormalForm{T}
        @test nf.supercritical && abs(nf.c+inv(2T(π)))<1e-8
        @test norm(nf.eigenfunction[:,1]+nf.eigenfunction[:,end])<1e-8
        @test norm(nf.adjoint_eigenfunction[:,1]+nf.adjoint_eigenfunction[:,end])<1e-8
    end
    o,_ = _cm_circle(Float64,8,5,4,0.002)
    pd = locate_cycle_bifurcation(sys,:PD,o,[0.,1.])
    @test pd.converged && abs(pd.params[1])<1e-10
    @test pd.normal_form.supercritical && real(pd.critical_multiplier) ≈ -1
    @test !pd_normal_form(sys,pd.orbit,[0.,-1.]).supercritical
    sw = switch_period_doubling(sys,pd,0.1)
    @test abs(sw.parameter-0.01/(2π))<1e-10
    sol = solve_orbit(sw.problem,sw.segment,sw.parameter;tol=1e-11)
    @test sol.segment.converged && sol.segment.residual_norm<1e-11
    @test abs(sol.segment.period-4π)<1e-8
    u,v = evaluate_orbit(sol.segment,0.),evaluate_orbit(sol.segment,0.5)
    @test norm(u-v)>0.07
    @test norm(u[3:4]+v[3:4])<1e-10
    @test abs(sum(abs2,u[3:4])-sw.parameter)<1e-10
    @test norm(u-evaluate_orbit(sol.segment,1.))<1e-10
    c = continue_pd(sys,pd.orbit,[0.,-0.04],(1,2);method=PALC(step=0.06,max_steps=2))
    @test length(c.params)==3 && all(abs(p[1])<1e-10 for p in c.params)
    @test Set(keys(first(c.metadata[:monitors])))==Set((:GPD,:R2,:LPPD,:PDNS))
    @test only(c.codim2_points).kind===:GPD
    @test abs(only(c.codim2_points).params[2])<1e-10
    prob = PeriodicOrbitProblem((u,p)->_cm_flip(u,[p,1]);state_dim=4,
                                jacobian=(u,p)->evaluate_state_jacobian(sys,u,[p,1.]))
    branch = continue_orbit(prob,o.segment,-0.01,PALC(step=0.02,max_steps=2))
    hit = only(detect_cycle_bifurcations(sys,branch,[0.,1.]))
    @test hit.kind===:PD && hit.converged
    @test abs(hit.params[1])<1e-10
    raw = only(detect_cycle_bifurcations(sys,branch,[0.,1.];refine=false,compute_normal_forms=false))
    @test !raw.converged && isnothing(raw.normal_form)
end

@testset "Torus from a quadratic coupling and two-parameter continuation" begin
    sys = BifurcationSystem(_cm_torus;state_dim=5,param_dim=3)
    for T in (Float64,Double64,BigFloat)
        o,_ = _cm_circle(T,8,5,5,zero(T))
        nf = ns_normal_form(sys,o,T[0,1//5,1])
        @test nf isa NeimarkSackerNormalForm{T}
        @test nf.supercritical && nf.resonance===:none
        @test abs(nf.theta-2T(π)/5)<1e-9
        @test abs(nf.c1+inv(T(π)))<1e-8
        @test norm(nf.eigenfunction[:,end]-cis(nf.theta)*nf.eigenfunction[:,1])<1e-8
    end
    o,_ = _cm_circle(Float64,8,5,5,0.002)
    ns = locate_cycle_bifurcation(sys,:NS,o,[0.,0.2,1.])
    @test ns.converged && abs(ns.params[1])<1e-10
    @test abs(ns.normal_form.d+1/π)<1e-9
    @test abs(ns.theta-2π/5)<1e-9
    for (q,tag) in enumerate((:R1,:R2,:R3,:R4))
        θ = q==1 ? 0.0 : 2π/q
        @test ns_normal_form(sys,ns.orbit,[0.,θ/(2π),1.];theta=θ).resonance===tag
    end
    tests = cycle_codim2_monitors(sys,:NS,ns.orbit,ns.params)
    @test Set(keys(tests))==Set((:CH,:R1,:R2,:R3,:R4,:LPNS,:PDNS,:NSNS))
    c = continue_ns(sys,ns.orbit,[0.,0.2,-0.04],(1,3);method=PALC(step=0.06,max_steps=2))
    @test length(c.params)==3 && all(abs(p[1])<1e-10 for p in c.params)
    @test only(c.codim2_points).kind===:CH
    @test abs(only(c.codim2_points).params[3])<1e-10
    c = continue_ns(sys,ns.orbit,[0.,0.246,1.],(1,2);method=PALC(step=0.04,max_steps=2))
    @test only(c.codim2_points).kind===:R4
    @test abs(only(c.codim2_points).params[2]-0.25)<1e-9
    @test all(abs(a[2]-p[2]*a[1])<1e-9 for (a,p) in zip(c.aux,c.params))
end

@testset "Bogdanov–Takens homoclinic predictor and projection correction" begin
    sys = BifurcationSystem((x,p)->[x[2],p[1]+p[2]*x[1]+x[1]^2-x[1]*x[2]];
                            state_dim=2,param_dim=2)
    for T in (Float64,Double64,BigFloat)
        bt = bogdanov_takens_normal_form(sys,zeros(T,2),zeros(T,2))
        @test bt.a==1 && bt.b == -1
        ϵ = T(1)/20
        h = bt_homoclinic_predictor(sys,bt,ϵ)
        @test h isa BTHomoclinicPredictor{T}
        @test h.params[2]<0
        @test h.params[1]/h.params[2]^2 ≈ -T(6)/25 atol=64eps(T)
        @test norm(evaluate_rhs(sys,h.u_saddle,h.params))<64eps(T)
        @test h.segment.period==2h.half_period
        @test h.u_saddle[1]-evaluate_orbit(h.segment,one(T)/2)[1] ≈ 6ϵ^2
        @test h.segment.values[2,1]<0<h.segment.values[2,end]
        # Hold the constant force fixed instead, correcting the linear term.
        short = bt_homoclinic_predictor(sys,bt,ϵ;n_intervals=12)
        c = bt_to_homoclinic_problem(sys,short;active_param=2)
        q = solve_connecting_orbit(c.problem,c.guess,c.parameter;tol=128eps(T))
        @test c.params[1]==short.params[1] && c.parameter==c.params[2]
        @test q.segment.converged && q.segment.residual_norm<128eps(T)
        @test maximum(abs,q.segment.values[1,:].-q.u_minus[1])>5ϵ^2
    end
    bt = bogdanov_takens_normal_form(sys,zeros(2),zeros(2))
    ratios = Float64[]
    for ϵ in (0.1,0.05)
        pred = bt_homoclinic_predictor(sys,bt,ϵ)
        h = bt_to_homoclinic_problem(sys,pred)
        @test h.parameter==h.params[1]
        @test h.params[2]==pred.params[2]
        q = solve_connecting_orbit(h.problem,h.guess,h.parameter;tol=1e-13)
        @test q.segment.converged && q.segment.residual_norm < 1e-12
        @test maximum(abs,q.segment.values[1,:].-q.u_minus[1])>5ϵ^2
        @test norm(evaluate_rhs(sys,q.u_minus,h.params))<1e-12
        @test norm(q.u_minus-q.u_plus)<1e-12
        push!(ratios,h.params[1]/h.params[2]^2)
    end
    @test abs(ratios[2]+6/25)<0.3abs(ratios[1]+6/25)
    @test_throws ArgumentError bt_homoclinic_predictor(sys,bt,0.)
    @test_throws ArgumentError bt_homoclinic_predictor(sys,bt,0.05;order=4)
end

# On each curve the second control passes through zero. The two Jordan
# families have a simple-mode coefficient with a pole at the double root.
function _cm_multiple(x,p,kind)
    a,b = x[1],x[2]
    μ,ν = p
    kind===:R1 && return [a+b,μ+(1+ν)*b+a^2]
    kind===:R2 && return [-a+b,μ*a+(-1+ν)*b+a^3]
    kind===:LPPD && return [a+μ+a^2,(-1+ν)*b]
    firstblock = kind===:LPNS ? [a+μ+a^2] :
                 kind===:PDNS ? [(-1+μ)*a+a^3] :
                 (1+μ)*[(3a-4b)/5,(4a+3b)/5]
    return [firstblock;(1+ν)*[-x[end],x[end-1]]]
end

@testset "Cusp, double multipliers, resonances and coupled map modes" begin
    m = PALC(step=0.06,max_steps=2)
    for (tag,n,cont) in ((:R1,2,continue_map_fold),(:R2,2,continue_map_flip),
                         (:LPPD,2,continue_map_fold),(:LPNS,3,continue_map_fold),
                         (:PDNS,3,continue_map_flip),(:NSNS,4,continue_map_neimark_sacker))
        g = DiscreteMapSystem((x,p)->_cm_multiple(x,p,tag);state_dim=n,param_dim=2)
        c = cont(g,zeros(n),[0.,-0.04],(1,2);method=m)
        hit = only(c.codim2_points)
        @test hit.kind===tag && hit.converged
        @test norm(hit.params)<1e-10
        @test hit.residual_norm<1e-10
        @test hit.omega[2] ≈ (tag===:R1 ? 0.0 : tag in (:R2,:LPPD) ? π : π/2)
    end
    g = DiscreteMapSystem((x,p)->[(1+p[2])*x[1]+x[1]^3+p[1]];state_dim=1,param_dim=2)
    s = 0.04
    c = continue_map_fold(g,[s],[2s^3,-3s^2],(1,2);method=m)
    @test only(c.codim2_points).kind===:CP_map
    @test norm(only(c.codim2_points).params)<1e-10
    g3 = DiscreteMapSystem(_cm_rotation;state_dim=2,param_dim=5)
    c = continue_map_neimark_sacker(g3,zeros(2),[0.,2.07,-1.,0.,0.],(1,2);method=m)
    @test only(c.codim2_points).kind===:R3
    @test only(c.codim2_points).params[2] ≈ 2π/3
end

@testset "Classify unit multipliers on actual orbit branches" begin
    bp = BifurcationSystem((u,p)->[-u[2],u[1]]+
        (p[1]*(sum(abs2,u)-1)-(sum(abs2,u)-1)^3)*u;state_dim=2)
    lp = BifurcationSystem(_cm_bautin;state_dim=2,param_dim=3)
    ns = BifurcationSystem(_cm_torus;state_dim=5,param_dim=3)
    for (tag,sys,p,r,step,target) in ((:LPC,lp,[-0.9999,2.,0.],sqrt(1.01),-0.02,-1.),
                                      (:BPC,bp,[-0.016],1.,0.03,0.),
                                      (:NS,ns,[-0.016,0.2,1.],1.,0.03,0.))
        o,_ = _cm_circle(Float64,9,5,sys.state_dim,p[1];radius=r)
        params(a) = [a;p[2:end]]
        prob = PeriodicOrbitProblem((x,a)->evaluate_rhs(sys,x,params(a));state_dim=sys.state_dim,
                    jacobian=(x,a)->evaluate_state_jacobian(sys,x,params(a)),
                    param_jacobian=(x,a)->evaluate_param_jacobian(sys,x,params(a),1))
        method = PALC(step=abs(step),direction=Int(sign(step)),max_steps=2)
        br = continue_orbit(prob,o.segment,p[1],method)
        hit = only(detect_cycle_bifurcations(sys,br,p))
        @test hit.kind===tag && hit.converged
        @test abs(hit.params[1]-target)<1e-10
        @test isnothing(hit.normal_form)==(tag===:BPC)
    end
end

# The transverse exponents are 2p₁, p₃+i/2, p₄+i/2, p₅±ip₈,
# p₆±i/7 and p₇. The time direction supplies a separate unit root.
function _cm_modes(u,p)
    x,y,z,w,a,b,c,d,r = u
    s = x*x+y*y-1
    h = s*(p[1]+s*(p[2]-s))
    mean = (p[3]+p[4])/2
    gap = (p[3]-p[4])/2
    return [x*h-y,y*h+x,
            (mean+gap*x)*z+(gap*y-1//2)*w,
            (gap*y+1//2)*z+(mean-gap*x)*w,
            p[5]*a-p[8]*b,p[5]*b+p[8]*a,p[6]*c-d/7,p[6]*d+c/7,p[7]*r]
end

@testset "Cycle monitors after removing the tracked Floquet modes" begin
    sys = BifurcationSystem(_cm_modes;state_dim=9,param_dim=8)
    o,_ = _cm_circle(Float64,8,5,9,0.)
    for (kind,idx,key) in ((:LPC,2,:CP_LC),(:LPC,3,:LPPD),(:LPC,5,:LPNS),(:LPC,7,:R1),
                           (:PD,4,:R2),(:PD,5,:PDNS),(:NS,6,:NSNS))
        p = [-0.08,-1.,-0.04,-0.12,-0.04,-0.04,-0.08,0.2]
        p[kind===:LPC ? 1 : kind===:PD ? 3 : 5] = 0
        p[idx] = -0.01
        left = cycle_codim2_monitors(sys,kind,o,p)
        p[idx] = 0.01
        right = cycle_codim2_monitors(sys,kind,o,p)
        @test left[key]*right[key] < 0
    end
    for (k,tag) in enumerate((:R1,:R2,:R3,:R4))
        θ = k==1 ? 0.0 : 2π/k
        p = [-0.08,-1.,-0.04,-0.12,0.,-0.04,-0.08,θ/(2π)]
        @test iszero(cycle_codim2_monitors(sys,:NS,o,p;theta=θ)[tag])
    end
end
