# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# All model parameters and comparisons are in the physical time variable.
# The Hopf amplitude convention is max |qⱼ| = 1/2, unless q is supplied.

function _wb_sl(u,a)
    x,y = u
    h = a[1] - x^2 - y^2
    return [h*x-y,x+h*y]
end

function _wb_bautin(u,a)
    x,y = u
    r2 = x^2+y^2
    h = a[1]+r2*(a[2]-r2)
    return [h*x-y,x+h*y]
end

# The graph z = φ(x,y) is invariant because (z-φ)' = -2(z-φ).
# On it the exact polar equations are r' = r(a₁+a₂r²-r⁴), θ' = 1+r².
# The mixed terms modify every derivative from second through fifth order.
function _wb_graph(u,a)
    x,y,z = u
    r2 = x^2+y^2
    e = z - (x^2+x*y+y^3+x^4)
    h = a[1]+r2*(a[2]-r2)
    dx = x*h-y*(1+r2)+(x+x^2)*e
    dy = y*h+x*(1+r2)+(y+x*y)*e
    return [dx,dy,-2*e+(2x+y+4x^3)*dx+(x+3y^2)*dy]
end

_wb_bt(u,a) = [u[2],a[1]+u[1]^2+(a[2]+u[1])*u[2]]
_wb_cp(u,a) = [a[1]+u[1]*(a[2]-u[1]^2)]
_wb_bp(u,a) = [(a[1]-a[2])*u[1]-u[1]^3]
function _wb_zh(u,a)
    x,y,z = u
    r2 = y^2+z^2
    h = a[2]-3x+4x^2+5r2
    w = 1+2x-3x^2+r2
    return [a[1]+x^2-2r2+2x^3+3x*r2,h*y-w*z,w*y+h*z]
end
function _wb_hh(u,a)
    x,y,z,t = u
    r1,r2 = x^2+y^2,z^2+t^2
    h1 = a[1]-2r1+3r2
    h2 = a[2]+4r1-5r2
    w1 = 5+r1-r2
    w2 = 3-r1+2r2
    return [h1*x-w1*y,w1*x+h1*y,h2*z-w2*t,w2*z+h2*t]
end
function _wb_dh(u,a)
    x,y,z,t = u
    return [a[1]*x-y+z,x+a[1]*y+t,a[2]*x-t+a[1]*z,a[2]*y+z+a[1]*t]
end
_wb_sys(f,n,m=2) = BifurcationSystem(f;state_dim=n,param_dim=m)

@testset "Quadratic and cubic projections and the distinguished parameter" begin
    fold = _wb_sys((u,a)->[a[1]-2u[1]^2],1,1)
    cp = _wb_sys(_wb_cp,1)
    # Eliminating y gives y = x² and f₁ = -2x³.
    coupled = _wb_sys((u,a)->[a[1]+a[2]*u[1]-2u[1]*u[2],u[1]^2-u[2]],2)
    for T in (Float32,Float64,Double64,BigFloat)
        z = zeros(T,1)
        a = zeros(T,2)
        f = fold_normal_form(fold,z,z)
        @test f isa FoldNormalForm{T}
        @test f.a == -2
        @test f.nondegenerate
        @test dot(f.p,f.q) == 1
        c = cusp_normal_form(cp,z,a)
        @test c isa CuspNormalForm{T}
        @test iszero(c.a) && c.c == -1 && c.nondegenerate
        r = cusp_normal_form(coupled,a,a)
        @test r.h2 == T[0,2]
        @test r.c == -2
        @test dot(r.h2,r.p) == 0
        @test lyapunov_schmidt(coupled,a,a).g_xxx == -12
        pt = locate_equilibrium_fold(fold,T[1//8],T[1//16],1)
        @test pt.converged && iszero(pt.u[1]) && iszero(pt.params[1])
        @test pt.normal_form.a == -2
    end
    # Golubitsky and Schaeffer (1985), Tables IV.2.1 and IV.2.3.
    table = (
        ((x,l)->x^2-l, :fold,0),
        ((x,l)->x*(x-l), :transcritical,1),
        ((x,l)->x^2+l^2, :isola_center,1),
        ((x,l)->x^3+l, :hysteresis,1),
        ((x,l)->x^3-l*x, :pitchfork_supercritical,2),
        ((x,l)->l*x+x^3, :pitchfork_subcritical,2),
        ((x,l)->x^2+l^3, :asymmetric_cusp,2),
        ((x,l)->(x-2l)^2+x*l^2, :asymmetric_cusp,2),
        ((x,l)->x^3+l^2, :winged_cusp,3),
        ((x,l)->x^4-l, :quartic_fold,2),
        ((x,l)->x^2+l^4, :higher_degenerate,-1),
        ((x,l)->(x-2l)^2+l^4, :higher_degenerate,-1),
        ((x,l)->x^5, :higher_degenerate,-1))
    for (g,k,d) in table
        s = _wb_sys((u,a)->[g(u[1],a[1])],1,1)
        r = classify_singularity(s,[0.0],[0.0])
        @test r.singularity === k
        @test r.codimension == d
        @test classify_singularity(r.ls).singularity === k
        @test iszero(r.ls.residual_norm)
    end
    # Eliminating y = λ+x²+xλ gives x y + 2y² + x²λ + x⁴ + λ.
    s = _wb_sys((u,a)->[u[1]*u[2]+2u[2]^2+u[1]^2*a[1]+u[1]^4+a[1],
                          a[1]+u[1]^2+u[1]*a[1]-u[2]],2,1)
    ls = lyapunov_schmidt(s,zeros(2),[0.0])
    @test (ls.g_x,ls.g_lambda,ls.g_xx,ls.g_xlambda,ls.g_lambdalambda) == (0,1,0,1,4)
    @test (ls.g_xxx,ls.g_xxlambda,ls.g_xxxx,ls.hessian_det) == (6,12,72,-1)
    @test_throws ArgumentError lyapunov_schmidt(s,zeros(2),[0.0],2)
    @test_throws ArgumentError fold_normal_form(fold,[1.0],[2.0])
    @test_throws ArgumentError cusp_normal_form(cp,[0.0],[1.0,0.0])
end

@testset "Hopf and Bautin projections in four precisions" begin
    sl = _wb_sys(_wb_sl,2,1)
    ba = _wb_sys(_wb_bautin,2)
    graph = _wb_sys(_wb_graph,3)
    for T in (Float32,Float64,Double64,BigFloat)
        tol = T === BigFloat ? T(big"1e-70") : T === Double64 ? T(big"1e-30") : 12eps(T)
        x = zeros(T,2)
        z = zeros(T,3)
        nf = hopf_normal_form(sl,x,T[0];param_index=1)
        @test nf isa HopfNormalForm{T}
        @test abs(nf.l1+1)<tol
        @test abs(nf.c1+1)<tol
        @test nf.supercritical && abs(nf.transversality-1)<tol
        @test abs(dot(nf.p,nf.q)-1)<tol
        @test abs(maximum(abs,nf.q)-one(T)/2)<tol
        @test abs(hopf_normal_form(sl,x,T[0];q=2nf.q,p=nf.p).l1+4)<4tol
        b = bautin_normal_form(ba,x,x)
        @test b isa BautinNormalForm{T}
        @test b.nondegenerate && abs(b.l1)<tol && abs(b.l2+1)<tol
        v = T[1,0,0]
        @test !iszero(multilinear_B(graph,z,x,v,v))
        @test !iszero(multilinear_C(graph,z,x,v,v,v))
        @test !iszero(multilinear_D(graph,z,x,v,v,v,v))
        @test !iszero(multilinear_E(graph,z,x,v,v,v,v,v))
        c = bautin_normal_form(graph,z,x)
        @test c.nondegenerate
        @test abs(c.c1-im)<tol
        @test abs(c.l1)<tol
        @test abs(c.l2+1)<tol
        @test abs(c.c2+1)<tol
    end
    # Kuznetsov (2023), pp. 117–118, exercises 4 and 5(b).
    vdp = _wb_sys((u,a)->[u[2],(a[1]-u[1]^2)*u[2]-u[1]],2,1)
    n = hopf_normal_form(vdp,zeros(2),[0.0];param_index=1)
    @test n.l1 ≈ -1/8
    @test n.transversality ≈ 1/2
    br = _wb_sys((u,a)->[1-(a[1]+1)*u[1]+u[1]^2*u[2],a[1]*u[1]-u[1]^2*u[2]],2,1)
    q = [-(1+im)/2,1]
    m = hopf_normal_form(br,[1.0,2.0],[2.0];q,param_index=1)
    @test m.l1 ≈ -3/4
    @test m.transversality ≈ 1/2
    @test abs(dot(m.p,m.q)-1)<1e-14
    @test_throws ArgumentError hopf_normal_form(sl,zeros(2),[0.1])
    @test_throws ArgumentError hopf_normal_form(sl,zeros(2),[0.0];omega=2)
end

@testset "Jordan chains, unfolding and interacting modes" begin
    bt = _wb_sys(_wb_bt,2)
    # This reparametrization has the explicit inverse jet
    # α₁ = β₁-β₁β₂-3β₂² and α₂ = β₂-5β₂² through second degree.
    changed = _wb_sys((u,a)->_wb_bt(u,[a[1]+a[1]*a[2]+3a[2]^2,a[2]+5a[2]^2]),2)
    for T in (Float32,Float64,Double64,BigFloat)
        b = bogdanov_takens_normal_form(bt,zeros(T,2),zeros(T,2))
        @test b isa BogdanovTakensNormalForm{T}
        @test b.nondegenerate && b.a == b.b == b.transversality_det == 1
        @test b.K10 == T[1,0] && b.K01 == T[0,1]
        @test iszero(b.K02) && iszero(b.K11)
        @test iszero(b.h20) && iszero(b.h11) && iszero(b.h02)
        c = bogdanov_takens_normal_form(changed,zeros(T,2),zeros(T,2))
        @test c.K02 == T[-6,-10]
        @test c.K11 == T[-1,0]
    end
    # Bazykin's equations as given by Kuznetsov (2023), pp. 630–631.
    # With mortality 3/2 the trace and determinant vanish at (9,4).
    # The transformation to Jordan coordinates has columns (3,1)/√10
    # and (2,-6)/(5√10). Direct expansion in these coordinates gives
    # f₂,XX = 9√10/320 and f₁,XX + f₂,XY = -√10/80.
    pred = _wb_sys((u,a)->begin
        x,y = u
        loss = x*y/(1+a[1]*x)
        [x-loss,loss-3y/2-a[2]*y^2]
    end,2)
    u,α = [9.0,4.0],[1/3,3/16]
    r = sqrt(10)
    b = bogdanov_takens_normal_form(pred,u,α)
    @test b.q0 ≈ [3,1]/r
    @test b.q1 ≈ [2,-6]/(5r)
    @test b.a ≈ 9r/640
    @test b.b ≈ -r/80
    @test b.transversality_det ≈ -63r
    # The complement has first Jordan coordinate zero for h₁₁,h₀₂.
    # The projected mixed equations have right sides 283√10/12000
    # and 61√10/15000. Solving gives the first column below.
    @test dot(b.p1,b.h11) ≈ 283r/12000
    @test dot(b.p1,b.h02) ≈ 61r/15000
    @test b.K10 ≈ [167r/16875,-251r/30000]
    @test b.K01 ≈ [4/21,-9/28]
    A = evaluate_state_jacobian(pred,u,α)
    B(x,y) = multilinear_B(pred,u,α,x,y)
    @test norm(A*b.q0) < 1e-14
    @test norm(A'*b.p1) < 1e-14
    @test A*b.q1 ≈ b.q0
    @test A'*b.p0 ≈ b.p1
    @test [b.p0 b.p1]'*[b.q0 b.q1] ≈ I
    @test A*b.h20 ≈ 2b.a*b.q1-B(b.q0,b.q0)
    @test A*b.h11 ≈ b.b*b.q1+b.h20-B(b.q0,b.q1)
    @test A*b.h02 ≈ 2b.h11-B(b.q1,b.q1)
    for T in (Float32,Float64,Double64,BigFloat)
        z = zero_hopf_normal_form(_wb_sys(_wb_zh,3),zeros(T,3),zeros(T,2))
        @test z isa ZeroHopfNormalForm{T}
        @test z.omega ≈ 1
        @test z.g200 ≈ 1 && z.g011 ≈ -2 && z.g110 ≈ -3+2im
        @test z.g300 ≈ 2 && z.g111 ≈ 3 && z.g210 ≈ 4-3im && z.g021 ≈ 5+im
        @test z.s == -1 && z.theta ≈ -3 && z.e ≈ 101/4
        @test z.gavrilov_case === :negative_negative
        h = double_hopf_normal_form(_wb_sys(_wb_hh,4),zeros(T,4),zeros(T,2))
        @test h isa DoubleHopfNormalForm{T}
        @test h.omega1 ≈ 5 && h.omega2 ≈ 3
        @test h.g2100 ≈ -2+im && h.g1011 ≈ 3-im
        @test h.g1110 ≈ 4-im && h.g0021 ≈ -5+2im
        @test h.p11 ≈ -2 && h.p12 ≈ 3 && h.p21 ≈ 4 && h.p22 ≈ -5
        @test h.theta ≈ -T(3)/5 && h.delta ≈ -2
        @test h.case_kind === :simple
    end
    # Lorenz's circulation equations at the parameters of Example 8.4
    # in Kuznetsov (2023), pp. 415–417. The book takes q₀[1] = 1.
    # Its equations (8.73)–(8.74) and (8.78) give θ = Re(H₁₁₀)/G₂₀₀.
    lorenz = _wb_sys((u,a)->begin
        x,y,z = u
        [-y^2-z^2+(a[1]-x)/4,x*y-4x*z-y+a[2],4x*y+x*z-z]
    end,3)
    for T in (Float64,Double64,BigFloat)
        r = sqrt(T(145))
        x = T[9//8,-r/1160,9r/290]
        α = T[3907//2320,1297r/9280]
        z = zero_hopf_normal_form(lorenz,x,α)
        q = z.q0[1]
        @test abs(z.omega-sqrt(T(27561455))/1160)<100eps(T)
        @test abs(z.g200/q+T(62051)/190079)<100eps(T)
        @test abs(real(z.g110)/q-T(252130)/190079)<100eps(T)
        @test abs(z.theta+T(252130)/62051)<100eps(T)
        @test abs(z.e/q^2-T(33652980958948512)/T(20391681953530129))<200eps(T)
        @test z.gavrilov_case === :positive_negative
    end
    difficult = _wb_sys((u,a)->_wb_hh(u,a)+[0,0,10u[3]^3,10u[4]^3],4)
    h = double_hopf_normal_form(difficult,zeros(4),zeros(2))
    @test h.p22 ≈ 5/2 && h.case_kind === :difficult
    @test_throws ArgumentError double_hopf_normal_form(_wb_sys(_wb_hh,4),zeros(4),zeros(2);
                                                        omega1=3,omega2=3)
end

@testset "Direct refinement of equilibrium organizing centers" begin
    for (k,f,n) in ((:CP,_wb_cp,1),(:BT,_wb_bt,2),(:GH,_wb_bautin,2),
                    (:ZH,_wb_zh,3),(:HH,_wb_hh,4),(:DH,_wb_dh,4))
        s = _wb_sys(f,n)
        p = locate_codim2(s,k,fill(0.01,n),[0.01,0.02],(1,2))
        @test p.kind === k && p.converged && p.metadata[:iterations] > 0
        @test p.residual_norm < 2e-14
        @test norm(p.params,Inf) < 1e-12
        @test norm(p.u,Inf) < 1e-12
        @test norm(evaluate_rhs(s,p.u,p.params),Inf) < 2e-14
        if k === :DH
            @test p.normal_form === nothing
            @test p.metadata[:codimension] == 3 && p.metadata[:resonant]
            @test p.omega[1] ≈ 1 && p.omega[2] ≈ 1
            v,w = p.metadata[:jordan_chain]
            @test (evaluate_state_jacobian(s,p.u,p.params)-im*I)*w ≈ v
        else
            @test p.normal_form isa AbstractNormalFormResult
        end
    end
    s = _wb_sys(_wb_cp,1)
    @test_throws ArgumentError locate_codim2(s,:CP,[0.0],zeros(2),(1,1))
    @test_throws ArgumentError locate_codim2(s,:unknown,[0.0],zeros(2),(1,2))
    @test_throws BifurcationConvergenceError locate_codim2(s,:CP,[0.1],zeros(2),(1,2);maxiter=1)
end

@testset "One-parameter crossings, spectral tests and branch switching" begin
    sl = _wb_sys(_wb_sl,2,1)
    for T in (Float32,Float64,Double64,BigFloat)
        A = T[0 -1;1 0]
        @test iszero(hopf_test_function(A))
        @test hopf_test_function(T[1 0 0;0 2 0;0 0 -4]) ≈ T(18)
        @test hopf_test_function(A;method=:krylov) <= 100eps(T)
        h = locate_hopf(sl,zeros(T,2),T[1//64],1)
        @test h isa Codim1Point{T}
        @test h.kind === :H && abs(h.params[1]) < 100eps(T)
        @test abs(dot(h.left_vec,h.right_vec)-1) < 100eps(T)
        @test abs(h.omega-1)<100eps(T)
        @test abs(h.normal_form.l1+1)<100eps(T)
    end
    A = Matrix(Diagonal(-collect(1.0:45.0)))
    A[1:2,1:2] = [0.01 -1;1 0.01]
    @test hopf_test_function(A) ≈ 0.02 atol=1e-11
    @test hopf_test_function(A;method=:krylov,nev=4) ≈ 0.02 atol=1e-11
    @test hopf_test_function(Matrix{Float64}(I,8,8);method=:krylov) ≈ 2
    @test hopf_test_function(zeros(5,5);method=:krylov) < 1e-14
    @test_throws ArgumentError hopf_test_function(A;method=:wrong)
    @test_throws DimensionMismatch hopf_test_function(zeros(2,3))
    for method in (:auto,:squared,:bialternate,:krylov)
        h = locate_hopf(sl,[0.1,0.1],[0.04],1;method)
        @test h.converged && h.metadata[:iterations]>0 && h.kind === :H
        @test norm(h.u,Inf)<1e-12 && abs(h.params[1])<1e-12
        @test h.omega ≈ 1 && h.normal_form.l1 ≈ -1
        M = evaluate_state_jacobian(sl,h.u,h.params)
        @test M*h.right_vec ≈ im*h.omega*h.right_vec
        @test M'*h.left_vec ≈ -im*h.omega*h.left_vec
        @test dot(h.left_vec,h.right_vec) ≈ 1
    end
    h = locate_hopf(sl,zeros(2),[0.0],1)
    sw = switch_hopf_to_cycle(sl,h,0.1)
    @test sw.problem isa PeriodicOrbitProblem && sw.segment isa OrbitSegment
    @test sw.frequency ≈ 1 && sw.amplitude == 0.1 && sw.supercritical
    @test sw.parameter ≈ 0.01
    @test sw.segment.period ≈ 2π
    sol = WaveOrbits.solve_orbit(sw.problem,sw.segment,sw.parameter)
    @test sol.segment.converged
    @test sol.segment.period ≈ 2π atol=5e-10
    @test maximum(abs(norm(v)-0.1) for v in eachcol(sol.segment.values)) < 1e-8
    @test_throws ArgumentError switch_hopf_to_cycle(sl,h,0)
    @test_throws ArgumentError locate_hopf(sl,zeros(2),[0.0],1;omega0=-1)
    saddle = _wb_sys((u,a)->[(1+a[1])*u[1],(a[1]-1)*u[2]],2,1)
    @test iszero(hopf_test_function([1.0 0;0 -1]))
    @test_throws ArgumentError locate_hopf(saddle,zeros(2),[0.0],1)
    @test_throws ArgumentError locate_hopf(saddle,zeros(2),[0.0],1;method=:bialternate)
    close = _wb_sys((u,a)->[(1+a[1])*u[1],(a[1]-1)*u[2],
                             1e-9*u[3]-u[4],u[3]+1e-9*u[4]],4,1)
    @test_throws ArgumentError locate_hopf(close,zeros(4),[0.0],1;method=:bialternate)
    bp = _wb_sys((u,a)->[u[1]*(a[1]-u[1])],1,1)
    b = locate_equilibrium_branch_point(bp,[0.1],[0.2],1)
    @test b.kind === :BP && b.converged
    @test iszero(b.u) && iszero(b.params)
    @test classify_singularity(b.normal_form).singularity === :transcritical
    method = PALC(step=0.07,max_step=0.08,max_steps=7)
    for (sys,k) in ((sl,:H),(saddle,:neutral_saddle),(bp,:BP))
        prob = equilibrium_zero_problem(sys,[0.0])
        br = continue_branch(prob,zeros(sys.state_dim),-0.16,method)
        p = only(detect_equilibrium_bifurcations(sys,br,[0.0]))
        @test p.kind === k && p.converged
        @test abs(p.params[1])<1e-13 && norm(p.u)<1e-13
        @test (p.normal_form===nothing) == (k===:neutral_saddle)
        @test only(detect_equilibrium_bifurcations(sys,br,[0.0];method=:krylov)).kind === k
        guess = only(detect_equilibrium_bifurcations(sys,br,[0.0];refine=false))
        @test !guess.converged && guess.kind===k
        @test isnothing(only(detect_equilibrium_bifurcations(sys,br,[0.0];compute_normal_forms=false)).normal_form)
    end
    base = [2.0,0.0]
    f = _wb_sys((u,a)->[a[1]*u[1]^2-a[2]],1)
    prob = equilibrium_zero_problem(f,base,2)
    base[1] = 5
    @test iszero(evaluate_residual(prob,[0.5],0.5))
    J,P = evaluate_jacobian(prob,[0.5],0.5)
    @test J[1,1]==2 && only(P)==-1
    br = continue_branch(prob,[0.25],0.125,PALC(step=0.06,max_step=0.07,direction=-1,max_steps=12))
    lp = only(detect_equilibrium_bifurcations(f,br,[2.0,0.0],2))
    @test lp.kind === :LP && lp.normal_form.a ≈ 2 && lp.param_index==2
    @test norm(lp.u)<1e-12 && norm(lp.params-[2,0])<1e-12
    @test_throws ArgumentError equilibrium_zero_problem(f,base,3)
    @test_throws DimensionMismatch equilibrium_zero_problem(f,[0.0])
end

@testset "Two-parameter curves and refined crossings" begin
    for (fun,f,x,a,d,k) in (
        (continue_fold,_wb_cp,[0.2],[-0.016,0.12],-1,:CP),
        (continue_fold,_wb_bt,zeros(2),[0.0,-0.15],1,:BT),
        (continue_fold,_wb_zh,zeros(3),[0.0,-0.15],1,:ZH),
        (continue_hopf,_wb_bautin,zeros(2),[0.0,-0.15],1,:GH),
        (continue_hopf,_wb_bt,[-0.1,0.0],[-0.01,0.1],-1,:BT),
        (continue_hopf,_wb_zh,[-0.04,0.0,0.0],[-0.001472,-0.1264],1,:ZH),
        (continue_hopf,_wb_hh,zeros(4),[0.0,-0.15],1,:HH))
        s = _wb_sys(f,length(x))
        m = PALC(step=0.037,max_step=0.05,direction=d,max_steps=12)
        c = fun(s,x,a,(1,2);method=m)
        @test c.branch.status === :max_steps
        @test length(c.states)==length(c.params)==length(c.aux)==13
        @test c.kind === (fun===continue_fold ? :LP : :H)
        @test maximum(norm(f(u,p),Inf) for (u,p) in zip(c.states,c.params)) < 1e-10
        pt = only(c.codim2_points)
        @test pt.converged && pt.kind === k
        @test norm(pt.params,Inf)<1e-11 && norm(pt.u,Inf)<1e-11
        if f === _wb_cp
            @test all(abs(p[1]+2u[1]^3)<1e-10 && abs(p[2]-3u[1]^2)<1e-10 for (u,p) in zip(c.states,c.params))
        elseif f === _wb_bt && fun === continue_hopf
            @test first(c.aux)[1]>0>last(c.aux)[1]
            @test maximum(abs(y[1]+2u[1]) for (u,y) in zip(c.states,c.aux))<1e-10
        elseif f === _wb_bautin
            @test pt.normal_form.l2 ≈ -1
        elseif f === _wb_hh
            @test all(only(y) ≈ 25 for y in c.aux)
        end
    end
    c = continue_hopf(_wb_sys(_wb_bautin,2),zeros(2),[0.0,-0.11],(1,2);
                      formulation=:bialternate,max_steps=6,step=0.04,max_step=0.06)
    @test only(c.codim2_points).kind === :GH
    @test all(only(y) ≈ 1 for y in c.aux)
    # On a₂ = a₁² one pair is ±i and the other is 2a₁ ± i.
    # The pair coalesces into one Jordan block at a₁ = 0.
    dh = continue_hopf(_wb_sys(_wb_dh,4),zeros(4),[0.15,0.15^2],(2,1);
                       omega0=1,max_steps=8,step=0.035,max_step=0.05,direction=-1)
    @test maximum(abs(p[1]^2-p[2]) for p in dh.params) < 1e-10
    @test only(dh.codim2_points).kind === :DH
    @test only(dh.codim2_points).metadata[:codimension] == 3
    @test norm(only(dh.codim2_points).params) < 1e-11
    bp = continue_branch_point(_wb_sys(_wb_bp,1),[0.0],zeros(2),(1,2);max_steps=8)
    @test bp.kind === :BP && length(bp.states)==9
    @test maximum(abs(p[1]-p[2]) for p in bp.params)<1e-12
    @test maximum(norm,bp.states)<1e-13 && maximum(norm,bp.aux)<1e-13
    @test_throws ArgumentError continue_hopf(_wb_sys(_wb_bt,2),zeros(2),zeros(2),(1,2);formulation=:invalid)
end
