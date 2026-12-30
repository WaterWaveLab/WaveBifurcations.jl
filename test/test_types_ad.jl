# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Comprehensive verification of core containers, generic-precision Schur/eigen/
# nullspace/bordered solves, bialternate products, and exact Taylor-jet AD
# multilinear derivatives B, C, D, E and mixed state-parameter jets across
# Float32, Float64, Double64, and BigFloat.

@testset "System constructors and error validation" begin
    sys = BifurcationSystem((u, α) -> [α[1] - u[1]^2]; state_dim = 1, param_dim = 1)
    @test state_dimension(sys) == 1
    @test param_dimension(sys) == 1
    @test occursin("BifurcationSystem", sprint(show, sys))
    @test_throws ArgumentError BifurcationSystem((u, α) -> u; state_dim = 0)
    @test_throws ArgumentError BifurcationSystem((u, α) -> u; state_dim = 1, param_dim = 0)
    @test_throws ArgumentError BifurcationSystem((u, α) -> u; state_dim = 1, param_dim = 2, param_names = [:a])
    @test_throws DimensionMismatch evaluate_rhs(sys, [0.0, 1.0], [0.0])
    @test_throws DimensionMismatch evaluate_rhs(sys, [0.0], [0.0, 1.0])

    msys = DiscreteMapSystem((x, α) -> [α[1] * x[1] * (1 - x[1])]; state_dim = 1, param_dim = 1)
    @test state_dimension(msys) == 1 && param_dimension(msys) == 1
    @test occursin("DiscreteMapSystem", sprint(show, msys))

    R = [1.0 0.0; 0.0 -1.0]
    ssys = SpatialDynamicsSystem((u, μ) -> [u[2], μ[1] * u[1] - u[1]^2], R; state_dim = 2, param_dim = 1)
    @test state_dimension(ssys) == 2 && param_dimension(ssys) == 1
    @test occursin("SpatialDynamicsSystem", sprint(show, ssys))
    @test_throws ArgumentError SpatialDynamicsSystem((u, μ) -> u, [2.0 0.0; 0.0 1.0])
    @test_throws DimensionMismatch SpatialDynamicsSystem((u, μ) -> u, [1.0 0.0; 0.0 -1.0]; state_dim = 3)
end

@testset "Generic-precision Schur, eigen, nullspace, bordered solve, and bialternate products" begin
    for T in (Float32, Float64, Double64, BigFloat)
        tol = T(2e3) * eps(T)
        # Non-normal 3x3 with a complex conjugate pair ±2i and real mode 3
        A = T[0 -2 1; 2 0 -1; 0 0 3]
        S, Q, vals = generic_schur(A)
        @test maximum(abs, Q * S * Q' - Complex{T}.(A)) < tol
        @test maximum(abs, Q' * Q - Matrix{Complex{T}}(I, 3, 3)) < tol
        ev = generic_eigen(A)
        @test length(ev.values) == 3
        for j in 1:3
            v = ev.vectors[:, j]
            @test norm(Complex{T}.(A) * v - ev.values[j] * v) < T(1e4) * eps(T)
        end

        # Bordered eigenpair refinement
        ref = refine_eigenpair(A, Complex{T}(T(2.9), zero(T)), Complex{T}[T(0.2), T(-0.2), T(1.0)])
        @test ref.converged
        @test abs(ref.eigenvalue - T(3)) < T(1e3) * eps(T)

        # Generic nullspace on rank-1 and rank-2 deficient matrices
        M1 = T[1 2 3; 2 4 6; 3 6 9]
        K1 = generic_nullspace(M1)
        @test size(K1) == (3, 2)
        @test norm(M1 * K1) < tol
        @test norm(K1' * K1 - Matrix{T}(I, 2, 2)) < tol

        # Complex bordered linear system with singular core
        Ac = Complex{T}[0 0; 0 2]
        b = Complex{T}[1, 0]
        c = Complex{T}[1, 0]
        x_sol, y_sol = bordered_complex_solve(Ac, b, c, zero(Complex{T}), Complex{T}[3, 4], Complex{T}(5))
        @test abs(x_sol[1] - T(5)) < tol && abs(x_sol[2] - T(2)) < tol && abs(y_sol - T(3)) < tol

        # Bialternate products: 2A ⊙ I eigenvalues = λ_i + λ_j; A ⊙ A eigenvalues = λ_i λ_j
        B2 = bialternate_identity_product(A)
        @test size(B2) == (3, 3)
        @test maximum(abs, B2 - bialternate_product(T(2) .* A, Matrix{T}(I, 3, 3))) < tol
        # Pairwise sums of {2i, -2i, 3} are {0, 3+2i, 3-2i}
        b2_vals = sort(generic_eigen(B2).values; by = z -> (round(Float64(real(z)); digits = 3), Float64(imag(z))))
        expected_sums = Complex{T}[0, 3 - 2im, 3 + 2im]
        @test norm(b2_vals - expected_sums) < T(1e4) * eps(T)

        Bsq = bialternate_square_product(A)
        @test maximum(abs, Bsq - bialternate_product(A, A)) < tol
        # Pairwise products of {2i, -2i, 3} are {4, 6i, -6i}
        bsq_vals = sort(generic_eigen(Bsq).values; by = z -> (round(Float64(real(z)); digits = 3), Float64(imag(z))))
        expected_prods = Complex{T}[-6im, 6im, 4]
        @test norm(bsq_vals - expected_prods) < T(1e4) * eps(T)
    end
end

@testset "Exact multilinear Taylor-jet AD B, C, D, E and mixed derivatives" begin
    g = BifurcationSystem(
        (u, α) -> [
            u[1]^3 * u[2]^2 + 2 * u[1]^2 * u[2] + α[1] * u[1]^2 + α[2] * u[1] * u[2],
            u[1]^4 * u[2] + u[2]^5 + α[1] * α[2] * u[2] + α[1]^2 * u[1],
        ];
        state_dim = 2, param_dim = 2,
    )

    for T in (Float32, Float64, Double64, BigFloat)
        tol = T(2e4) * eps(T)
        u0 = T[0.4, -0.3]
        α0 = T[1.1, -0.7]
        v1 = T[0.9, -0.4]
        v2 = T[-0.5, 1.2]
        v3 = T[0.7, 0.3]
        v4 = T[-0.8, -0.6]
        v5 = T[0.3, 1.1]

        # Exact Jacobian at (u0, α0)
        J = evaluate_state_jacobian(g, u0, α0)
        J_exact = T[
            3*u0[1]^2*u0[2]^2 + 4*u0[1]*u0[2] + 2*α0[1]*u0[1] + α0[2]*u0[2]   2*u0[1]^3*u0[2] + 2*u0[1]^2 + α0[2]*u0[1];
            4*u0[1]^3*u0[2] + α0[1]^2                                          u0[1]^4 + 5*u0[2]^4 + α0[1]*α0[2]
        ]
        @test maximum(abs, J - J_exact) < tol

        # Exact JVP and adjoint
        @test norm(evaluate_jvp_state(g, u0, α0, v1) - J_exact * v1) < tol
        @test norm(evaluate_adjoint_state(g, u0, α0, v1) - transpose(J_exact) * v1) < tol

        # Exact parameter Jacobian
        P = evaluate_param_jacobian(g, u0, α0)
        P_exact = T[u0[1]^2  u0[1]*u0[2]; α0[2]*u0[2] + 2*α0[1]*u0[1]  α0[1]*u0[2]]
        @test maximum(abs, P - P_exact) < tol
        @test norm(evaluate_param_jacobian(g, u0, α0, 2) - P_exact[:, 2]) < tol

        # Exact B, C, D, E at u = 0 (clean monomials!)
        z = zeros(T, 2)
        # At u=0: B_1(v1,v2) = 2 α1 v1_1 v2_1 + α2 (v1_1 v2_2 + v1_2 v2_1), B_2 = 0
        B0 = multilinear_B(g, z, α0, v1, v2)
        @test abs(B0[1] - (2 * α0[1] * v1[1] * v2[1] + α0[2] * (v1[1] * v2[2] + v1[2] * v2[1]))) < tol
        @test abs(B0[2]) < tol

        # At u=0: C_1(v1,v2,v3) from 2 u1^2 u2 -> 4 (v1_1 v2_1 v3_2 + v1_1 v2_2 v3_1 + v1_2 v2_1 v3_1)
        C0 = multilinear_C(g, z, α0, v1, v2, v3)
        c1_ex = T(4) * (v1[1]*v2[1]*v3[2] + v1[1]*v2[2]*v3[1] + v1[2]*v2[1]*v3[1])
        @test abs(C0[1] - c1_ex) < tol
        @test abs(C0[2]) < tol

        # At u=0: D = 0 for these monomials; test D at u0 for u1^4 u2 -> D(v1,v2,v3,v4)_2
        # D^4 (u1^4 u2) = 24 u2 v1_1 v2_1 v3_1 v4_1 + 24 u1 sum_{cyc} (3 of v_1, 1 of v_2)
        # Plus D^4 (u2^5) = 120 u2 v1_2 v2_2 v3_2 v4_2
        D_u = multilinear_D(g, u0, α0, v1, v2, v3, v4)
        vs4 = (v1, v2, v3, v4)
        d2_ex = T(24) * u0[2] * v1[1]*v2[1]*v3[1]*v4[1] + T(120) * u0[2] * v1[2]*v2[2]*v3[2]*v4[2]
        for k in 1:4
            prod1 = one(T)
            for j in 1:4
                j != k && (prod1 *= vs4[j][1])
            end
            d2_ex += T(24) * u0[1] * prod1 * vs4[k][2]
        end
        @test abs(D_u[2] - d2_ex) < tol

        # Exact E at u0 for u1^3 u2^2 and u1^4 u2 + u2^5
        E_u = multilinear_E(g, u0, α0, v1, v2, v3, v4, v5)
        vs5 = (v1, v2, v3, v4, v5)
        e1_ex = zero(T)
        for i in 1:5, j in (i+1):5, k in (j+1):5
            rem = [m for m in 1:5 if m != i && m != j && m != k]
            e1_ex += T(12) * vs5[i][1]*vs5[j][1]*vs5[k][1]*vs5[rem[1]][2]*vs5[rem[2]][2]
        end
        e2_ex = T(120) * v1[2]*v2[2]*v3[2]*v4[2]*v5[2]
        for k in 1:5
            prod1 = one(T)
            for j in 1:5
                j != k && (prod1 *= vs5[j][1])
            end
            e2_ex += T(24) * prod1 * vs5[k][2]
        end
        @test abs(E_u[1] - e1_ex) < tol
        @test abs(E_u[2] - e2_ex) < tol

        # Complex conjugate shortcuts: B(q, q̄), B(q, q), C(q, q, q̄), D(q, q, q, q̄), E(q, q, q, q̄, q̄)
        q = Complex{T}[T(0.6) + im * T(0.4), T(-0.3) + im * T(0.5)]
        qb = conj.(q)
        @test norm(multilinear_B(g, z, α0, q, qb) - Complex{T}[
            2*α0[1]*abs2(q[1]) + 2*α0[2]*real(q[1]*qb[2]), zero(T)]) < tol
        @test norm(multilinear_B(g, z, α0, q, q) - Complex{T}[
            2*α0[1]*q[1]^2 + 2*α0[2]*q[1]*q[2], zero(T)]) < tol
        @test norm(multilinear_C(g, z, α0, q, q, qb) - Complex{T}[
            4 * (q[1]^2 * qb[2] + 2 * abs2(q[1]) * q[2]), zero(T)]) < tol
        # Test D(q,q,q,q̄) on [u1^4, u1^3 u2]
        gd = BifurcationSystem((u, α) -> [u[1]^4, u[1]^3 * u[2]]; state_dim = 2, param_dim = 1)
        Dqq = multilinear_D(gd, z, T[0.0], q, q, q, qb)
        @test abs(Dqq[1] - T(24) * q[1]^3 * qb[1]) < tol
        @test abs(Dqq[2] - T(6) * (q[1]^3 * qb[2] + 3 * q[1]^2 * qb[1] * q[2])) < tol
        # Test E(q,q,q,q̄,q̄) on g
        Eqq = multilinear_E(g, z, α0, q, q, q, qb, qb)
        eqq1_ex = T(12) * (q[1]^3 * qb[2]^2 + 6 * q[1]^2 * qb[1] * q[2] * qb[2] + 3 * q[1] * qb[1]^2 * q[2]^2)
        @test abs(Eqq[1] - eqq1_ex) < tol

        # Mixed parameter derivatives
        @test norm(mixed_df_du_dalpha(g, u0, α0, v1, 1) - T[2 * u0[1] * v1[1], 2 * α0[1] * v1[1] + α0[2] * v1[2]]) < tol
        @test norm(mixed_d2f_dalpha2(g, u0, α0, 1, 1) - T[0, 2 * u0[1]]) < tol
        @test norm(mixed_d2f_dalpha2(g, u0, α0, 1, 2) - T[0, u0[2]]) < tol
        @test norm(mixed_d2f_du2_dalpha(g, u0, α0, v1, v2, 1) - T[2 * v1[1] * v2[1], 0]) < tol
        @test norm(mixed_d2f_du2_dalpha(g, u0, α0, v1, v2, 2) - T[v1[1] * v2[2] + v1[2] * v2[1], 0]) < tol

        # Non-polynomial exact 5th derivative
        @test abs(exact_directional_derivative(u -> [cos(u[1])], T[0.0], T[2.0], 4)[1] - T(16)) < tol

        # Tiny non-conjugate complex vectors must not trigger conjugate shortcut
        sq = BifurcationSystem((u, α) -> [u[1]^2 / 2]; state_dim = 1, param_dim = 1)
        tiny1 = Complex{T}[T(1) / T(10)^10 + im * zero(T)]
        tiny2 = Complex{T}[T(2) / T(10)^10 + im * zero(T)]
        @test isapprox(multilinear_B(sq, T[0.0], T[0.0], tiny1, tiny2)[1], tiny1[1] * tiny2[1]; rtol = 64 * eps(T))
    end
end
