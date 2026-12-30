# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Generates the tutorial diagnostic tables and synchronized animation frame datasets.
# Expects docs/measure.jl to have been included first in the same Julia session.

function run_tutorial_measurements()
    # 1. Tutorial 1 animation: BT Hopf-to-neutral-saddle spectrum crossing κ = 0
    eq_anim_rows = Vector{Tuple{Int, Float64, Float64, Float64, Float64, Float64, Float64}}()
    n_eq = 32
    s_vals = range(-0.35, 0.35; length = n_eq)
    for (fi, s) in enumerate(s_vals)
        # Along u1 = s (with α₁ = -s², α₂ = -s), tr(J) = 0 and det(J) = -2s.
        # For s < 0: Hopf eigenvalues ±i√(-2s) (κ = -2s > 0).
        # For s > 0: neutral saddle ±√(2s) (κ = -2s < 0).
        kappa = -2 * s
        if kappa >= 0
            re1, im1, re2, im2 = 0.0, sqrt(kappa), 0.0, -sqrt(kappa)
        else
            re1, im1, re2, im2 = sqrt(-kappa), 0.0, -sqrt(-kappa), 0.0
        end
        push!(eq_anim_rows, (fi, -s, kappa, re1, im1, re2, im2))
    end
    measure_csv("tut_equilibria_anim", "frame,alpha2,kappa,re1,im1,re2,im2", eq_anim_rows)

    # 2. Tutorial 2 animation: Bautin subcritical Hopf + LPC cycle collision at α₂ = 0.8
    nf_anim_rows = Vector{Tuple{Int, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64}}()
    a2 = 0.8
    a1_lpc = -a2^2 / 4 # -0.16
    a1_vals = collect(range(0.06, -0.22; length = 28))
    thetas = range(0.0, 2π; length = 73)
    for (fi, a1) in enumerate(a1_vals)
        disc = a2^2 + 4 * a1
        r_s = disc >= 0 ? sqrt(max(0.0, (a2 + sqrt(disc)) / 2)) : 0.0
        r_u = (disc >= 0 && a1 < 0) ? sqrt(max(0.0, (a2 - sqrt(disc)) / 2)) : 0.0
        for th in thetas
            push!(nf_anim_rows, (fi, a1, r_s, r_u, th,
                                 r_s * cos(th), r_s * sin(th),
                                 r_u * cos(th), r_u * sin(th)))
        end
    end
    measure_csv("tut_normal_forms_anim", "frame,alpha1,r_stable,r_unstable,theta,x_s,y_s,x_u,y_u", nf_anim_rows)

    # 3. Tutorial 3 animation: focusing Kawahara envelope solitary wave growing as P decreases below 2
    sp_anim_rows = Vector{Tuple{Int, Float64, Float64, Float64, Float64, Float64}}()
    P_vals = collect(range(1.97, 1.55; length = 24))
    prev_seg = nothing
    for (fi, Pv) in enumerate(P_vals)
        guess = isnothing(prev_seg) ?
            hamiltonian_hopf_envelope_predictor(ts_nf_hh, Pv - 2.0; half_length = 26.0, n_intervals = 36, degree = 4) :
            prev_seg
        hp = HomoclinicProblem((u, p) -> ts_kaw.rhs(u, [p]); state_dim = 4,
            equilibrium = zeros(4), half_length = guess.period,
            reversibility = ReversibleSymmetry(ts_kaw.involution))
        sol = solve_connecting_orbit(hp, guess, Pv; tol = 1e-12).segment
        @assert sol.converged
        prev_seg = sol
        # Exact spatial eigenvalues of λ⁴ + P λ² + 1 = 0 for |P| < 2:
        # λ = ±√((2 - P)/4) ± i √((2 + P)/4)
        re_lam = sqrt(max(0.0, (2.0 - Pv) / 4.0))
        im_lam = sqrt(max(0.0, (2.0 + Pv) / 4.0))
        xs = sol.period .* mesh_base_grid(sol.mesh)
        # Mirror even profile to [-L, L] on a uniform sampling grid of 121 points
        x_plot = collect(range(-20.0, 20.0; length = 121))
        for xp in x_plot
            tau = clamp(abs(xp) / sol.period, 0.0, 1.0)
            uv = evaluate_orbit(sol, tau)[1]
            push!(sp_anim_rows, (fi, Pv, re_lam, im_lam, xp, uv))
        end
    end
    measure_csv("tut_spatial_wilton_anim", "frame,P,re_lam,im_lam,x,u", sp_anim_rows)

    # Tutorial 3 figure: 1:2 Wilton elevation & dimpled profiles + KdV 0²⁺ predictor vs exact
    wil_rows = Vector{Tuple{Float64, Float64, Float64, Float64, Float64}}()
    b_elev = only(filter(b -> b.kind === :elevation, ts_wilton.branches))
    b_dimp = only(filter(b -> b.kind === :dimpled, ts_wilton.branches))
    for i in 1:121
        th = -π + 2π * (i - 1) / 120
        eta_e = b_elev.a1 * cos(th) + b_elev.a2 * cos(2 * th)
        eta_d = b_dimp.a1 * cos(th) + b_dimp.a2 * cos(2 * th)
        xk = -10.0 + 20.0 * (i - 1) / 120
        tau = clamp(abs(xk) / ts_pred02.period, 0.0, 1.0)
        kdv_n = evaluate_orbit(ts_pred02, tau)[1]
        kdv_e = sech(xk / 2)^2
        push!(wil_rows, (th, eta_e, eta_d, kdv_n, kdv_e))
    end
    measure_csv("tut_wilton_profiles", "theta,eta_elev,eta_dimp,kdv_num,kdv_exact", wil_rows)

    # 4. Tutorial 4 figure & animation: period-doubled cycle + growing BT homoclinic orbit
    tau_pd = mesh_base_grid(tc_pd_orb.mesh)
    measure_csv("tut_cycles_pd", "tau,x,y,z,w",
        [(tau_pd[i], tc_pd_orb.values[1, i], tc_pd_orb.values[2, i],
          tc_pd_orb.values[3, i], tc_pd_orb.values[4, i]) for i in eachindex(tau_pd)])

    bt_anim_rows = Vector{Tuple{Int, Float64, Float64, Float64, Float64, Float64, Float64}}()
    eps_anim = collect(range(0.05, 0.24; length = 24))
    for (fi, eps) in enumerate(eps_anim)
        pr = bt_homoclinic_predictor(tc_bt_sys, tc_bt_nf, eps; n_intervals = 28, degree = 4)
        hp = bt_to_homoclinic_problem(tc_bt_sys, pr)
        sol = solve_connecting_orbit(hp.problem, hp.guess, hp.parameter; tol = 1e-12)
        @assert sol.segment.converged
        ts_sample = range(0.0, 1.0; length = 97)
        for τ in ts_sample
            uv = evaluate_orbit(sol.segment, τ)
            push!(bt_anim_rows, (fi, eps, sol.segment.parameter, hp.params[2], τ, uv[1], uv[2]))
        end
    end
    measure_csv("tut_cycles_bt_anim", "frame,eps,alpha1,alpha2,tau,u1,u2", bt_anim_rows)

    # 5. Tutorial 5 figure & animation: 2D D₆ hexagon/roll fields + 1D snaking ladder animation
    hex_seed = first(tm_hex)
    roll_seed = first(tm_rolls)
    nx_g, ny_g = 9, 9
    u_hex_9 = reshape(hex_seed.direction, nx_g, ny_g)
    u_roll_9 = reshape(roll_seed.direction, nx_g, ny_g)
    Lx_g = 4π
    Ly_g = 4π / sqrt(3.0)
    # Periodic Fourier interpolation onto a smooth 96×96 grid covering [0, Lx] × [0, 2 Ly]
    # so physical aspect=1 is nearly square (12.57 × 14.51) with crisp regular hexagons.
    function trig_interp_2d(U, nx_out, ny_out, ny_periods)
        M, N = size(U)
        out = zeros(nx_out, ny_out)
        ks_x = [k <= M ÷ 2 ? k : k - M for k in 0:(M-1)]
        ks_y = [k <= N ÷ 2 ? k : k - N for k in 0:(N-1)]
        C = zeros(ComplexF64, M, N)
        for ix in 1:M, iy in 1:N
            c = 0.0 + 0.0im
            for jx in 0:(M-1), jy in 0:(N-1)
                c += U[jx+1, jy+1] * cis(-2π * (ks_x[ix] * jx / M + ks_y[iy] * jy / N))
            end
            C[ix, iy] = c / (M * N)
        end
        for ox in 0:(nx_out-1), oy in 0:(ny_out-1)
            v = 0.0 + 0.0im
            fx = ox / (nx_out - 1)
            fy = ny_periods * oy / (ny_out - 1)
            for ix in 1:M, iy in 1:N
                v += C[ix, iy] * cis(2π * (ks_x[ix] * fx + ks_y[iy] * fy))
            end
            out[ox+1, oy+1] = real(v)
        end
        return out
    end
    H_grid = trig_interp_2d(u_hex_9, 96, 96, 2)
    R_grid = trig_interp_2d(u_roll_9, 96, 96, 2)
    hex_rows = Vector{Tuple{Int, Int, Float64, Float64, Float64, Float64}}()
    for ix in 1:96, iy in 1:96
        push!(hex_rows, (ix, iy, Lx_g * (ix - 1) / 95, 2 * Ly_g * (iy - 1) / 95,
                         H_grid[ix, iy], R_grid[ix, iy]))
    end
    measure_csv("tut_maps_hex_2d", "ix,iy,x,y,u_hex,u_roll", hex_rows)

    x1d = tm_sh1d.metadata[:x]
    dx1d = x1d[2] - x1d[1]
    l2n(u) = sqrt(dx1d * sum(abs2, u))
    l0_pts = tm_snake.branches[:L0]
    keep_idx = unique(clamp.(round.(Int, range(1, length(l0_pts); length = 28)), 1, length(l0_pts)))
    sn_anim_rows = Vector{Tuple{Int, Float64, Float64, Float64, Float64}}()
    for (fi, idx) in enumerate(keep_idx)
        pt = l0_pts[idx]
        nrm = l2n(pt.state)
        for i in eachindex(x1d)
            push!(sn_anim_rows, (fi, pt.parameter, nrm, x1d[i], pt.state[i]))
        end
    end
    measure_csv("tut_maps_snaking_anim", "frame,r,l2norm,x,u", sn_anim_rows)
end

run_tutorial_measurements()
