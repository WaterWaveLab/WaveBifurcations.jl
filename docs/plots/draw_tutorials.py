# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
"""Plot the five tutorial diagnostic figures and five synchronized animations."""

from draw import (canvas, group, heading, limits, pair, read, sparse_ticks,
                  write, zero_line)
from style import docs, hs, np, plt
from anim_helper import fig_to_rgb, save_gif
from matplotlib.ticker import NullLocator


TILE_HEIGHT = 2.62


def tile(fig, side, cell):
    row, col = divmod(cell, side)

    def axes(y, h):
        return fig.add_axes([(col + .185) / side, (side - 1 - row + y) / side,
                             .755 / side, h / side], facecolor=hs.PAPER)

    main, track = axes(.495, .332), axes(.147, .141)
    for ax in (main, track):
        ax.tick_params(axis="both", labelsize=7.45, pad=1.7, length=2.4)
        ax.xaxis.labelpad = 1.0
        ax.yaxis.labelpad = 2.0
        sparse_ticks(ax, 4, 3 if ax is main else 2)
    return main, track


def label(ax, title, badge, color=hs.NAVY):
    ax.text(0., 1.28, title, ha="left", va="center", transform=ax.transAxes,
            color=hs.INK, fontsize=8.6)
    ax.text(1., 1.28, badge, ha="right", va="center", transform=ax.transAxes,
            color=color, fontsize=8.2,
            bbox=dict(boxstyle="round,pad=.26", fc=hs.PAPER, ec=hs.MIST, lw=.75))


def cursor(ax, abscissa, values, i, color=hs.TEAL):
    ax.plot(abscissa, values, color=hs.MIST, lw=1.3)
    ax.plot(abscissa[:i+1], values[:i+1], color=hs.NAVY, lw=1.3)
    ax.plot(abscissa[i], values[i], "o", ms=5., color=color, mec=hs.PAPER, mew=.75)
    ax.set(xlim=limits(abscissa, .045), ylim=limits(values, .18))


def frames(key, columns):
    rows = read(key, columns)
    ids = np.unique(rows.frame)
    return [group(rows, "frame", n) for n in ids]


def sequence(data, field):
    return np.array([d[field][0] for d in data])


def movie(key, count, snapshots, render, description, *, cyclic=False):
    path = docs / "figures" / (key + ".gif")
    if len(set(snapshots)) != 4 or not all(0 <= i < count for i in snapshots):
        raise ValueError(f"{key} needs four distinct measured frames")
    with plt.rc_context({"axes.labelsize": 8., "figure.facecolor": hs.PAPER,
                         "axes.facecolor": hs.PAPER}):
        for dpi in (200, 170, 145):
            fig = plt.figure(figsize=(hs.WIDTH / 2, TILE_HEIGHT), dpi=dpi, layout="none")
            rgb = []
            for i in range(count):
                fig.clear()
                render(*tile(fig, 1, 0), i)
                problems = hs.check_overlaps(fig)
                if problems:
                    raise ValueError(f"{key}, frame {i}: {problems}")
                frame = fig_to_rgb(fig)
                paper = frame[0, 0].copy()
                frame[np.all(frame >= paper - 5, axis=2)] = paper
                rgb.append(frame)
            plt.close(fig)
            save_gif(rgb, path, fps=10.5, end_hold_ms=0 if cyclic else 550,
                     max_colors=64, dither=False)
            if path.stat().st_size < 500_000:
                break
        else:
            raise ValueError(f"{key}.gif exceeds the 500 kB size limit")
        print(f"{key}.gif   {count} frames   {path.stat().st_size:,} bytes   zero overlaps")
        fig = plt.figure(figsize=(hs.WIDTH, 2 * TILE_HEIGHT), layout="none")
        for cell, i in enumerate(snapshots):
            render(*tile(fig, 2, cell), i)
        write(fig, key, description)


# ---- Five tutorial diagnostic figures ----

def tut_equilibria_cusp():
    cusp = read("equilibria_cusp_curve", "u alpha1 alpha2")
    kappa = read("equilibria_hopf_kappa", "step u1 alpha1 alpha2 kappa")
    fig, a, b = pair(3.05)

    a.plot(cusp.alpha2, cusp.alpha1, color=hs.NAVY, lw=1.55, label=r"Fold  $\mathrm{LP}$")
    a.plot(0.0, 0.0, "o", mfc="white", mec=hs.WINE, ms=5.0, mew=1.2, label=r"Cusp  $\mathrm{CP}$")
    a.set(xlabel=r"Parameter  $\alpha_2$", ylabel=r"Parameter  $\alpha_1$")
    sparse_ticks(a, 4, 4)
    heading(a, "(a)  Cusp fold curve", 2)

    zero_line(b)
    b.plot(kappa.alpha2, kappa.kappa, color=hs.NAVY, lw=1.5, label=r"$\kappa = \omega^2$")
    b.plot(0.0, 0.0, "o", mfc="white", mec=hs.OCHRE, ms=5.0, mew=1.2, label=r"BT  ($\kappa=0$)")
    b.set(xlabel=r"Parameter  $\alpha_2$", ylabel=r"Squared frequency  $\kappa$")
    sparse_ticks(b, 4, 4)
    heading(b, "(b)  BT Hopf crossing", 2)
    write(fig, "tut_equilibria_cusp",
          "Two-parameter cusp fold curve and smooth crossing of squared Hopf frequency across zero.")


def tut_normal_forms_fd_vs_ad():
    fd = read("bautin_fd_curve", "h rel_err")
    ad = read("bautin_ad_precision", "precision bautin_err bt_k02_err e_rel_err")
    fig, a, b = pair(3.1)

    a.loglog(fd.h, fd.rel_err, color=hs.WINE, lw=1.5, label="5th-order FD")
    e_f64 = max(float(group(ad, "precision", "Float64").e_rel_err[0]), 1e-16)
    a.axhline(e_f64, color=hs.NAVY, ls=hs.DASHES[1], lw=1.4, label=r"AD (floor $10^{-16}$)")
    a.set(xlabel=r"Step size  $h$", ylabel=r"Relative error on $E$", ylim=(3e-17, 1e3))
    a.yaxis.set_minor_locator(NullLocator())
    heading(a, "(a)  FD breakdown vs AD", 2, handlelength=1.1, columnspacing=.65)

    idx = np.arange(len(ad.precision))
    b.semilogy(idx, ad.bautin_err, "o-", color=hs.NAVY, mfc="white", ms=5., mew=1.15,
               lw=1.4, label=r"Bautin  $\ell_2$")
    b.semilogy(idx, ad.bt_k02_err, "s--", color=hs.TEAL, mfc="white", ms=4.8, mew=1.15,
               lw=1.3, label=r"Bazykin  $K_{02}$")
    b.set_xticks(idx)
    b.set_xticklabels([str(p) for p in ad.precision])
    b.set(xlabel=r"Precision", ylabel=r"Absolute error (floor $10^{-77}$)", ylim=(1e-79, 1e-4))
    b.yaxis.set_minor_locator(NullLocator())
    heading(b, "(b)  Arbitrary precision", 2, handlelength=1.1, columnspacing=.6)
    write(fig, "tut_normal_forms_fd_vs_ad",
          "O(h^2) fifth-order finite-difference error on E(e1^5) compared against monotonic "
          "four-precision polarized Taylor-jet automatic differentiation on Bautin l2 and Bazykin K02.")


def tut_spatial_wilton_profiles():
    w = read("tut_wilton_profiles", "theta eta_elev eta_dimp kdv_num kdv_exact")
    fig, a, b = pair(3.05)

    zero_line(a)
    a.plot(w.theta, w.eta_elev, color=hs.NAVY, lw=1.5, label="Elevation")
    a.plot(w.theta, w.eta_dimp, color=hs.WINE, ls=hs.DASHES[1], lw=1.5, label="Dimpled")
    a.set(xlabel=r"Phase  $\theta$", ylabel=r"Surface elevation  $\eta$",
          xlim=(-np.pi, np.pi), xticks=[-np.pi, 0, np.pi],
          xticklabels=[r"$-\pi$", "0", r"$\pi$"])
    sparse_ticks(a, 4, 4)
    a.set_xticks([-np.pi, 0.0, np.pi])
    a.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])
    heading(a, "(a)  1:2 Wilton ripples", 2)

    x_kdv = np.linspace(-10.0, 10.0, len(w.kdv_exact))
    b.plot(x_kdv, w.kdv_exact, color=hs.NAVY, lw=1.5, label="Exact")
    b.plot(x_kdv, w.kdv_num, "o", mfc="white", mec=hs.WINE, ms=3.5, mew=.85,
           markevery=8, label=r"$0^{2+}$ predictor")
    b.set(xlabel=r"Coordinate  $x$", ylabel=r"Profile  $u(x)$")
    sparse_ticks(b, 4, 4)
    heading(b, "(b)  KdV solitary predictor", 2)
    write(fig, "tut_spatial_wilton_profiles",
          "Left: coexisting elevation and dimpled 1:2 deep-water Wilton ripple branches. "
          "Right: exact Korteweg–de Vries solitary wave against the reversible 0²⁺ predictor.")


def tut_cycles_pd_prc():
    prc = read("cycles_prc_stuart", "tau Z1_num Z2_num Z1_exact Z2_exact dZ1_num dZ2_num id_err")
    pd = read("tut_cycles_pd", "tau x y z w")
    fig, a, b = pair(3.05)

    zero_line(a)
    a.plot(prc.tau, prc.Z1_num, color=hs.NAVY, lw=1.5, label=r"$Z_1(\tau)$")
    a.plot(prc.tau, prc.dZ1_num / (2.0 * np.pi), color=hs.WINE, ls=hs.DASHES[1], lw=1.45,
           label=r"$Z_1'(\tau)/(2\pi)$")
    a.set(xlabel=r"Phase  $\tau$", ylabel=r"Sensitivity", xlim=(0.0, 1.0))
    sparse_ticks(a, 4, 4)
    heading(a, "(a)  PRC and dPRC", 2)

    zero_line(b)
    b.plot(pd.tau, pd.z, color=hs.NAVY, lw=1.5, label=r"$z(\tau)$")
    b.plot(pd.tau, pd.w, color=hs.TEAL, ls=hs.DASHES[1], lw=1.45, label=r"$w(\tau)$")
    b.set(xlabel=r"Normalized phase  $\tau$", ylabel=r"Antiperiodic modes", xlim=(0.0, 1.0))
    sparse_ticks(b, 4, 4)
    heading(b, "(b)  Period-doubled orbit", 2)
    write(fig, "tut_cycles_pd_prc",
          "Left: continuous adjoint PRC and scaled dPRC on the Stuart–Landau cycle. "
          "Right: transverse modes of the converged period-4pi doubled orbit.")


def tut_maps_patterns():
    hx = read("tut_maps_hex_2d", "ix iy x y u_hex u_roll")
    hen = read("maps_henon_cascade", "a x1 period")
    fig, a, b = pair(3.1)

    nx = int(np.max(hx.ix))
    ny = int(np.max(hx.iy))
    X = hx.x.reshape(nx, ny)
    Y = hx.y.reshape(nx, ny)
    U = hx.u_hex.reshape(nx, ny)
    vmax = np.max(np.abs(U))
    a.contourf(X, Y, U, levels=np.linspace(-vmax, vmax, 21),
               cmap=hs.SIGNED_COLORMAP, vmin=-vmax, vmax=vmax)
    a.set(xlabel=r"Coordinate  $x$", ylabel=r"Coordinate  $y$", aspect="equal")
    sparse_ticks(a, 4, 4)
    heading(a, r"(a)  $D_6$ hexagonal pattern", align=True)

    p1 = hen[hen.period == 1]
    p2 = hen[hen.period == 2]
    b.plot(p1.a, p1.x1, color=hs.NAVY, lw=1.5, label="Period 1")
    b.plot(p2.a, p2.x1, ".", color=hs.WINE, ms=3.5, label="Period 2")
    b.set(xlabel=r"Parameter  $a$", ylabel=r"State  $x_1$")
    sparse_ticks(b, 4, 4)
    heading(b, "(b)  Hénon period doubling", 2)
    write(fig, "tut_maps_patterns",
          "Left: two-dimensional D6 hexagonal Swift–Hohenberg mode launched by Algebraic "
          "Bifurcation Equations. Right: Hénon period-one to period-two flip bifurcation.")


# ---- Five synchronized tutorial animations ----

def tut_equilibria_anim():
    data = frames("tut_equilibria_anim", "frame alpha2 kappa re1 im1 re2 im2")
    a2 = sequence(data, "alpha2")
    kap = sequence(data, "kappa")

    def render(a, b, i):
        d = data[i]
        is_hopf = kap[i] >= 0
        color = hs.NAVY if is_hopf else hs.WINE
        a.axhline(0.0, color=hs.MIST, lw=.85, ls="--", zorder=0)
        a.axvline(0.0, color=hs.MIST, lw=.85, ls="--", zorder=0)
        a.plot([d.re1[0], d.re2[0]], [d.im1[0], d.im2[0]], "o", ms=5.5,
               mfc=hs.PAPER, mec=color, mew=1.35)
        a.set(xlim=(-1.35, 1.35), ylim=(-0.92, 0.92),
              xlabel=r"$\mathrm{Re}\,\lambda$", ylabel=r"$\mathrm{Im}\,\lambda$")
        tag = "Hopf pair" if is_hopf else "Neutral"
        label(a, tag, rf"$\kappa={kap[i]:+.2f}$", color)
        zero_line(b)
        cursor(b, a2, kap, i, color)
        b.set(xlabel=r"Parameter  $\alpha_2$", ylabel=r"$\kappa$")

    n = len(data)
    mid = int(np.argmin(np.abs(kap)))
    choose = [0, max(1, mid - 2), min(n - 2, mid + 2), n - 1]
    movie("tut_equilibria_anim", n, choose, render,
          "Four key frames of the critical eigenvalues collapsing through the Bogdanov–Takens "
          "point from an imaginary Hopf pair onto a real neutral saddle pair.")


def tut_normal_forms_anim():
    data = frames("tut_normal_forms_anim", "frame alpha1 r_stable r_unstable theta x_s y_s x_u y_u")
    a1 = sequence(data, "alpha1")
    rs = sequence(data, "r_stable")

    def render(a, b, i):
        d = data[i]
        r_s, r_u = d.r_stable[0], d.r_unstable[0]
        a.axhline(0.0, color=hs.MIST, lw=.7, zorder=0)
        a.axvline(0.0, color=hs.MIST, lw=.7, zorder=0)
        a.plot(0.0, 0.0, "o", ms=3.8, mfc=hs.NAVY if a1[i] < 0 else hs.PAPER,
               mec=hs.NAVY if a1[i] < 0 else hs.WINE, mew=1.1)
        if r_s > 0:
            a.plot(d.x_s, d.y_s, color=hs.NAVY, lw=1.5)
        if r_u > 0:
            a.plot(d.x_u, d.y_u, color=hs.WINE, ls=hs.DASHES[1], lw=1.35)
        a.set(xlim=(-1.55, 1.55), ylim=(-1.05, 1.05),
              xlabel=r"$x$", ylabel=r"$y$")
        color = hs.NAVY if r_s > 0 else hs.SLATE
        label(a, "Bautin cycles", rf"$\alpha_1={a1[i]:+.2f}$", color)
        b.axvline(-0.16, color=hs.OCHRE, ls=":", lw=1.0, zorder=0)
        cursor(b, a1, rs, i, color)
        b.set(xlabel=r"Parameter  $\alpha_1$", ylabel=r"$r_{\max}$")

    n = len(data)
    choose = [2, n // 2 - 2, n - 7, n - 1]
    movie("tut_normal_forms_anim", n, choose, render,
          "Four key frames of the Bautin oscillator showing stable navy and unstable dashed wine "
          "limit cycles colliding and vanishing at the exact fold-of-cycles curve.")


def tut_spatial_wilton_anim():
    data = frames("tut_spatial_wilton_anim", "frame P re_lam im_lam x u")
    P = sequence(data, "P")
    re_l = sequence(data, "re_lam")
    ylim = limits(np.concatenate([d.u for d in data]), .12)

    def render(a, b, i):
        d = data[i]
        zero_line(a)
        a.plot(d.x, d.u, color=hs.NAVY, lw=1.45)
        a.fill_between(d.x, 0.0, d.u, color=hs.NAVY, alpha=.12, lw=0)
        a.set(xlim=(-20.0, 20.0), ylim=ylim, xlabel=r"Position  $x$", ylabel=r"$u(x)$")
        label(a, "Envelope pulse", rf"$P={P[i]:.2f}$", hs.NAVY)
        cursor(b, P, re_l, i, hs.WINE)
        b.set(xlabel=r"Parameter  $P$", ylabel=r"$\mathrm{Re}\,\lambda$")

    n = len(data)
    choose = [0, n // 3, (2 * n) // 3, n - 1]
    movie("tut_spatial_wilton_anim", n, choose, render,
          "Four key frames of the focusing Kawahara envelope solitary wave growing as P decreases "
          "below two beside the real part of the spatial eigenvalue quartet.")


def tut_cycles_bt_anim():
    data = frames("tut_cycles_bt_anim", "frame eps alpha1 alpha2 tau u1 u2")
    a1 = sequence(data, "alpha1")
    a2 = sequence(data, "alpha2")
    xlim = limits(np.concatenate([d.u1 for d in data]), .1)
    ylim = limits(np.concatenate([d.u2 for d in data]), .12)

    def render(a, b, i):
        d = data[i]
        zero_line(a)
        a.plot(d.u1, d.u2, color=hs.NAVY, lw=1.5)
        a.plot(d.u1[0], d.u2[0], "o", ms=4.2, mfc=hs.PAPER, mec=hs.WINE, mew=1.15)
        a.set(xlim=xlim, ylim=ylim, xlabel=r"$u_1$", ylabel=r"$u_2$")
        label(a, "BT homoclinic", rf"$\varepsilon={d.eps[0]:.2f}$", hs.NAVY)
        cursor(b, a2, a1, i, hs.WINE)
        b.set(xlabel=r"$\alpha_2$", ylabel=r"$\alpha_1$")

    n = len(data)
    choose = [0, n // 3, (2 * n) // 3, n - 1]
    movie("tut_cycles_bt_anim", n, choose, render,
          "Four key frames of the Bogdanov–Takens homoclinic orbit growing smoothly in phase space "
          "beside the quadratic Melnikov locus in the unfolding plane.")


def tut_maps_snaking_anim():
    data = frames("tut_maps_snaking_anim", "frame r l2norm x u")
    r_seq = sequence(data, "r")
    nrm_seq = sequence(data, "l2norm")
    ylim = limits(np.concatenate([d.u for d in data]), .12)
    xlim = (float(data[0].x[0]), float(data[0].x[-1]))

    def render(a, b, i):
        d = data[i]
        zero_line(a)
        a.plot(d.x, d.u, color=hs.NAVY, lw=1.35)
        a.set(xlim=xlim, ylim=ylim, xlabel=r"Position  $x$", ylabel=r"$u(x)$")
        label(a, r"$L_0$ snaking", rf"$r={r_seq[i]:.3f}$", hs.NAVY)
        b.plot(r_seq, nrm_seq, color=hs.MIST, lw=1.25)
        b.plot(r_seq[:i+1], nrm_seq[:i+1], color=hs.NAVY, lw=1.3)
        b.plot(r_seq[i], nrm_seq[i], "o", ms=4.8, color=hs.WINE, mec=hs.PAPER, mew=.75)
        b.set(xlim=limits(r_seq, .06), ylim=limits(nrm_seq, .12),
              xlabel=r"Parameter  $r$", ylabel=r"$\|u\|_2$")

    n = len(data)
    choose = [0, n // 3, (2 * n) // 3, n - 1]
    movie("tut_maps_snaking_anim", n, choose, render,
          "Four key frames of the one-dimensional Swift–Hohenberg localized state adding "
          "symmetric roll pairs as the continuation cursor climbs the L0 snaking ladder.")


def main():
    tut_equilibria_cusp()
    tut_normal_forms_fd_vs_ad()
    tut_spatial_wilton_profiles()
    tut_cycles_pd_prc()
    tut_maps_patterns()
    tut_equilibria_anim()
    tut_normal_forms_anim()
    tut_spatial_wilton_anim()
    tut_cycles_bt_anim()
    tut_maps_snaking_anim()


if __name__ == "__main__":
    main()
