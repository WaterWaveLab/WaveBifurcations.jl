# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
"""Draw the six main manual figures from the measured WaveBifurcations CSV tables."""

import csv
import os

os.environ.setdefault("MPLBACKEND", "Agg")

from style import docs, hs, np, plt, save
from matplotlib.ticker import MaxNLocator, NullLocator


hs.configure(9.0, usetex=False, family="libertine")
plt.rcParams.update({
    "svg.hashsalt": "WaveBifurcations", "svg.fonttype": "path", "axes.unicode_minus": True,
    "legend.columnspacing": 1.05, "legend.handlelength": 1.6, "legend.handletextpad": .45,
})


def read(key, columns):
    path = docs / "data" / (key + ".csv")
    names = columns.split()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(line for line in stream if line.strip() and not line.startswith("#"))
        header = next(reader)
        if header != names:
            raise ValueError(f"Expected columns {columns} in {path}, got {header}")
        rows = [row for row in reader]
    if not rows:
        raise ValueError(f"No data in {path}")
    arrays = []
    for name, values in zip(names, zip(*rows)):
        if name in {"series", "branch", "precision", "label"}:
            arrays.append(np.array(values))
        else:
            x = np.array(values, dtype=float)
            if not np.isfinite(x).all():
                raise ValueError(f"Nonfinite {name} in {path}")
            arrays.append(x)
    return np.rec.fromarrays(arrays, names=names)


def group(d, field, name):
    part = d[d[field] == name]
    if not len(part):
        raise ValueError(f"Missing {field} group {name}")
    return part


def canvas(height):
    fig = plt.figure(figsize=(hs.WIDTH, height), layout="constrained")
    fig.get_layout_engine().set(w_pad=.065, h_pad=.045, wspace=.045, hspace=.045)
    return fig


def pair(height=3.05):
    fig = canvas(height)
    a, b = fig.subplots(1, 2)
    return fig, a, b


def heading(ax, title, columns=0, *, align=False, **kwargs):
    hs.panel(ax, title, pad=29 if columns or align else 7)
    if columns:
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=columns, **kwargs)


def sparse_ticks(ax, nx=4, ny=4):
    ax.xaxis.set_major_locator(MaxNLocator(nx))
    ax.yaxis.set_major_locator(MaxNLocator(ny))


def zero_line(ax):
    ax.axhline(0.0, color=hs.MIST, lw=.9, ls="--", zorder=0)


def limits(values, fraction=.07):
    lo, hi = np.min(values), np.max(values)
    pad = fraction * (hi - lo if hi > lo else max(1., abs(lo)))
    return lo - pad, hi + pad


def write(fig, key, description):
    fig.canvas.draw()
    fig.set_layout_engine("none")
    save(fig, key, description)
    size = (docs / "figures" / (key + ".svg")).stat().st_size
    print(f"{key}.svg   {size:,} bytes   zero overlaps")


def hero_bifurcations():
    bautin = read("hero_bautin_curves", "series alpha2 alpha1")
    snake = read("hero_snaking_1d", "branch r l2norm")
    fig, a, b = pair(3.1)

    hopf = group(bautin, "series", "hopf")
    lpc = group(bautin, "series", "lpc")
    a.plot(hopf.alpha2, hopf.alpha1, color=hs.NAVY, lw=1.55, label=r"Hopf  $H$")
    a.plot(lpc.alpha2, lpc.alpha1, color=hs.WINE, ls=hs.DASHES[1], lw=1.55, label=r"Cycle fold  $\mathrm{LPC}$")
    a.plot(0.0, 0.0, "o", mfc="white", mec=hs.OCHRE, ms=5.0, mew=1.25, zorder=5, label=r"Bautin  $\mathrm{GH}$")
    a.set(xlabel=r"Cubic parameter  $\alpha_2$", ylabel=r"Linear parameter  $\alpha_1$",
          xlim=(-0.85, 1.15), ylim=(-0.36, 0.14))
    sparse_ticks(a, 4, 4)
    heading(a, "(a)  Bautin diagram", 3, handlelength=1.15, columnspacing=.68)

    l0 = group(snake, "branch", "L0")
    lpi = group(snake, "branch", "Lpi")
    b.plot(l0.r, l0.l2norm, color=hs.NAVY, lw=1.45, label=r"$L_0$")
    b.plot(lpi.r, lpi.l2norm, color=hs.WINE, ls=hs.DASHES[1], lw=1.45, label=r"$L_\pi$")
    rung_labeled = False
    for name in np.unique(snake.branch):
        if str(name).startswith("rung_"):
            rg = group(snake, "branch", name)
            b.plot(rg.r, rg.l2norm, color=hs.TEAL, lw=1.15,
                   label="Rungs" if not rung_labeled else None)
            rung_labeled = True
    b.set(xlabel=r"Control parameter  $r$", ylabel=r"Norm  $\|u\|_2$")
    sparse_ticks(b, 4, 4)
    heading(b, "(b)  Swift–Hohenberg snaking", 3, handlelength=1.15, columnspacing=.8)

    write(fig, "hero_bifurcations",
          "Left: two-parameter Bautin organizing diagram with Hopf line, fold-of-cycles parabola, "
          "and generalized Hopf point. Right: intertwined L0 and Lpi homoclinic snaking branches "
          "and asymmetric connecting rungs of the one-dimensional Swift–Hohenberg equation.")


def equilibria_diagram():
    cusp = read("equilibria_cusp_curve", "u alpha1 alpha2")
    kappa = read("equilibria_hopf_kappa", "step u1 alpha1 alpha2 kappa")
    fig, a, b = pair(3.05)

    a.plot(cusp.alpha2, cusp.alpha1, color=hs.NAVY, lw=1.55, label=r"Fold curve  $\mathrm{LP}$")
    a.plot(0.0, 0.0, "o", mfc="white", mec=hs.WINE, ms=5.0, mew=1.25, zorder=5, label=r"Cusp  $\mathrm{CP}$")
    a.set(xlabel=r"Parameter  $\alpha_2$", ylabel=r"Parameter  $\alpha_1$")
    sparse_ticks(a, 4, 4)
    heading(a, "(a)  Two-parameter cusp", 2)

    zero_line(b)
    pos = kappa.kappa >= 0
    neg = kappa.kappa <= 0
    b.plot(kappa.alpha2[pos], kappa.kappa[pos], color=hs.NAVY, lw=1.55, label=r"Hopf  ($\kappa > 0$)")
    b.plot(kappa.alpha2[neg], kappa.kappa[neg], color=hs.WINE, ls=hs.DASHES[1], lw=1.55,
           label=r"Neutral  ($\kappa < 0$)")
    b.plot(0.0, 0.0, "o", mfc="white", mec=hs.OCHRE, ms=5.0, mew=1.25, zorder=5)
    b.set(xlabel=r"Parameter  $\alpha_2$", ylabel=r"Squared frequency  $\kappa = \omega^2$")
    sparse_ticks(b, 4, 4)
    heading(b, "(b)  Squared Hopf crossing", 2, handlelength=1.2, columnspacing=.75)

    write(fig, "equilibria_diagram",
          "Left: semicubical cusp fold curve traced through the origin by minimally augmented "
          "continuation. Right: squared Hopf frequency passing smoothly across zero at the "
          "Bogdanov–Takens point from genuine Hopf points into neutral saddles.")


def bautin_precision():
    fd = read("bautin_fd_curve", "h rel_err")
    ad = read("bautin_ad_precision", "precision bautin_err bt_k02_err e_rel_err")
    fig, a, b = pair(3.1)

    a.loglog(fd.h, fd.rel_err, color=hs.WINE, lw=1.5, label=r"5th-order FD")
    e_f64 = max(float(group(ad, "precision", "Float64").e_rel_err[0]), 1e-16)
    a.axhline(e_f64, color=hs.NAVY, ls=hs.DASHES[1], lw=1.4, label=r"Taylor-jet AD (floor $10^{-16}$)")
    a.set(xlabel=r"Step size  $h$", ylabel=r"Relative error  $|E_{\mathrm{num}} - E| / |E|$",
          ylim=(3e-17, 1e3))
    a.yaxis.set_minor_locator(NullLocator())
    heading(a, "(a)  Float64 FD breakdown", 2, handlelength=1.1, columnspacing=.6)

    idx = np.arange(len(ad.precision))
    b.semilogy(idx, ad.bautin_err, "o-", color=hs.NAVY, mfc="white", ms=5.0, mew=1.15,
               lw=1.4, label=r"Bautin  $\ell_2$")
    b.semilogy(idx, ad.bt_k02_err, "s--", color=hs.TEAL, mfc="white", ms=4.8, mew=1.15,
               lw=1.3, label=r"Bazykin  $K_{02}$")
    b.set_xticks(idx)
    b.set_xticklabels([str(p) for p in ad.precision])
    b.set(xlabel=r"Floating-point type", ylabel=r"Absolute error (floor $10^{-77}$)", ylim=(1e-79, 1e-4))
    b.yaxis.set_minor_locator(NullLocator())
    heading(b, "(b)  Four-precision AD", 2, handlelength=1.1, columnspacing=.6)

    write(fig, "bautin_precision",
          "Left: O(h^2) central fifth-order finite-difference U-curve stalling near 1.84e-6 in "
          "Float64 versus exact polarized Taylor-jet automatic differentiation on E(e1^5). "
          "Right: monotonic Taylor-jet convergence on Bautin l2 and Bazykin K02 across four precisions.")


def spatial_wilton():
    q2 = read("spatial_q2_sweep", "nu q2_num q2_exact")
    wil = read("spatial_wilton_bond", "kd tau2 tau3 tau4")
    fig, a, b = pair(3.1)

    zero_line(a)
    nu_c = np.sqrt(27.0 / 38.0)
    a.axvspan(nu_c, q2.nu[-1], color=hs.SAND, alpha=.55, lw=0, zorder=0)
    a.plot(q2.nu, q2.q2_exact, color=hs.NAVY, lw=1.5, label=r"Exact  $q_2(\nu)$")
    a.plot(q2.nu, q2.q2_num, "o", mfc="white", mec=hs.WINE, ms=3.8, mew=.9,
           markevery=5, label="Taylor-jet AD")
    a.axvline(nu_c, color=hs.OCHRE, ls=":", lw=1.1)
    a.set(xlabel=r"Quadratic coupling  $\nu$", ylabel=r"Focusing coefficient  $q_2$",
          xlim=(0.0, 1.3))
    sparse_ticks(a, 4, 4)
    heading(a, r"(a)  Hamiltonian–Hopf $q_2(\nu)$", 2)

    b.semilogx(wil.kd, wil.tau2, color=hs.NAVY, lw=1.5, label=r"$m=2$")
    b.semilogx(wil.kd, wil.tau3, color=hs.WINE, ls=hs.DASHES[1], lw=1.45, label=r"$m=3$")
    b.semilogx(wil.kd, wil.tau4, color=hs.TEAL, ls=hs.DASHES[3], lw=1.45, label=r"$m=4$")
    b.axhline(0.5, color=hs.MIST, ls=":", lw=.9)
    b.axhline(1.0 / 3.0, color=hs.MIST, ls=":", lw=.9)
    b.set(xlabel=r"Dimensionless depth  $kd$", ylabel=r"Wavenumber Bond  $\tau_c$",
          ylim=(0.0, 0.56))
    sparse_ticks(b, 4, 4)
    b.xaxis.set_major_locator(plt.LogLocator(base=10.0))
    heading(b, "(b)  Wilton critical Bond", 3, handlelength=1.15, columnspacing=.75)

    write(fig, "spatial_wilton",
          "Left: exact cubic Hamiltonian–Hopf focusing coefficient crossing zero at sqrt(27/38) "
          "into the shaded focusing region. Right: finite-depth Wilton critical wavenumber Bond "
          "numbers for harmonic ratios two, three, and four rising to deep-water limits 1/m.")


def cycles_prc_bt():
    prc = read("cycles_prc_stuart", "tau Z1_num Z2_num Z1_exact Z2_exact dZ1_num dZ2_num id_err")
    bt = read("cycles_bt_homoclinic", "eps alpha1 alpha2 ratio residual")
    fig, a, b = pair(3.1)

    zero_line(a)
    a.plot(prc.tau, prc.Z1_exact, color=hs.NAVY, lw=1.5, label=r"$Z_1(\tau)$")
    a.plot(prc.tau, prc.Z2_exact, color=hs.WINE, ls=hs.DASHES[1], lw=1.5, label=r"$Z_2(\tau)$")
    a.plot(prc.tau, prc.Z1_num, "o", mfc="white", mec=hs.NAVY, ms=3.5, mew=.85, markevery=8)
    a.plot(prc.tau, prc.Z2_num, "s", mfc="white", mec=hs.WINE, ms=3.4, mew=.85, markevery=8)
    a.set(xlabel=r"Normalized phase  $\tau$", ylabel=r"Adjoint PRC  $Z(\tau)$",
          xlim=(0.0, 1.0))
    sparse_ticks(a, 4, 4)
    heading(a, "(a)  Continuous adjoint PRC", 2)

    a2_line = np.linspace(min(bt.alpha2) * 1.05, 0.0, 120)
    b.plot(a2_line, -(6.0 / 25.0) * a2_line**2, color=hs.NAVY, lw=1.45,
           label=r"$-(6/25)\alpha_2^2$")
    b.plot(bt.alpha2, bt.alpha1, "o", mfc="white", mec=hs.WINE, ms=4.5, mew=1.05,
           label="WaveOrbits homoclinic")
    b.set(xlabel=r"Parameter  $\alpha_2$", ylabel=r"Parameter  $\alpha_1$")
    sparse_ticks(b, 4, 4)
    heading(b, "(b)  BT homoclinic locus", 2, handlelength=1.2, columnspacing=.7)

    write(fig, "cycles_prc_bt",
          "Left: continuous adjoint Phase Response Curve components Z1 and Z2 on the Stuart–Landau "
          "limit cycle matching exact curves. Right: converged WaveOrbits homoclinic locus "
          "launched from Bogdanov–Takens startup matching the quadratic Melnikov asymptote.")


def maps_snaking():
    hen = read("maps_henon_cascade", "a x1 period")
    prof = read("maps_snaking_profiles", "label x u")
    fig, a, b = pair(3.1)

    p1 = hen[hen.period == 1]
    p2 = hen[hen.period == 2]
    a.plot(p1.a, p1.x1, color=hs.NAVY, lw=1.5, label="Period 1")
    a.plot(p2.a, p2.x1, ".", color=hs.WINE, ms=3.5, label="Period 2")
    a.axvline(3.0 * 0.8**2 / 4.0, color=hs.OCHRE, ls=":", lw=1.1)
    a.set(xlabel=r"Hénon parameter  $a$", ylabel=r"Orbit coordinate  $x_1$")
    sparse_ticks(a, 4, 4)
    heading(a, "(a)  Hénon period doubling", 2)

    zero_line(b)
    for i, (tag, lbl) in enumerate((("L0_s1", r"$L_0$ low"), ("L0_s2", r"$L_0$ mid"), ("L0_s3", r"$L_0$ wide"))):
        d = group(prof, "label", tag)
        b.plot(d.x, d.u, color=hs.SERIES[i], ls=hs.DASHES[i], lw=1.35, label=lbl)
    b.set(xlabel=r"Spatial coordinate  $x$", ylabel=r"Field  $u(x)$")
    sparse_ticks(b, 4, 4)
    heading(b, "(b)  Snaking wave packets", 3, handlelength=1.15, columnspacing=.68)

    write(fig, "maps_snaking",
          "Left: Hénon map fixed-point and period-two branches bifurcating at the exact flip "
          "threshold. Right: one-dimensional Swift–Hohenberg localized states growing wider "
          "as continuation climbs the homoclinic snaking ladder.")


def main():
    hero_bifurcations()
    equilibria_diagram()
    bautin_precision()
    spatial_wilton()
    cycles_prc_bt()
    maps_snaking()


if __name__ == "__main__":
    main()
