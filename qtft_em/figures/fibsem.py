"""The FIB-SEM figure set, the same for hek_fibsem and neuron_fibsem.

Every panel function draws one axes from a list of datasets (the experiment and 0…n simulation runs, see
qtft_em.datasets), so the same function shows the reference alone, one run or several runs. FIGURES lists the
panels in report order: (name, title, caption, function). A new figure = one function + one line in FIGURES.
"""

from __future__ import annotations

import numpy as np

from ..style import GUIDE_LW
from . import peak_labels, peak_x

QT_SHELL_NM = 42.0          # Qt shell diameter: dotted reference line in the distance plots
MS = 3                      # scatter marker area (pt²)
TICK_FS = 5                 # size-class tick labels (panel a): six classes side by side


# ------------------------------------------------------------------------------------------------ helpers
def _step_hist(ax, values, bins, d):
    """Histogram as the fraction of all values per bin (sums to 1 over the full range), step line."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return
    h, e = np.histogram(values, bins=bins)
    ax.stairs(h / len(values), e, color=d.color, lw=0.8, label=d.label)
    return peak_x(0.5 * (e[1:] + e[:-1]), h)


def _shell_line(ax):
    ax.axvline(QT_SHELL_NM, color="0.5", ls=":", lw=GUIDE_LW)


def _legend(ax, ds):
    if len(ds) > 1:
        ax.legend(loc="best", handlelength=1.2)


def _min_n(d):
    """Smallest agglomerate of the trend fits (settings of an analysis; a loaded result has the default)."""
    from ..metrics_3d import DF_MIN_N
    return d.res.get("settings", {}).get("df_min_n", DF_MIN_N)


def _trend(d, q):
    """The fitted trend q ('nu', 'tau', 'beta') of a dataset from its fractal table, or None."""
    fr = d.res.get("fractal")
    if fr is None or "quantity" not in fr or q not in set(fr["quantity"]):
        return None
    row = fr.set_index("quantity").loc[q]
    return row if np.isfinite(row["value"]) else None


def _trend_label(sym, row):
    lo, hi = row.get("ci_lo", np.nan), row.get("ci_hi", np.nan)
    ci = f" ({lo:.2f}, {hi:.2f})" if np.isfinite(lo) and np.isfinite(hi) else ""
    return f"{sym} = {row['value']:.2f}{ci}".replace("-", "−")


def _fit_legend(ax, lines):
    if lines:
        ax.legend(handles=lines, loc="best", handlelength=1.2)


def _table(d):
    t = d.res["table"]
    if "excluded_geometry" in t.columns:
        t = t[~t["excluded_geometry"].astype(bool)]
    return t


# ------------------------------------------------------------------------------------------------ panels
SIZE_CLASSES = [(1, 1), (2, 4), (5, 10), (11, 20), (21, 50), (51, None)]     # Qt per linked group (panel a)
HEK_SIZE_CLASSES = [(1, 1), (2, 4), (5, 50), (51, 200), (201, 1000), (1001, None)]   # HEK: most Qt in large groups
MODE_SIZE_CLASSES = {"hek_fibsem": HEK_SIZE_CLASSES}                         # other modes: SIZE_CLASSES


def class_label(lo, hi):
    return f"{lo}+" if hi is None else (str(lo) if lo == hi else f"{lo}–{hi}")


def size_class_shares(d, classes=SIZE_CLASSES) -> list[float]:
    """Share of all Qt in linked groups of each size class: isolated and groups of 2–4 from the key values, the
    agglomerates (≥ 5 Qt, after the giant split) from the size distribution. classes start with (1, 1), (2, 4)."""
    if list(classes[:2]) != [(1, 1), (2, 4)] or classes[2][0] != 5:
        raise ValueError("size classes must start with (1, 1), (2, 4) and then 5")
    kv, sd = d.res["key_values"], d.res["size_distribution"]
    n = kv.get("n_qt") or 0
    if not n:
        return [0.0] * len(classes)
    out = [kv.get("frac_isolated") or 0.0, kv.get("frac_small_groups") or 0.0]
    qt = sd["n_qt"].to_numpy() * sd["n_agglomerates"].to_numpy() if len(sd) else np.zeros(0)
    size = sd["n_qt"].to_numpy() if len(sd) else np.zeros(0)
    for lo, hi in classes[2:]:
        sel = (size >= lo) & (size <= (np.inf if hi is None else hi))
        out.append(float(qt[sel].sum()) / n)
    return out


def p_agglomeration(ax, ds, classes=SIZE_CLASSES):
    """Share of the Qt in linked groups of each size class: one bar group per class."""
    w = 0.8 / max(1, len(ds))
    for k, d in enumerate(ds):
        x = np.arange(len(classes)) + (k - (len(ds) - 1) / 2) * w
        ax.bar(x, [100 * v for v in size_class_shares(d, classes)], width=w, color=d.color, label=d.label)
    names = [class_label(*c) for c in classes]
    names = [n.replace("–", "–\n") if len(n) > 5 else n for n in names]     # 201–1000 over two lines
    ax.set_xticks(range(len(classes)), names, fontsize=TICK_FS, linespacing=0.9)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlabel("Qt in the linked group")
    ax.set_ylabel("Qt (%)")
    _legend(ax, ds)


def p_size_distribution(ax, ds):
    """Fraction of agglomerates with at least k Qt (step line, as the SEM), dashed: the fitted power-law tail."""
    from ..fits import tail_ccdf
    lines = []
    for d in ds:
        v = np.sort(_table(d)["n_qt"].to_numpy(float))
        if not len(v):
            continue
        ax.step(v, 1 - np.arange(len(v)) / len(v), where="post", color=d.color, lw=0.8, label=d.label)
        row = _trend(d, "tau")
        if row is not None:
            kmin = int(row["kmin"])
            k, f = tail_ccdf(kmin, row["value"], v.max(), (v >= kmin).mean())
            lines += ax.plot(k, f, color=d.color, lw=GUIDE_LW, ls="--", label=_trend_label("$\\tau$", row))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("agglomerate size $k$ (Qt)")
    ax.set_ylabel("fraction of agglomerates ≥ $k$")
    _fit_legend(ax, lines)


def p_nn_all(ax, ds):
    peaks = []
    for d in ds:
        if "nn_all" in d.res:
            peaks.append((_step_hist(ax, d.res["nn_all"], np.arange(0, 305, 5.0), d), d.color))
    _shell_line(ax)
    ax.set_xlim(0, 300)
    peak_labels(ax, peaks)
    ax.set_xlabel("nearest Qt, all Qt (nm)")
    ax.set_ylabel("fraction of Qt per bin")
    _legend(ax, ds)


def p_nn_inside(ax, ds):
    peaks = [(_step_hist(ax, d.res["nn_pooled"], np.arange(0, 101, 2.0), d), d.color) for d in ds]
    _shell_line(ax)
    ax.set_xlim(0, 100)
    peak_labels(ax, peaks)
    ax.set_xlabel("nearest Qt in the agglomerate (nm)")
    ax.set_ylabel("fraction of Qt per bin")
    _legend(ax, ds)


def _power_curve(ax, d, row, x, min_n):
    """Dashed y = e^intercept x^value over the fitted range (x >= min_n) in the dataset's colour."""
    x = np.asarray(x, float)
    x = x[x >= min_n]
    if len(x) < 2:
        return []
    xs = np.geomspace(x.min(), x.max(), 40)
    return ax.plot(xs, np.exp(row["intercept"]) * xs ** row["value"], color=d.color, lw=GUIDE_LW, ls="--")


def p_rg_vs_n(ax, ds):
    """Radius of gyration against agglomerate size, logarithmic size axis, linear R_g axis; dashed: R_g = a N^nu
    (agglomerates with N >= df_min_n)."""
    lines = []
    for d in ds:
        t = _table(d).dropna(subset=["Rg_nm"])
        ax.scatter(t["n_qt"], t["Rg_nm"], s=MS, color=d.color, lw=0, label=d.label)
        row = _trend(d, "nu")
        if row is not None:
            for ln in _power_curve(ax, d, row, t["n_qt"], _min_n(d)):
                ln.set_label(_trend_label("$\\nu$", row))
                lines.append(ln)
    ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Qt per agglomerate")
    ax.set_ylabel("$R_\\mathrm{g}$ (nm)")
    _fit_legend(ax, lines)


def p_rg_vs_n_fit(ax, ds):
    """N against Rg, log-log, with the D_f fit (agglomerates with N >= 10)."""
    for d in ds:
        t = _table(d).dropna(subset=["Rg_nm"])
        ax.scatter(t["Rg_nm"], t["n_qt"], s=MS, color=d.color, lw=0, label=d.label)
        fr = d.res["fractal"].set_index("quantity")
        if "D_f" in fr.index and np.isfinite(fr.loc["D_f", "value"]):
            big = t[t["n_qt"] >= 10]
            if len(big) >= 2:
                Df = fr.loc["D_f", "value"]
                c0 = np.log(big["n_qt"]).mean() - Df * np.log(big["Rg_nm"]).mean()
                x = np.array([big["Rg_nm"].min(), big["Rg_nm"].max()])
                ax.plot(x, np.exp(c0) * x**Df, color=d.color, lw=GUIDE_LW, ls="--",
                        label=f"$D_\\mathrm{{f}}$ = {Df:.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("$R_\\mathrm{g}$ (nm)")
    ax.set_ylabel("Qt per agglomerate")
    ax.legend(loc="upper left", handlelength=1.2)


def p_kappa2(ax, ds):
    for d in ds:
        _step_hist(ax, _table(d)["kappa2"].dropna(), np.linspace(0, 1, 21), d)
    ax.set_xlim(0, 1)
    ax.set_xlabel("shape anisotropy $\\kappa^2$")
    ax.set_ylabel("fraction of agglomerates")
    _legend(ax, ds)


def p_axis_ratios(ax, ds):
    for d in ds:
        t = _table(d).dropna(subset=["axis_ba"])
        ax.scatter(t["axis_ba"], t["axis_ca"], s=MS, color=d.color, lw=0, label=d.label)
    ax.plot([0, 1], [0, 1], color="0.5", ls="--", lw=GUIDE_LW)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("b/a")
    ax.set_ylabel("c/a")
    _legend(ax, ds)


def p_packing(ax, ds):
    """Packing fraction against agglomerate size; dashed: c N^beta (N >= df_min_n); legend: beta and the value
    1 - 3/D_f a fractal of the fitted D_f would have."""
    lines = []
    for d in ds:
        t = _table(d).dropna(subset=["packing_fraction"])
        ax.scatter(t["n_qt"], t["packing_fraction"], s=MS, color=d.color, lw=0, label=d.label)
        row, nu = _trend(d, "beta"), _trend(d, "nu")
        if row is not None:
            exp = f", 1 − 3/$D_\\mathrm{{f}}$ = {1 - 3 * nu['value']:.2f}" if nu is not None else ""
            for ln in _power_curve(ax, d, row, t["n_qt"], _min_n(d)):
                ln.set_label(_trend_label("$\\beta$", row) + exp)
                lines.append(ln)
    ax.set_xscale("log")
    ax.set_xlabel("Qt per agglomerate")
    ax.set_ylabel("packing fraction")
    _fit_legend(ax, lines)


def p_pair_correlation(ax, ds):
    for d in ds:
        ax.plot(d.res["gr_r_nm"], d.res["gr"], color=d.color, lw=0.8, label=d.label)
    _shell_line(ax)
    ax.axhline(1, color="0.5", ls="--", lw=GUIDE_LW)
    ax.set_xlim(left=0)
    peak_labels(ax, [(peak_x(d.res["gr_r_nm"], d.res["gr"]), d.color) for d in ds])
    ax.set_xlabel("$r$ (nm)")
    ax.set_ylabel("$g(r)$ in agglomerates")
    _legend(ax, ds)


def _within(ax, ds, key, ylabel, sym):
    for d in ds:
        c = d.res.get(key)
        if c is None:
            continue
        R = d.res["R"]
        ax.plot(R, c["curve"], color=d.color, lw=0.8, label=d.label)
        m = np.asarray(c["fit_mask"], bool)
        if m.sum() >= 2 and np.isfinite(c["slope"]):
            y = c["curve"][m]
            c0 = np.log(y).mean() - c["slope"] * np.log(R[m]).mean()
            ax.plot(R[m], np.exp(c0) * R[m] ** c["slope"], color=d.color, ls="--", lw=GUIDE_LW,
                    label=f"${sym}$ = {c['slope']:.2f}")
        else:
            ax.plot([], [], color=d.color, ls="--", lw=GUIDE_LW, label=f"${sym}$: no scaling range")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("$R$ (nm)")
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left", handlelength=1.2)


def _slope(ax, ds, key, ylabel):
    for d in ds:
        c = d.res.get(key)
        if c is not None and np.asarray(c["fit_mask"], bool).sum() >= 2 and np.isfinite(c["slope"]):
            Rm = np.asarray(d.res["R"])[np.asarray(c["fit_mask"], bool)]      # the fit window at the fitted slope
            ax.plot([Rm.min(), Rm.max()], [c["slope"]] * 2, color=d.color, lw=3, alpha=0.35, solid_capstyle="butt")
        if c is not None:
            ax.plot(d.res["R"], c["local_slope"], color=d.color, lw=0.8, label=d.label)
    ax.axhline(3, color="0.5", ls=":", lw=GUIDE_LW)
    ax.set_xscale("log")
    ax.set_ylim(0, 4)
    ax.set_xlabel("$R$ (nm)")
    ax.set_ylabel(ylabel)
    _legend(ax, ds)


def p_neighbours(ax, ds):
    _within(ax, ds, "neighbours", "neighbours within $R$, $\\langle N(R)\\rangle$", "d_\\mathrm{n}")


def p_neighbours_slope(ax, ds):
    _slope(ax, ds, "neighbours", "local slope d log $N$ / d log $R$")


def p_volume(ax, ds):
    _within(ax, ds, "volume", "volume within $R$, $\\langle M(R)\\rangle$ (nm$^3$)", "d_\\mathrm{m}")


def p_volume_slope(ax, ds):
    _slope(ax, ds, "volume", "local slope d log $M$ / d log $R$")


# ------------------------------------------------------------------------------------------------ registry
def agglomeration_caption(classes) -> str:
    names = [class_label(*c) for c in classes]
    names[0] += " (isolated)"
    if classes[-1][1] is None:
        names[-1] = f"more than {classes[-1][0] - 1}"
    return (f"Share of all Qt in linked groups (centres ≤ 75 nm apart) of {', '.join(names[:-1])} and {names[-1]} Qt; "
            "agglomerates are the groups of ≥ 5 Qt (after the split of giant agglomerates).")


FIGURES = [
    ("agglomeration", "Qt per group size", agglomeration_caption(SIZE_CLASSES), p_agglomeration),
    ("size_distribution", "agglomerate sizes",
     "Fraction of agglomerates with at least k Qt (log-log); dashed: power-law tail P(k) ~ k^−τ fitted by maximum "
     "likelihood from k_min on (k_min where the fit matches the data best, Clauset et al. 2009); in brackets the "
     "95 % interval (simulation: replicas resampled; EM: agglomerates); fitted only if ≥ 10 agglomerates in the "
     "tail span ≥ 3× in size.", p_size_distribution),
    ("nn_all", "nearest neighbour, all Qt",
     "Distance of every Qt to the nearest other Qt (fraction per 5 nm bin); label: peak (bin centre). Dotted: Qt "
     "shell diameter 42 nm.", p_nn_all),
    ("nn_inside", "nearest neighbour in agglomerates",
     "Distance of every Qt to the nearest Qt of the same agglomerate, agglomerates with ≥ 6 Qt (fraction per 2 nm "
     "bin); label: peak (bin centre). Dotted: Qt shell diameter 42 nm.", p_nn_inside),
    ("rg_vs_n", "radius of gyration",
     "Radius of gyration (root-mean-square distance of the Qt centres from their centroid) against the number of "
     "Qt of every agglomerate (logarithmic Qt axis, linear R_g axis); dashed: R_g = a N^ν fitted (log R_g on "
     "log N) to agglomerates with ≥ 10 Qt, D_f = 1/ν; in brackets the 95 % interval.", p_rg_vs_n),
    ("rg_vs_n_fractal", "fractal dimension",
     "Qt per agglomerate against the radius of gyration (log-log); dashed: N ~ R_g^D_f, D_f = 1/ν from the fit "
     "of R_g = a N^ν to agglomerates with ≥ 10 Qt.", p_rg_vs_n_fit),
    ("kappa2", "shape anisotropy",
     "Relative shape anisotropy κ² of the gyration tensor of the Qt centres (0 sphere, 1 line), agglomerates "
     "with ≥ 10 Qt (fraction per bin of 0.05).", p_kappa2),
    ("axis_ratios", "axis ratios",
     "Principal axis ratios c/a against b/a of the gyration tensor, agglomerates with ≥ 10 Qt; (1, 1) spherical, "
     "dashed b/a = c/a (prolate).", p_axis_ratios),
    ("packing", "packing fraction",
     "Volume of 55 nm spheres / convex hull around the particles, agglomerates with ≥ 10 Qt; dashed: c N^β "
     "fitted on logs; a fractal of dimension D_f has β = 1 − 3/D_f (given for the fitted D_f).", p_packing),
    ("pair_correlation", "pair correlation",
     "g(r) inside agglomerates with ≥ 10 Qt, density = N / hull volume of the centres, pooled. Dotted: 42 nm; "
     "dashed: g = 1; label: peak. Finite size pulls g below 1 at large r.", p_pair_correlation),
    ("neighbours_within_radius", "neighbours within radius",
     "Mean number of other Qt centres within R of a Qt centre, agglomerates with ≥ 10 Qt; dashed: power-law fit "
     "(slope d_n) over the fit window of each dataset: between 2 × its nearest-neighbour peak and 2 × the median "
     "R_g of these agglomerates, the widest stretch spanning ≥ 1.7× in R whose local slope stays within ±0.25; "
     "without such a stretch the agglomerates are too small for a scaling range and d_n is not given.",
     p_neighbours),
    ("neighbours_local_slope", "neighbours: local slope",
     "Local slope of <N(R)>; bar: the fit window at the fitted d_n; dotted: 3 (space-filling).",
     p_neighbours_slope),
    ("volume_within_radius", "volume within radius",
     "Mean occupied volume (segmented voxels; simulation: 55 nm spheres on the same 4 nm grid) within R of a Qt "
     "centre, agglomerates with ≥ 10 Qt; dashed: power-law fit (slope d_m) over the fit window, chosen as for d_n.",
     p_volume),
    ("volume_local_slope", "volume: local slope",
     "Local slope of <M(R)>; bar: the fit window at the fitted d_m; dotted: 3.", p_volume_slope),
]


# key values on the cover page of a report: (key, label, format)
KEY_ROWS = [
    ("n_qt", "Qt", "d"),
    ("n_agglomerates", "agglomerates (≥ 5 Qt, 75 nm)", "d"),
    ("frac_agglomerated", "share of Qt agglomerated", ".3f"),
    ("frac_small_groups", "share of Qt in groups of 2–4", ".3f"),
    ("frac_isolated", "share of Qt isolated", ".3f"),
    ("largest_agglomerate_qt", "largest agglomerate (Qt)", "d"),
    ("median_agglomerate_qt", "median agglomerate (Qt)", ".0f"),
    ("nn_all_median_nm", "nearest Qt, all Qt, median (nm)", ".1f"),
    ("nn_median_nm", "nearest Qt in agglomerates, median (nm)", ".1f"),
    ("nn_peak_nm", "nearest Qt in agglomerates, peak (nm)", ".0f"),
    ("gr_peak_nm", "g(r) peak (nm)", ".0f"),
    ("median_kappa2", "κ², median", ".3f"),
    ("median_axis_ba", "b/a, median", ".3f"),
    ("median_axis_ca", "c/a, median", ".3f"),
    ("Df", "D_f", ".2f"),
    ("Df_err_stat", "D_f error", ".2f"),
    ("dn", "d_n", ".2f"),
    ("dn_fit_R_nm", "d_n fit range (nm)", ".0f"),
    ("dm", "d_m", ".2f"),
    ("dm_fit_R_nm", "d_m fit range (nm)", ".0f"),
    ("n_agglomerates_touches_border", "agglomerates at the volume border", "d"),
]


def figures(mode: str) -> list:
    """FIGURES of a FIB-SEM mode: panel a with the size classes of the mode (MODE_SIZE_CLASSES, else SIZE_CLASSES)."""
    classes = MODE_SIZE_CLASSES.get(mode)
    if classes is None:
        return list(FIGURES)

    def p_agglomeration_mode(ax, ds):
        p_agglomeration(ax, ds, classes)
    return [(n, t, agglomeration_caption(classes), p_agglomeration_mode) if n == "agglomeration" else (n, t, c, f)
            for n, t, c, f in FIGURES]
