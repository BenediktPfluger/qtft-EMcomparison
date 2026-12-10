"""The SEM figure set (mode neuron_sem): the SEM reference and 0…n simulation runs (virtual sections) in one plot.

Ported from notebook 04a (figures C02–C10); every panel is drawn on its own, so it can show any number of runs. A
dataset is a dict of modes.neuron_sem (load_reference_dataset / process_run): FOVs with their resampling unit (SEM:
cell; simulation: replica, or block of sections with fewer than 5 replicas), agglomerates, Qt or detections, per-FOV
arrays. FIGURES lists the panels in report order: (name, title, caption, function). A new figure = one function + one
line in FIGURES.
"""

from __future__ import annotations

import numpy as np

from ..style import BAND_ALPHA, GUIDE_LW
from . import peak_labels, peak_x

MS = 3
N_BAND = 2000


def _s(ds):
    return ds[0].res["settings"].sem


def _legend(ax, ds, **kw):
    if len(ds) > 1:
        ax.legend(handlelength=1.2, **kw)


def _per_unit(d, name):
    """Sum of a per-FOV array over the FOVs of each unit: {unit: array}."""
    F, arr = d.res["F"], d.res["arrays"][name]
    out = {}
    for u, idx in F.groupby("unit").indices.items():
        out[u] = arr[idx].sum(0)
    return out


def unit_curve(num, den, band=True, seed=0):
    """Pooled ratio Σ num / Σ den over units and its 95 % band from resampling the units: (pooled, lo, hi); lo and hi
    are None without a band (band=False or fewer than 5 units), the whole result None without units."""
    keys = [k for k in num if np.all(np.asarray(den[k]) > 0)]
    if not keys:
        return None
    N = np.array([num[k] for k in keys], float)
    D = np.array([np.broadcast_to(den[k], N.shape[1:]) for k in keys], float)
    pooled = N.sum(0) / D.sum(0)
    if not band or len(keys) < 5:
        return pooled, None, None
    idx = np.random.default_rng(seed).integers(0, len(keys), (N_BAND, len(keys)))
    bs = N[idx].sum(1) / D[idx].sum(1)
    return pooled, np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)


def _unit_curve(ax, X, num, den, colour, label=None, ls="-", band=True, seed=0):
    """unit_curve drawn into ax; returns the pooled curve (None without units)."""
    res = unit_curve(num, den, band, seed)
    if res is None:
        return None
    pooled, lo, hi = res
    ax.plot(X, pooled, color=colour, lw=0.8 if ls == "-" else GUIDE_LW, ls=ls, label=label)
    if lo is not None:
        ax.fill_between(X, lo, hi, color=colour, alpha=BAND_ALPHA, lw=0)
    return pooled


def _shape(d):
    CL = d.res["CL"]
    return CL[CL.used_for_shape.astype(bool)]


def _ecdf(ax, v, d):
    v = np.sort(np.asarray(v, float)[np.isfinite(np.asarray(v, float))])
    if len(v):
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=d.color, lw=0.8, label=d.label)


# ------------------------------------------------------------------------------------------------ strip panels
def _strip(ax, ds, col, ylabel):
    """One column of dots per group: SEM FOVs, SEM cells, then the FOVs of every run; bar = median."""
    from ..statistics import unit_ci
    s = _s(ds)
    groups = []
    for d in ds:
        if d.is_experiment:
            groups.append(("SEM\nFOVs", d.res["F"][col], d.res["F"].unit, d.color, 0.35))
            if d.res.get("C") is not None and col in d.res["C"]:
                groups.append(("SEM\ncells", d.res["C"][col], d.res["C"].cell_id, d.color, 0.9))
        else:
            groups.append((d.label.replace("_", "\n") if len(d.label) > 10 else d.label, d.res["F"][col],
                           d.res["F"].unit, d.color, 0.35))
    for i, (lab, v, u, colour, alpha) in enumerate(groups):
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        jit = (np.random.default_rng(i).random(ok.sum()) - 0.5) * 0.28
        ax.scatter(i + jit, v[ok], s=MS, color=colour, alpha=alpha, lw=0)
        ax.plot([i - 0.25, i + 0.25], [np.nanmedian(v)] * 2, color="k", lw=1.0, zorder=3)
        lo, hi = unit_ci(v, u, s)
        if np.isfinite(lo):
            ax.plot([i, i], [lo, hi], color="k", lw=0.8, zorder=3)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=5)
    ax.tick_params(axis="x", which="both", length=0)
    ax.minorticks_off()
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel(ylabel)


def p_qt_density(ax, ds):
    _strip(ax, ds, "qt_per_um2", "Qt per µm²")


def p_cluster_density(ax, ds):
    _strip(ax, ds, "clusters_per_um2", "agglomerates per µm²")


def p_frac_in_clusters(ax, ds):
    _strip(ax, ds, "frac_in_clusters", "fraction of Qt in agglomerates")


def p_excess(ax, ds):
    _strip(ax, ds, "excess_frac_in_clusters", "excess over random placement")


def p_frac_nn(ax, ds):
    _strip(ax, ds, "frac_nn_le_link", f"fraction with NN ≤ {_s(ds).link_nm:g} nm")


# ------------------------------------------------------------------------------------------------ curves
def p_nn_distribution(ax, ds):
    s = _s(ds)
    peaks = []
    for d in ds:
        tot = d.res["arrays"]["nn_hist"].sum(0)
        if tot.sum():
            ax.stairs(tot / tot.sum(), s.nn_edges, color=d.color, lw=0.8, label=d.label)
            peaks.append((peak_x(0.5 * (s.nn_edges[1:] + s.nn_edges[:-1]), tot), d.color))
    ax.axvline(s.link_nm, color="0.5", lw=GUIDE_LW, ls=":")
    ax.set_xlim(0, 250)
    peak_labels(ax, peaks)
    ax.set_xlabel("nearest-neighbour distance (nm)")
    ax.set_ylabel(f"fraction of Qt per {s.nn_bin_nm:g} nm bin")
    _legend(ax, ds)


def p_nn_cumulative(ax, ds):
    s = _s(ds)
    X = s.nn_edges[1:]
    for d in ds:
        nn = {k: np.cumsum(v) for k, v in _per_unit(d, "nn_hist").items()}
        rnd = {k: np.cumsum(v) for k, v in _per_unit(d, "rnd_nn_hist").items()}
        F, arr = d.res["F"], d.res["arrays"]
        n_nn = {u: float(np.where(arr["n_all"][idx] > 1, arr["n"][idx], 0).sum())
                for u, idx in F.groupby("unit").indices.items()}
        _unit_curve(ax, X, nn, n_nn, d.color, d.label)
        _unit_curve(ax, X, rnd, n_nn, d.color, ls="--", band=False)
    ax.axvline(s.link_nm, color="0.5", lw=GUIDE_LW, ls=":")
    ax.set_xlim(0, 250)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("nearest-neighbour distance (nm)")
    ax.set_ylabel("cumulative fraction of Qt")
    _legend(ax, ds, loc="lower right")


def p_pair_correlation(ax, ds):
    s = _s(ds)
    peaks = []
    for d in ds:
        den = _per_unit(d, "gr_den")
        g = _unit_curve(ax, s.gr_r, _per_unit(d, "gr_num"), den, d.color, d.label)
        _unit_curve(ax, s.gr_r, _per_unit(d, "rnd_gr_num"), den, d.color, ls="--", band=False)
        if g is not None:
            peaks.append((peak_x(s.gr_r, g), d.color))
    ax.axhline(1, color="0.5", lw=GUIDE_LW, ls=":")
    ax.set_yscale("log")
    peak_labels(ax, peaks)
    ax.set_xlabel("$r$ (nm)")
    ax.set_ylabel("$g(r)$ in the image plane")
    _legend(ax, ds)


def p_linking_sweep(ax, ds):
    s = _s(ds)
    for d in ds:
        n = _per_unit(d, "n")
        _unit_curve(ax, s.sweep, _per_unit(d, "sweep_in"), n, d.color, d.label)
        _unit_curve(ax, s.sweep, _per_unit(d, "rnd_sweep_in"), n, d.color, ls="--", band=False)
    ax.axvline(s.link_nm, color="0.5", lw=GUIDE_LW, ls=":")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("linking distance (nm)")
    ax.set_ylabel("fraction of Qt in agglomerates")
    _legend(ax, ds, loc="lower right")


# ------------------------------------------------------------------------------------------------ agglomerates
def _units(d, idx=None):
    """Resampling units of the rows (SEM cells, simulation replicas or blocks), None if fewer than 2."""
    u = d.res["CL"]["unit"] if idx is None else d.res["CL"].loc[idx, "unit"]
    return u.to_numpy() if u.nunique() >= 2 else None


def _ci_label(sym, value, lo, hi):
    ci = f" ({lo:.2f}, {hi:.2f})" if np.isfinite(lo) and np.isfinite(hi) else ""
    return f"{sym} = {value:.2f}{ci}".replace("-", "−")


def size_tail(d, s) -> dict:
    """Power-law tail of the agglomerate sizes (fits.powerlaw_tail) with its 95 % interval (units resampled)."""
    from .. import fits
    CL = d.res["CL"]
    k = CL.n_qt.to_numpy(float)
    tail = fits.powerlaw_tail(k)
    tail["ci_lo"] = tail["ci_hi"] = np.nan
    if np.isfinite(tail["tau"]):
        kmin = tail["kmin"]
        units = _units(d)
        stat = lambda i: (fits._tau_mle(np.round(k[i][k[i] >= kmin]).astype(int), kmin)        # noqa: E731
                          if (k[i] >= kmin).sum() >= 2 else np.nan)
        if units is not None:
            tail["ci_lo"], tail["ci_hi"], _ = fits.resampled(stat, len(k), units, n_boot=500, seed=s.seed)
    return tail


def p_cluster_sizes(ax, ds):
    """Fraction of agglomerates with at least k Qt; dashed: the fitted power-law tail."""
    from ..fits import tail_ccdf
    s, lines = _s(ds), []
    for d in ds:
        v = np.sort(d.res["CL"].n_qt.to_numpy())
        if len(v):
            ax.step(v, 1 - np.arange(len(v)) / len(v), where="post", color=d.color, lw=0.8, label=d.label)
            tail = size_tail(d, s)
            if np.isfinite(tail["tau"]):
                k, f = tail_ccdf(tail["kmin"], tail["tau"], v.max(), (v >= tail["kmin"]).mean())
                lines += ax.plot(k, f, color=d.color, lw=GUIDE_LW, ls="--",
                                 label=_ci_label("$\\tau$", tail["tau"], tail["ci_lo"], tail["ci_hi"]))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("agglomerate size $k$ (Qt)")
    ax.set_ylabel("fraction of agglomerates ≥ $k$")
    if lines:
        ax.legend(handles=lines, loc="best", handlelength=1.2)


def qt_class_shares(F, seed=0, n_boot=N_BAND):
    """Share of the counted Qt per group-size class (metrics_2d.QT_SIZE_CLASSES), pooled over the FOVs, and its 95 %
    interval from resampling the units (SEM cells, simulation replicas or blocks of sections). Returns (share, lo,
    hi)."""
    from ..metrics_2d import QT_CLASS_NAMES
    by = F.groupby("unit")
    N = by[QT_CLASS_NAMES].sum().to_numpy(float)
    T = by["n_qt"].sum().to_numpy(float)
    share = N.sum(0) / T.sum()
    if len(T) < 2:
        return share, share, share
    idx = np.random.default_rng(seed).integers(0, len(T), (n_boot, len(T)))
    bs = N[idx].sum(1) / T[idx].sum(1)[:, None]
    return share, np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)


def p_size_classes(ax, ds):
    from ..metrics_2d import QT_SIZE_CLASSES
    w = 0.8 / len(ds)
    for i, d in enumerate(ds):
        v, lo, hi = (100 * a for a in qt_class_shares(d.res["F"]))
        x = np.arange(len(v)) + (i - (len(ds) - 1) / 2) * w
        ax.bar(x, v, w, color=d.color, label=d.label)
        ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor="0.45" if d.kind == "experiment" else "0.25",
                    elinewidth=0.5, capsize=0)
    ax.set_xticks(range(len(QT_SIZE_CLASSES)),
                  [str(lo) if lo == hi else (f"{lo}–{hi}" if hi else f"{lo}+") for lo, hi in QT_SIZE_CLASSES])
    ax.tick_params(axis="x", which="both", length=0)
    ax.minorticks_off()
    ax.set_xlabel("Qt in the linked group")
    ax.set_ylabel("Qt (%)")
    _legend(ax, ds)


def _shape_panel(col, xlabel):
    def f(ax, ds):
        for d in ds:
            _ecdf(ax, _shape(d)[col].replace(np.inf, np.nan), d)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("cumulative fraction")
        _legend(ax, ds, loc="lower right")
    return f


def p_size_vs_rg_fit(ax, ds):
    """Size against R_g (log-log), fit of log n on log R_g (agglomerates not at the border)."""
    from .. import metrics_2d as m2
    s = _s(ds)
    for d in ds:
        CL = _shape(d)
        ax.scatter(CL.rg_nm, CL.n_qt, s=MS, color=d.color, lw=0, alpha=0.7, label=d.label)
        fit = m2.fractal_fit(CL, s, np.random.default_rng(s.seed), unit="unit")
        if np.isfinite(fit["df"]):
            xs = np.geomspace(CL.rg_nm.min(), CL.rg_nm.max(), 20)
            ax.plot(xs, np.exp(fit["intercept"]) * xs ** fit["df"], color=d.color, lw=GUIDE_LW, ls="--",
                    label=f"D = {fit['df']:.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("$R_\\mathrm{g}$ (nm)")
    ax.set_ylabel("Qt in the agglomerate")
    ax.legend(loc="upper left", handlelength=1.2)


def p_rg_vs_size(ax, ds):
    """Radius of gyration against agglomerate size, linear axes (all agglomerates of the analysed FOVs); dashed:
    R_g = a n^nu of the size–R_g fit (agglomerates not at the border)."""
    from .. import metrics_2d as m2
    s, lines = _s(ds), []
    for d in ds:
        CL = d.res["CL"]
        ax.scatter(CL.n_qt, CL.rg_nm, s=MS, color=d.color, lw=0, alpha=0.7, label=d.label)
        sh = _shape(d)
        fit = m2.fractal_fit(sh, s, np.random.default_rng(s.seed), unit="unit")
        if np.isfinite(fit["nu"]):
            xs = np.linspace(sh.n_qt.min(), sh.n_qt.max(), 60)
            a = np.exp(-fit["intercept"] * fit["nu"])                     # n = e^c R_g^D  ->  R_g = e^(-c nu) n^nu
            lines += ax.plot(xs, a * xs ** fit["nu"], color=d.color, lw=GUIDE_LW, ls="--",
                             label=_ci_label("$\\nu$", fit["nu"], fit["nu_lo"], fit["nu_hi"]))
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Qt per agglomerate")
    ax.set_ylabel("$R_\\mathrm{g}$ (nm)")
    if lines:
        ax.legend(handles=lines, loc="best", handlelength=1.2)


def p_area_fraction_vs_size(ax, ds):
    """Qt area fraction against agglomerate size (agglomerates not at the border); dashed: c n^beta fitted on logs,
    legend with the value 1 - 2/D a fractal section of the fitted size–R_g dimension D would have."""
    from .. import fits, metrics_2d as m2
    s, lines = _s(ds), []
    for d in ds:
        sh = _shape(d).replace([np.inf, -np.inf], np.nan).dropna(subset=["qt_area_fraction"])
        ax.scatter(sh.n_qt, sh.qt_area_fraction, s=MS, color=d.color, lw=0, alpha=0.7, label=d.label)
        n, a = sh.n_qt.to_numpy(float), sh.qt_area_fraction.to_numpy(float)
        beta, c, _ = fits.power_fit(n, a)
        if np.isfinite(beta):
            units = _units(d, sh.index)
            lo, hi, _ = (fits.resampled(lambda i: fits.power_fit(n[i], a[i])[0], len(n), units, seed=s.seed)
                         if units is not None else (np.nan, np.nan, np.nan))
            fit = m2.fractal_fit(sh, s, np.random.default_rng(s.seed), unit="unit")
            exp = f", 1 − 2/$D$ = {1 - 2 * fit['nu']:.2f}" if np.isfinite(fit["nu"]) else ""
            xs = np.geomspace(n.min(), n.max(), 40)
            lines += ax.plot(xs, np.exp(c) * xs ** beta, color=d.color, lw=GUIDE_LW, ls="--",
                             label=_ci_label("$\\beta$", beta, lo, hi) + exp)
    ax.set_xscale("log")
    ax.set_xlabel("Qt per agglomerate")
    ax.set_ylabel("Qt area fraction")
    if lines:
        ax.legend(handles=lines, loc="best", handlelength=1.2)


def p_profiles(ax, ds):
    bins = np.arange(10, 80, 2)
    for d in ds:
        v = d.res["Q"].diam_nm.to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v):
            h, e = np.histogram(v, bins)
            ax.stairs(h / len(v), e, color=d.color, lw=0.8, label=d.label)
    ax.axvline(55, color="0.5", lw=GUIDE_LW, ls=":")
    ax.set_xlabel("Qt profile diameter (nm)")
    ax.set_ylabel("fraction per 2 nm bin")
    _legend(ax, ds, loc="upper left")


FIGURES = [
    ("qt_density", "Qt density", "Qt per µm² of the analysed area: SEM per FOV and per cell, simulation per virtual FOV "
     "(passing the SEM FOV filter). Bar: median; whisker: 95 % interval (SEM cells resampled; simulation: replicas "
     "resampled, blocks of 8 consecutive sections with fewer than 5 replicas). The SEM frame contains also other "
     "structures, the virtual FOV only simulated cytoplasm: densities per µm² are not directly comparable.",
     p_qt_density),
    ("agglomerate_density", "agglomerate density", "Agglomerates (linked groups, 75 nm, ≥ 5 Qt) per µm²; layout as Qt "
     "density.", p_cluster_density),
    ("fraction_in_agglomerates", "Qt in agglomerates", "Fraction of the counted Qt in agglomerates; layout as Qt density.",
     p_frac_in_clusters),
    ("excess_over_random", "excess over random", "Fraction of Qt in agglomerates minus its mean over 20 random "
     "placements of the same number of Qt in the same frame (minimum distance = 1st percentile of the SEM nearest-"
     "neighbour distances).", p_excess),
    ("fraction_nn_within_link", "neighbour within 75 nm", "Fraction of Qt whose nearest neighbour is closer than the "
     "linking distance.", p_frac_nn),
    ("nn_distribution", "nearest neighbour", "Nearest-neighbour distances of the counted Qt (neighbours: any Qt of the "
     "frame), all FOVs pooled (fraction per 5 nm bin); label: peak (bin centre). Dotted: linking distance.",
     p_nn_distribution),
    ("nn_cumulative", "nearest neighbour, cumulative", "Cumulative fraction of Qt with a neighbour closer than the "
     "distance, pooled over cells (SEM) or replicas (simulation; blocks of sections with fewer than 5), 95 % band "
     "from resampling them; dashed: random placement.", p_nn_cumulative),
    ("pair_correlation", "pair correlation", "g(r) in the image plane (translation edge correction, 20 nm bins), pooled "
     "over cells or replicas (blocks) with 95 % band; dashed: random placement; dotted: g = 1. Normalised by the Qt "
     "density of each frame; label: peak of the pooled curve.", p_pair_correlation),
    ("linking_sweep", "linking-distance sweep", "Fraction of Qt in agglomerates (≥ 5 Qt) against the linking distance, "
     "pooled with 95 % band; dashed: random placement; dotted: 75 nm. SEM: agglomerates found per image.",
     p_linking_sweep),
    ("agglomerate_sizes", "agglomerate sizes", "Fraction of agglomerates with at least k Qt, all agglomerates of the "
     "analysed FOVs; dashed: power-law tail P(k) ~ k^−τ fitted by maximum likelihood from k_min on (k_min where the "
     "fit matches the data best, Clauset et al. 2009; only if ≥ 10 agglomerates in the tail span ≥ 3× in size); "
     "in brackets the 95 % interval (SEM cells, simulation "
     "replicas or blocks resampled).", p_cluster_sizes),
    ("size_classes", "Qt per group size", "Share of the counted Qt in linked groups (centres ≤ 75 nm apart, in the "
     "image plane) of 1 (isolated), 2–4, 5–10, 11–20 and more than 20 Qt, pooled over the FOVs; whisker: 95 % interval "
     "(SEM cells, simulation replicas or blocks of sections resampled). Groups found per image (SEM: on the counted Qt "
     "of overlapping FOVs together).", p_size_classes),
    ("shape_rg", "radius of gyration", "Radius of gyration of the Qt centres, cumulative over agglomerates not at the "
     "image border (a Qt centre within 75 nm).", _shape_panel("rg_nm", "$R_\\mathrm{g}$ (nm)")),
    ("shape_max_diameter", "maximum diameter", "Centre span + mean Qt diameter (simulation: profiles scaled to the SEM "
     "outline median), agglomerates not at the border.", _shape_panel("max_diameter_nm", "maximum diameter (nm)")),
    ("shape_elongation", "elongation", "Square root of the ratio of the principal moments, agglomerates not at the "
     "border.", _shape_panel("elongation", "elongation")),
    ("shape_area_fraction", "Qt area fraction", "Qt area / hull grown by the Qt radius, agglomerates not at the border.",
     _shape_panel("qt_area_fraction", "Qt area fraction")),
    ("shape_coordination", "coordination", "Neighbours within the linking distance, mean per agglomerate, agglomerates "
     "not at the border.", _shape_panel("coordination", "neighbours within 75 nm")),
    ("shape_nn_inside", "NN inside", "Mean nearest-neighbour distance inside the agglomerate, agglomerates not at the "
     "border.", _shape_panel("intra_nn_nm", "NN distance inside (nm)")),
    ("size_vs_rg_fit", "size vs radius of gyration", "Qt per agglomerate against R_g (log-log), agglomerates not at the "
     "border; dashed: D = 1/ν from the fit of R_g = a n^ν (log R_g on log n), with ≥ 20 agglomerates spanning "
     "≥ 3x in size.",
     p_size_vs_rg_fit),
    ("rg_vs_size", "radius of gyration", "Radius of gyration against the number of Qt of every agglomerate of the "
     "analysed FOVs, linear axes; dashed: R_g = a n^ν fitted to the agglomerates not at the border (as the size–R_g "
     "fit); in brackets the 95 % interval.", p_rg_vs_size),
    ("area_fraction_vs_size", "Qt area fraction vs size", "Qt area fraction (Qt area / hull grown by the Qt radius) "
     "against the Qt per agglomerate, agglomerates not at the border; dashed: c n^β fitted on logs, in brackets the "
     "95 % interval; a section through a fractal of size–R_g dimension D has β = 1 − 2/D (given for the fitted D).",
     p_area_fraction_vs_size),
    ("profile_diameters", "Qt profile sizes", "Qt profile diameters. SEM: equivalent diameter of the curated outlines; "
     "simulation: widest cut of the sphere inside the section (merged detections: the largest). Dotted: 55 nm.",
     p_profiles),
]


OVER = {"FOV": "median over FOVs", "Qt": "median over Qt", "cluster": "median over agglomerates",
        "cluster (shape)": "median over agglomerates not at the border", "fit": ""}


def over(key: str) -> str:
    """' (median over FOVs)' etc.: what a value of the comparison table (key 'level|metric') is taken over ('' for a
    fit)."""
    what = OVER[key.split("|")[0]]
    return f" ({what})" if what else ""


def key_rows(exp: dict) -> list:
    """Rows of the report cover: the measures of the comparison table (keys 'level|metric'); every label says what
    the median runs over (FOVs, Qt, agglomerates)."""
    return [(k, f"{label}{over(k)}", fmt) for k, label, fmt in _KEY_ROWS]


_KEY_ROWS = [("FOV|qt_per_um2", "Qt per µm²", ".3g"),
            ("FOV|clusters_per_um2", "agglomerates per µm²", ".3g"),
            ("FOV|frac_in_clusters", "fraction of Qt in agglomerates", ".3f"),
            ("FOV|excess_frac_in_clusters", "excess over random", ".3f"),
            ("FOV|frac_nn_le_link", "fraction with NN ≤ 75 nm", ".3f"),
            ("Qt|nn_nm", "nearest-neighbour distance (nm)", ".1f"),
            ("cluster|n_qt", "Qt per agglomerate", ".3g"),
            ("cluster (shape)|rg_nm", "radius of gyration (nm)", ".1f"),
            ("cluster (shape)|max_diameter_nm", "maximum diameter (nm)", ".0f"),
            ("cluster (shape)|qt_area_fraction", "Qt area fraction", ".3f"),
            ("cluster (shape)|elongation", "elongation", ".2f"),
            ("cluster (shape)|coordination", "neighbours within 75 nm", ".2f"),
            ("cluster (shape)|intra_nn_nm", "NN inside (nm)", ".1f"),
            ("fit|size-Rg slope D", "size vs R_g: slope D", ".2f"),
            ("Qt|diam_nm", "Qt profile diameter (nm)", ".1f")]
