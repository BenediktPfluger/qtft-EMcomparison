"""Prepared inputs of the SEM manuscript figure: the SEM reference and the virtual sections of a run (modes.neuron_sem,
unchanged), the example field of view and the section that becomes the virtual SEM image."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import metrics_2d as m2
from .. import sectioning as sc
from ..figures import sem as fs
from ..figures import sem_example as se
from ..modes import neuron_sem as ns
from ..simulation import SimRun
from ..statistics import unit_ci

SEM, SIM = "sem", "simulation"
PROFILE_BINS = np.arange(10, 80, 2)


class _D:
    """A dataset as figures.sem sees it."""
    def __init__(self, res):
        self.res = res


def _opt(a, n):
    return np.full(n, np.nan) if a is None else a


def sem_tables(exp: dict, run: dict) -> tuple[dict, dict]:
    """The tables of panels d–j and the numbers, SEM reference and simulation."""
    s = exp["settings"].sem
    T = {k: [] for k in ("densities", "nearest_neighbour", "pair_correlation", "agglomerates", "profiles",
                         "group_sizes")}
    numbers = {}
    for name, d in ((SEM, exp), (SIM, run)):
        num = {}
        groups = [("fields", d["F"], d["F"].unit)]
        if d.get("C") is not None:
            groups.append(("cells", d["C"], d["C"].cell_id))
        for g, t, unit in groups:
            T["densities"].append(pd.DataFrame({"dataset": name, "group": g, "qt_per_um2": t["qt_per_um2"],
                                                "agglomerates_per_um2": t["clusters_per_um2"]}))
            for col, out in (("qt_per_um2", "qt_per_um2"), ("clusters_per_um2", "agglomerates_per_um2")):
                lo, hi = unit_ci(t[col], unit, s)
                num[f"{out}_{g}"] = {"median": float(t[col].median()), "n": int(t[col].notna().sum()),
                                     "ci95": [float(lo), float(hi)] if np.isfinite(lo) else None}
        h = d["arrays"]["nn_hist"].sum(0)
        T["nearest_neighbour"].append(pd.DataFrame({"dataset": name, "bin_lo_nm": s.nn_edges[:-1],
                                                    "bin_hi_nm": s.nn_edges[1:], "fraction": h / max(1, h.sum())}))
        x = _D(d)
        g = fs.unit_curve(fs._per_unit(x, "gr_num"), fs._per_unit(x, "gr_den"))
        if g is not None:
            rnd = fs.unit_curve(fs._per_unit(x, "rnd_gr_num"), fs._per_unit(x, "gr_den"), band=False)
            n = len(s.gr_r)
            T["pair_correlation"].append(pd.DataFrame({"dataset": name, "r_nm": s.gr_r, "g": g[0], "lo": _opt(g[1], n),
                                                       "hi": _opt(g[2], n), "g_random": rnd[0]}))
            num["gr_peak_nm"] = float(s.gr_r[np.nanargmax(g[0])])
        num["nn_peak_nm"] = float(0.5 * (s.nn_edges[:-1] + s.nn_edges[1:])[h.argmax()])
        CL = fs._shape(x)
        T["agglomerates"].append(pd.DataFrame({"dataset": name, "n_qt": CL.n_qt, "rg_nm": CL.rg_nm,
                                               "hull_area_um2": CL.hull_area_um2}))
        fit = m2.fractal_fit(CL, s, np.random.default_rng(s.seed), unit="unit")
        ok = bool(np.isfinite(fit["df"]))
        num |= {"D": float(fit["df"]) if ok else None, "D_log_intercept": float(fit["intercept"]) if ok else None,
                "D_ci95": [float(fit["df_lo"]), float(fit["df_hi"])] if np.isfinite(fit["df_lo"]) else None,
                "rg_range_nm": [float(CL.rg_nm.min()), float(CL.rg_nm.max())] if len(CL) else None,
                "n_agglomerates": len(CL),
                "hull_area_median_um2": float(CL.hull_area_um2.median()) if len(CL) else None,
                "n_units": int(d["F"].unit.nunique()), "unit": "cell" if name == SEM else d["info"]["unit_kind"]}
        v = d["Q"].diam_nm.to_numpy(float)
        v = v[np.isfinite(v)]
        hist = np.histogram(v, PROFILE_BINS)[0]
        T["profiles"].append(pd.DataFrame({"dataset": name, "bin_lo_nm": PROFILE_BINS[:-1],
                                           "bin_hi_nm": PROFILE_BINS[1:], "fraction": hist / max(1, len(v))}))
        num |= {"n_profiles": len(v), "profile_median_nm": float(np.median(v)) if len(v) else None}
        share, lo, hi = fs.qt_class_shares(d["F"])
        names = [str(a) if a == b else (f"{a}–{b}" if b else f"{a}+") for a, b in m2.QT_SIZE_CLASSES]
        T["group_sizes"].append(pd.DataFrame({"dataset": name, "group_size": names, "percent": 100 * share,
                                              "lo": 100 * lo, "hi": 100 * hi}))
        numbers[name] = num
    return {k: pd.concat(v, ignore_index=True) for k, v in T.items()}, numbers


def section_scene(sim: SimRun, run: dict) -> tuple[dict, dict]:
    """The virtual field of view shown (figures.sem_example: the one with the largest agglomerate) and the box it was
    cut from. The box is shifted periodically so that the section starts at the middle of its axis and the field of
    view is centred: coordinates d (along the section normal), u and v (image axes). Returns (tables, section)."""
    t, ss = run["tables"], run["ss"]
    key = se.pick_virtual_fov(t["fov_metrics"], t["cluster_metrics"])
    if key is None:
        raise ValueError("no virtual field of view passes the selection of the SEM (at least one agglomerate): the "
                         "run forms too few agglomerates for this figure")
    f = t["fov_metrics"].set_index("key").loc[key]
    P = sim.table.loc[sim.table["replica"] == f["replica"], ["x_nm", "y_nm", "z_nm"]].to_numpy(float)
    L = sim.box_zyx[::-1]
    W, H, axis = float(f["W_nm"]), float(f["H_nm"]), f["axis"]
    idx, _, _, _, in_section = sc.cut_section(P, L, axis, int(f["section"]), f["u0_nm"], f["v0_nm"], W, H, ss)
    if (in_section.sum(), len(idx)) != (f["n_qt_in_section_plane"], f["n_qt_in_window"]):
        raise RuntimeError(f"{key}: the section cut again has {in_section.sum()} Qt, not {f['n_qt_in_section_plane']}")
    a, (u, v) = sc.IDX[axis], (sc.IDX[k] for k in sc.PLANE[axis])
    corner = [L[a] / 2, (L[u] - W) / 2, (L[v] - H) / 2]          # section start and field of view in the shifted box
    Q = np.column_stack([np.mod(P[:, k] - o + c, L[k])
                         for k, o, c in zip((a, u, v), (f["z0_nm"], f["u0_nm"], f["v0_nm"]), corner)])
    in_fov = np.zeros(len(P), bool)
    in_fov[idx] = True
    qt = pd.DataFrame({"d_nm": Q[:, 0], "u_nm": Q[:, 1], "v_nm": Q[:, 2], "in_section": in_section,
                       "in_field": in_fov}).round(2)
    det = t["detections"]
    det = det.loc[det["Image origin"] == key, ["x_nm", "y_nm", "diam_nm", "cluster"]].rename(
        columns={"cluster": "agglomerate"}).round(2)
    info = dict(key=key, axis=axis, image_axes=list(sc.PLANE[axis]), section_nm=ss.section_nm, box_duv_nm=[
        float(L[a]), float(L[u]), float(L[v])], section_start_nm=float(corner[0]),
        field_corner_uv_nm=[float(corner[1]), float(corner[2])], field_size_uv_nm=[W, H], qt_radius_nm=sim.radius_nm,
        min_profile_nm=ss.min_profile_nm, image_v_down=True)
    return {"section_qt": qt, "section_image": det}, info


def example_field(exp: dict, out: Path) -> tuple[pd.DataFrame, dict]:
    """The example SEM field of view: grey-value image written to out/sem_field.png, outlines of the curated Qt
    (one row per point, nm) and its description."""
    from matplotlib.image import imsave
    sel = ns.SEL_ROOT / exp["settings"].selection / "selection"
    fov = pd.read_csv(sel / "fov_table.csv").set_index("key").loc[ns.EXAMPLE_KEY]
    raw, outlines = se.example_files(ns.RAW_DIR, fov)
    if not (raw.exists() and outlines.exists()):
        raise FileNotFoundError(f"the example SEM image or its outlines are missing: {raw.name}, {outlines.name} in "
                                f"{ns.RAW_DIR}")
    part = pd.read_csv(sel / "particles_with_clusters.csv")
    part = part[part["Image origin"] == ns.EXAMPLE_KEY]
    img, px = se.read_image(raw), float(fov["px_nm"])
    imsave(out / "sem_field.png", img, cmap="gray", vmin=0, vmax=255)
    rings = se.read_outlines(outlines, part)
    rows, n = [], 0
    for oid, cluster in zip(part["Object ID"], part["cluster_merged"]):
        for ring in rings[int(oid)]:
            n += 1
            rows.append(pd.DataFrame({"outline": n, "agglomerate": int(cluster), "x_nm": ring[:, 0] * px,
                                      "y_nm": ring[:, 1] * px}))
    info = {"key": ns.EXAMPLE_KEY, "px_nm": px, "size_px": [img.shape[1], img.shape[0]], "n_qt": len(part),
            "n_agglomerates": int(part.loc[part["cluster_merged"] >= 0, "cluster_merged"].nunique())}
    return pd.concat(rows, ignore_index=True).round(2), info


def sem_inputs(sim: SimRun, out: Path) -> tuple[dict, dict, dict]:
    """SEM figure: the example image written to out; returns (tables, jsons, record) as prepare expects."""
    exp, run = ns.load_reference_dataset(), ns.process_run(sim)
    tables, numbers = sem_tables(exp, run)
    scene, section = section_scene(sim, run)
    selection = json.loads((ns.selection_dir(exp["settings"].selection) / "selection.json").read_text())
    section["min_agglomerates_per_field"] = int(selection.get("min_clusters_per_fov") or 0)
    section["edge_agglomerates_excluded"] = bool(exp["settings"].sem.exclude_edge_clusters)
    outlines, field = example_field(exp, out)
    record = {"sem_reference": ns.reference_dir().name, "virtual_sections": run["info"]}
    return {**tables, **scene, "sem_outlines": outlines}, {"numbers": numbers, "section": section,
                                                           "sem_field": field}, record
