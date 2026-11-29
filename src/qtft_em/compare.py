"""Compare simulation runs with every EM dataset they are meant for, in one call.

    compare(run_dir)                                   → <run>/em_comparison/
    compare_runs([run_a, run_b], out_dir)              → out_dir/   (several runs in the same plots)

Per mode the comparison of that mode (hek_fibsem / neuron_fibsem: compare_runs of fibsem_mode; neuron_sem:
neuron_sem.compare_runs) is written to <out>/<mode>/; across the modes <out>/summary.csv, summary.pdf and
comparison.json.

Modes from the run (`modes="auto"`): the calcium protocol in params.json decides which cell the run models. A short
influx plateau (t_influx_s <= NEURON_MAX_INFLUX_S) is a spontaneous network event of a neuron → neuron_fibsem and
neuron_sem; a longer one (optogenetic CRAC activation of HEK293T) → hek_fibsem. neuron_sem needs a periodic box larger
than the SEM field of view, otherwise it is left out (with the reason). An explicit list (`modes=[...]`) is used as
given, with a warning for a mode the protocol does not match.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import provenance
from .datasets import Dataset
from .modes import hek_fibsem, neuron_fibsem, neuron_sem

MODES = ("hek_fibsem", "neuron_fibsem", "neuron_sem")
NEURON_MAX_INFLUX_S = 10.0          # influx plateau of a neuronal network event: 1-5 s; HEK optoCRAC: tens of s
SEM_FRAME_NM = 4100.0               # the SEM field of view (4088 nm) must fit into the box
OUT_SUBDIR = "em_comparison"


def _params(run_dir) -> dict:
    d = json.loads((Path(run_dir).expanduser() / "params.json").read_text())
    return d.get("params", d)


def modes_for(run_dir) -> tuple[list[str], dict]:
    """The modes a run is meant for, from its calcium protocol and box; returns (modes, reasons per mode)."""
    p = _params(run_dir)
    influx = float(p.get("t_influx_s") or 0.0)
    box = np.broadcast_to(np.asarray(p.get("box_length"), float), (3,))
    periodic = p.get("boundary", "periodic") == "periodic"
    reasons = {}
    if influx <= NEURON_MAX_INFLUX_S:
        reasons["neuron_fibsem"] = f"neuronal network event (influx plateau {influx:g} s <= {NEURON_MAX_INFLUX_S:g} s)"
        if periodic and box.min() >= SEM_FRAME_NM:
            reasons["neuron_sem"] = reasons["neuron_fibsem"]
        else:
            reasons["neuron_sem: left out"] = (f"virtual sections need a periodic box >= {SEM_FRAME_NM:g} nm "
                                               f"(box {box.min():g} nm, {p.get('boundary')})")
    else:
        reasons["hek_fibsem"] = f"HEK293T optoCRAC protocol (influx {influx:g} s > {NEURON_MAX_INFLUX_S:g} s)"
    return [m for m in MODES if m in reasons], reasons


def _run_mode(mode, run_dirs, out, labels, version):
    if mode == "hek_fibsem":
        return hek_fibsem.HEK.compare_runs(run_dirs, out, labels, version, return_datasets=True)
    if mode == "neuron_fibsem":
        return neuron_fibsem.NEURON.compare_runs(run_dirs, out, labels, version, return_datasets=True)
    return neuron_sem.compare_runs(run_dirs, out, labels, version, return_datasets=True)


def compare_runs(run_dirs, out_dir, modes="auto", references: dict | None = None, labels=None) -> Path:
    """Compare one or several runs with their EM references; returns out_dir.

    modes: "auto" (from every run, a mode gets the runs meant for it) or a list of modes (all runs).
    references: {mode: reference version} (default: the default version of every mode)."""
    run_dirs = [Path(r).expanduser() for r in run_dirs]
    references = references or {}
    out = Path(out_dir)
    plan, reasons = {}, {}
    for rd in run_dirs:
        auto, why = modes_for(rd)
        reasons[rd.name] = why
        use = auto if modes == "auto" else list(modes)
        for m in use:
            if m not in MODES:
                raise ValueError(f"unknown mode {m!r}; modes: {MODES}")
            if modes != "auto" and m not in auto:
                warnings.warn(f"{rd.name}: mode {m} does not match its protocol ({'; '.join(why.values())})",
                              stacklevel=2)
            plan.setdefault(m, []).append(rd)
    if not plan:
        raise ValueError("no mode for these runs")
    results = {}
    for m in MODES:
        if m in plan:
            lab = None if labels is None else [labels[run_dirs.index(r)] for r in plan[m]]
            results[m] = _run_mode(m, plan[m], out / m, lab, references.get(m))
    _summary(results, out)
    record = provenance.manifest(
        inputs=[], settings={"modes": modes, "references": references, "neuron_max_influx_s": NEURON_MAX_INFLUX_S},
        runs=[str(r) for r in run_dirs], modes_used={m: [r.name for r in plan[m]] for m in plan}, reasons=reasons,
        references_used={m: provenance.read_manifest(p / "comparison.json")["reference_version"]
                         for m, (p, _) in results.items()})
    provenance.write_manifest(out / "comparison.json", record)
    return out


def compare(run_dir, modes="auto", references: dict | None = None, out_dir=None) -> Path:
    """Compare one run with its EM references; writes to <run>/em_comparison/ unless out_dir is given."""
    run_dir = Path(run_dir).expanduser()
    return compare_runs([run_dir], out_dir or run_dir / OUT_SUBDIR, modes, references)


# ------------------------------------------------------------------------------------------------ summary
SUMMARY_ROWS = {   # mode: [(key, label, format)]
    "fibsem": [("frac_agglomerated", "share of Qt agglomerated", ".3f"),
               ("frac_isolated", "share of Qt isolated", ".3f"),
               ("largest_agglomerate_qt", "largest agglomerate (Qt)", "d"),
               ("median_agglomerate_qt", "median agglomerate (Qt)", ".0f"),
               ("nn_all_median_nm", "nearest Qt, median (nm)", ".1f"),
               ("nn_median_nm", "nearest Qt in agglomerates (nm)", ".1f"),
               ("median_kappa2", "κ², median", ".3f"),
               ("Df", "D_f", ".2f")],
    "neuron_sem": [("FOV|qt_per_um2", "Qt per µm²", ".3g"),
                   ("FOV|frac_in_clusters", "fraction of Qt in agglomerates", ".3f"),
                   ("FOV|frac_nn_le_link", "fraction with NN ≤ 75 nm", ".3f"),
                   ("cluster|n_qt", "Qt per agglomerate", ".3g"),
                   ("cluster (shape)|rg_nm", "radius of gyration (nm)", ".1f"),
                   ("Qt|nn_nm", "nearest-neighbour distance (nm)", ".1f"),
                   ("fit|size-Rg slope D", "size vs R_g: slope D", ".2f")],
}
MODE_LABEL = {"hek_fibsem": "HEK FIB-SEM", "neuron_fibsem": "neuron FIB-SEM", "neuron_sem": "neuron SEM"}


def _bound(func, ds):
    """A panel of one mode, drawn with that mode's datasets; its own legend removed (the page has one)."""
    def draw(ax, _ds):
        func(ax, ds)
        leg = ax.get_legend()
        if leg is not None and {t.get_text() for t in leg.get_texts()} <= {d.label for d in ds}:
            leg.remove()
    return draw


def _summary(results: dict, out: Path) -> None:
    """summary.csv (key numbers of every mode: experiment and every run) and summary.pdf (cover with them, then for
    every mode: share of Qt in agglomerates, nearest neighbours, R_g against agglomerate size on linear axes)."""
    from .figures import fibsem as ff, sem as fs
    from .report import make_report
    rows, run_labels = [], []
    for m, (_, ds) in results.items():
        for key, label, _ in SUMMARY_ROWS["neuron_sem" if m == "neuron_sem" else "fibsem"]:
            row = {"mode": m, "measure": label, "key": key, "experiment": ds[0].res["key_values"].get(key)}
            for d in ds[1:]:
                row[d.label] = d.res["key_values"].get(key)
                if d.label not in run_labels:
                    run_labels.append(d.label)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False)

    # cover: one column per run (and the experiment of each mode in its own column), rows = mode: measure
    exp_kv, run_kv = {}, {lab: {} for lab in run_labels}
    key_rows = []
    for r in rows:
        k = f"{r['mode']}|{r['key']}"
        fmt = next(f for kk, _, f in SUMMARY_ROWS["neuron_sem" if r["mode"] == "neuron_sem" else "fibsem"]
                   if kk == r["key"])
        key_rows.append((k, f"{MODE_LABEL[r['mode']]}: {r['measure']}", fmt))
        exp_kv[k] = r["experiment"]
        for lab in run_labels:
            run_kv[lab][k] = r.get(lab)
    colours = {}
    for _, ds in results.values():
        colours.update({d.label: d.color for d in ds[1:]})
    cover = [Dataset("experiment", {"key_values": exp_kv})] + [
        Dataset(lab, {"key_values": run_kv[lab]}, "simulation", colours[lab]) for lab in run_labels]

    panels = []
    for m, (_, ds) in results.items():
        name = MODE_LABEL[m]
        if m == "neuron_sem":
            chosen = [("fraction_in_agglomerates", fs.p_frac_in_clusters), ("nn_distribution", fs.p_nn_distribution),
                      ("rg_vs_size", fs.p_rg_vs_size)]
        else:
            chosen = [("agglomeration", ff.p_agglomeration), ("nn_all", ff.p_nn_all), ("rg_vs_n", ff.p_rg_vs_n)]
        for fig_name, func in chosen:
            ttl, cap = next((t, c) for n, t, c, _ in (fs.FIGURES if m == "neuron_sem" else ff.FIGURES)
                            if n == fig_name)
            panels.append((f"{m}_{fig_name}", f"{name}: {ttl}", f"{name}. {cap}", _bound(func, ds)))
    notes = ["Summary across the EM datasets; every mode in full in its own folder (report.pdf).",
             "Experiment: the reference of each mode (column 'experiment' holds the value of the mode of the row)."]
    make_report(out / "summary.pdf", "EM comparison: summary", notes, panels, cover, key_rows,
                png_dir=out / "summary_pages")
