"""Compare simulation runs with all EM datasets, in one call.

    compare(run_dir)                                   → <run>/em_comparison/
    compare_runs([run_a, run_b], out_dir)              → out_dir/   (several runs in the same plots)

Every run is compared with every EM dataset (mode): hek_fibsem, neuron_fibsem, neuron_sem. The run models
agglomeration, not one cell, so seeing it against every experiment shows which one a parameter set resembles; the
reports name the run's protocol. The only condition is technical: neuron_sem cuts virtual sections through a periodic
box that must be larger than the SEM field of view (4.1 µm); otherwise that mode is left out, with the reason.
`modes=[...]` restricts the comparison to some modes. `variant` ("volume": FIB-SEM windows of the experiment's size,
"box": the whole box) and `seed` (where the virtual sample is cut: FIB-SEM windows and SEM fields of view) are
passed to every mode.

Per mode the comparison of that mode (hek_fibsem / neuron_fibsem: compare_runs of fibsem_mode; neuron_sem:
neuron_sem.compare_runs) is written to <out>/<mode>/; across the modes <out>/summary.csv, summary.pdf and
comparison.json.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import provenance
from . import runs as rr
from . import sectioning as sc
from .datasets import Dataset
from .modes import hek_fibsem, neuron_fibsem, neuron_sem

MODES = ("hek_fibsem", "neuron_fibsem", "neuron_sem")
SEM_FRAME_NM = 4100.0               # the SEM field of view (4088 nm) must fit into the box
OUT_SUBDIR = "em_comparison"


def _params(run_dir) -> dict:
    d = json.loads((Path(run_dir).expanduser() / "params.json").read_text())
    return d.get("params", d)


def modes_for(run_dir) -> tuple[list[str], dict]:
    """The modes a run can be compared with: all, neuron_sem only in a periodic box larger than the SEM field of
    view. Returns (modes, reasons for the modes left out)."""
    p = _params(run_dir)
    box = np.broadcast_to(np.asarray(p.get("box_length"), float), (3,))
    periodic = p.get("boundary", "periodic") == "periodic"
    if periodic and box.min() >= SEM_FRAME_NM:
        return list(MODES), {}
    return [m for m in MODES if m != "neuron_sem"], {
        "neuron_sem": f"virtual sections need a periodic box >= {SEM_FRAME_NM:g} nm (box {box.min():g} nm, "
                      f"{p.get('boundary')})"}


VARIANTS = ("volume", "box")


def _run_mode(mode, run_dirs, out, labels, colors, version, variant="volume", seed=0):
    kw = dict(labels=labels, version=version, return_datasets=True, colors=colors)
    if mode == "hek_fibsem":
        return hek_fibsem.HEK.compare_runs(run_dirs, out, variant=variant, seed=seed, **kw)
    if mode == "neuron_fibsem":
        return neuron_fibsem.NEURON.compare_runs(run_dirs, out, variant=variant, seed=seed, **kw)
    return neuron_sem.compare_runs(run_dirs, out, section_settings=sc.SectionSettings(seed=seed), **kw)


def compare_runs(run_dirs, out_dir, modes="all", references: dict | None = None, labels=None,
                 variant: str = "volume", seed: int = 0) -> Path:
    """Compare one or several runs with the EM references; returns out_dir.

    modes: "all" or a list of modes. A mode a run cannot be compared with (neuron_sem in a box too small or not
    periodic) is left out for that run, with a warning if it was asked for explicitly.
    references: {mode: reference version} (default: the default version of every mode).
    variant: FIB-SEM windows of the experiment's size ("volume") or the whole box ("box"); no effect on neuron_sem.
    seed: where the virtual sample is cut (FIB-SEM windows, SEM fields of view)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; variants: {VARIANTS}")
    run_dirs = [Path(r).expanduser() for r in run_dirs]
    references = references or {}
    wanted = list(MODES) if modes == "all" else list(modes)
    for m in wanted:
        if m not in MODES:
            raise ValueError(f"unknown mode {m!r}; modes: {MODES}")
    out = Path(out_dir)
    labels, colors = rr.labels_and_colors(run_dirs, labels)        # once: the same in every mode
    plan, left_out = {}, {}
    for rd in run_dirs:
        possible, why = modes_for(rd)
        for m in wanted:
            if m in possible:
                plan.setdefault(m, []).append(rd)
            else:
                left_out.setdefault(rd.name, {})[m] = why[m]
                if modes != "all":
                    warnings.warn(f"{rd.name}: {m} left out: {why[m]}", stacklevel=2)
    if not plan:
        raise ValueError(f"no mode for these runs: {left_out}")
    results = {}
    for m in MODES:
        if m in plan:
            idx = [run_dirs.index(r) for r in plan[m]]
            results[m] = _run_mode(m, plan[m], out / m, [labels[i] for i in idx], [colors[i] for i in idx],
                                   references.get(m), variant, seed)
    _summary(results, out, labels, colors)
    record = provenance.manifest(
        inputs=[], settings={"modes": modes, "references": references, "variant": variant, "seed": seed},
        runs=[str(r) for r in run_dirs], qtft_commits={r.name: rr.qtft_commit(r) for r in run_dirs},
        modes_used={m: [r.name for r in plan[m]] for m in plan}, left_out=left_out,
        references_used={m: provenance.read_manifest(p / "comparison.json")["reference_version"]
                         for m, (p, _) in results.items()})
    provenance.write_manifest(out / "comparison.json", record)
    return out


def compare(run_dir, modes="all", references: dict | None = None, out_dir=None, variant: str = "volume",
            seed: int = 0) -> Path:
    """Compare one run with the EM references; writes to <run>/em_comparison/ unless out_dir is given."""
    run_dir = Path(run_dir).expanduser()
    return compare_runs([run_dir], out_dir or run_dir / OUT_SUBDIR, modes, references, variant=variant, seed=seed)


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


def _summary(results: dict, out: Path, labels: list, colors: list) -> None:
    """summary.csv (key numbers of every mode: experiment and every run) and summary.pdf (cover with them, then for
    every mode: share of Qt in agglomerates, nearest neighbours, R_g against agglomerate size on linear axes)."""
    from .figures import fibsem as ff, sem as fs
    from .report import make_report
    rows = []
    for m, (_, ds) in results.items():
        for key, label, _ in SUMMARY_ROWS["neuron_sem" if m == "neuron_sem" else "fibsem"]:
            what = fs.over(key) if m == "neuron_sem" else ""
            row = {"mode": m, "measure": label + what, "key": key, "experiment": ds[0].res["key_values"].get(key)}
            for d in ds[1:]:
                row[d.label] = d.res["key_values"].get(key)
            rows.append(row)
    run_labels = [lab for lab in labels if any(lab in r for r in rows)]       # in run order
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
    colours = dict(zip(labels, colors))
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
    notes = ["Summary across the EM datasets; every mode in full in its own folder (report_<mode>.pdf).",
             "Experiment: the reference of each mode (column 'experiment' holds the value of the mode of the row)."]
    make_report(out / "summary.pdf", "EM comparison: summary", notes, panels, cover, key_rows,
                png_dir=out / "summary_pages")
