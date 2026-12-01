"""Bookkeeping of a comparison with simulation runs, shared by all modes: legend labels and colours of the runs, the
record of every run (frame, replicas, export md5) and comparison.json.

Labels and colours are assigned once for all runs of a comparison (compare_runs across modes) and passed to every
mode, so a run keeps its label and colour in every report, also when a mode leaves it out. No matplotlib.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import provenance
from .simulation import CSV_NAME, export_dir
from .style import run_color


def short_label(run_name: str) -> str:
    """Legend label of a run: the parts before the rate constants (Qt…_Ft…_L…), plus the bond model if anchored."""
    parts = run_name.split("_")
    head = [x for x in parts[:3] if x[:2] in ("Qt", "Ft") or x[:1] == "L"]
    return "_".join(head + [x for x in parts if x.startswith("anch")]) or run_name


def unique_labels(labels) -> list[str]:
    """Labels used more than once get (1), (2), ..."""
    labels = list(labels)
    return [f"{lab} ({labels[:i + 1].count(lab)})" if labels.count(lab) > 1 else lab for i, lab in enumerate(labels)]


SINGLE_LABEL = "simulation"         # legend label of the only run of a comparison


def labels_and_colors(run_dirs, labels=None, colors=None) -> tuple[list[str], list[str]]:
    """Legend labels (given; else "simulation" for a single run, or the start of the folder names, made unique, for
    several) and colours (given, or the run colours in order) of the runs. The report cover names every run in
    full."""
    names = [Path(r).expanduser().name for r in run_dirs]
    if labels is None:
        labels = [SINGLE_LABEL] if len(names) == 1 else [short_label(n) for n in names]
    labels = unique_labels(labels)
    colors = list(colors) if colors is not None else [run_color(i) for i in range(len(names))]
    if len(labels) != len(names) or len(colors) != len(names):
        raise ValueError("one label and one colour per run")
    return labels, colors


def qtft_commit(run_dir) -> str:
    """Short commit of the qtft code that built the run (from <run>/params.json), with '+dirty' if it had
    uncommitted changes; 'unknown' without params.json or its git entry."""
    try:
        git = json.loads((Path(run_dir).expanduser() / "params.json").read_text())["git"]
        commit = git["commit"][:7] if git.get("commit") else None
    except (OSError, ValueError, KeyError, TypeError):
        return "unknown"
    return commit + ("+dirty" if git.get("dirty") else "") if commit else "unknown"


def run_record(run_dir, sim, label: str, **extra) -> dict:
    """What comparison.json records of a run: name, folder, qtft commit, frame, replicas, legend label, export
    (path, md5)."""
    return {"run_name": sim.name, "run_dir": str(Path(run_dir).expanduser()), "label": label,
            "qtft_commit": qtft_commit(run_dir), "step": sim.meta["step"], "time_s": sim.meta["time_s"],
            "n_replicas": len(sim.replicas), **extra, "export": provenance.file_record(export_dir(run_dir) / CSV_NAME)}


def write_comparison(out: Path, mode: str, ref_manifest: dict, settings: dict, runs: list[dict], **extra) -> Path:
    """comparison.json of a mode: reference version, inputs and commit, settings, runs, date and qtft_em commit."""
    record = provenance.manifest(inputs=[r["export"] for r in runs], settings=settings, mode=mode,
                                 reference_version=ref_manifest["version"], reference_inputs=ref_manifest["inputs"],
                                 reference_commit=ref_manifest["qtft_em_commit"], runs=runs, **extra)
    return provenance.write_manifest(Path(out) / "comparison.json", record)


def runs_line(runs: list[dict], extra=lambda r: "") -> str:
    """'Runs: label = run name (t = … s, n replicas…); …' for a report cover."""
    return "Runs: " + "; ".join(
        f"{r['label']} = {r['run_name']} (t = {r['time_s']:g} s, {r['n_replicas']} "
        f"replica{'s' if r['n_replicas'] > 1 else ''}{extra(r)})" for r in runs)
