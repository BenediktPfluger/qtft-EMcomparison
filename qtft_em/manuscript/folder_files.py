"""The files the manuscript repository asks for in a figure folder, besides inputs/, 02_code/ and outputs/: README.md
(figure with its legend below), LEGEND.md, STATUS.md, AGENTS.md, BUILD_MODES.json, TESTED_ENVIRONMENT.json,
manifest.json (checksums of all files), .gitignore, .gitattributes, outputs/README.md.

The legend is a draft written from the values in inputs/. Everything here is written again whenever the figure is
drawn: edit the copy in the manuscript repository, not the one in the run folder.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import pandas as pd

PACKAGES = ("numpy", "scipy", "pandas", "matplotlib", "pillow")
MIN_REPLICAS = 3                                       # as in figure_code/panels.py: error bars from here on
SEM_REASON = ("Scanning electron microscopy: the microscope writes each field as a native TIFF with the acquisition "
              "metadata embedded; no other acquisition file exists. The simulation has none.")
TITLE = {"hek_fibsem": "Simulated Qt–Ftn agglomeration compared with FIB-SEM of a HEK293T cell",
         "neuron_fibsem": "Simulated Qt–Ftn agglomeration compared with FIB-SEM of neurons",
         "neuron_sem": "Simulated Qt–Ftn agglomeration compared with SEM of neurons"}
NAMES = {"hek": "HEK293T cell", "baseline": "baseline neuron", "glutamate": "glutamate-stimulated neuron",
         "simulation": "simulation"}


class _Inputs:
    def __init__(self, folder: Path):
        self.dir = folder / "inputs"

    def json(self, name):
        return json.loads((self.dir / f"{name}.json").read_text(encoding="utf-8"))

    def csv(self, name):
        return pd.read_csv(self.dir / f"{name}.csv", keep_default_na=False, na_values={"nn_nm": [""]})


def _replicas(n: int) -> str:
    return "one simulation run" if n == 1 else f"{n} simulation runs"


def _edge(model: dict) -> str:
    x = [v / 1000 for v in model["snapshot_cube_nm"]]
    return f"{x[0]:g}-µm cube" if len(set(x)) == 1 else " × ".join(f"{v:g}" for v in x) + " µm"


def _box(nm) -> str:
    return " × ".join(f"{v / 1000:g}" for v in nm) + " µm"


def legend_model(model: dict) -> list[str]:
    """Panels a and b, the same in every figure."""
    m = model
    bond = ""
    if m["bond_geometry"] == "anchored":
        wobble = m["anchor_wobble_nm"]
        bond = (" Each bond is anchored on the surfaces of its two particles and can tilt"
                + (f" (root-mean-square sideways displacement of its anchors, {wobble:g} nm)." if wobble is not None
                   else " freely."))
    a = (f"a, Coarse-grained Brownian-dynamics model. Qt (diameter {2 * m['qt_radius_nm']:g} nm) and Ftn ("
         f"{2 * m['ft_radius_nm']:g} nm) diffuse as spheres. Ftn binds Qt at contact at a rate proportional to the "
         f"calcium loading of calmodulin, f (kon = {m['k_on_per_s']:,g} s⁻¹ at full loading); every bond breaks at the "
         f"rate koff(f), which falls from {m['k_off_free_per_s']:g} s⁻¹ without calcium to {m['k_off_ca_per_s']:g} s⁻¹ "
         f"at full loading. r0, center-to-center distance of a bond.{bond} {_inset(m)}")
    *first, last = [f"{t:g}" for t in m["snapshot_times_s"]]
    times = f"{', '.join(first)} and {last}" if first else last
    b = (f"b, Simulated particles at {times} s in a {_edge(m)} cut out of the simulation box ({_box(m['box_nm'])}; "
         f"{m['qt_per_um3']:g} Qt and {m['ft_per_um3']:g} Ftn per µm³). Scale bar, 500 nm.")
    return [a, b]


def _inset(m: dict) -> str:
    """The inset of panel a ends at the time of the compared frame."""
    t0, t1, end = m["t_influx_start_s"], m["t_influx_end_s"], m["time_s"]
    influx = f"{t0:g}–{t1:g} s" if t1 <= end + 1e-6 else f"from {t0:g} s; it lasts until {t1:g} s"
    return f"Inset, loading until {end:g} s, the time of the compared frame; gray, Ca²⁺ influx ({influx})."


def _error_bars(n: int) -> str:
    return f" Simulation bars, mean ± s.d. of {n} runs; dots, single runs." if n >= MIN_REPLICAS else ""


def _density_note(x: _Inputs) -> str:
    """Where the Qt of the compared cell lie, if they fill little of the imaged volume."""
    notes = []
    for name, p in x.csv("particles").groupby("dataset", sort=False):
        box = x.json("boxes")[name]
        size = [n * box["voxel_nm"] for n in box["volume_voxels_zyx"][::-1]]
        for axis, length in zip("xyz", size):
            lo, hi = p[f"{axis}_nm"].min(), p[f"{axis}_nm"].max()
            if name != "simulation" and (hi - lo) < 0.8 * length:
                notes.append(f"the Qt of the {NAMES[name]} lie between {axis} = {lo / 1000:.1f} and {hi / 1000:.1f} µm "
                             f"of {length / 1000:.1f} µm")
    return " Densities refer to the whole imaged volume; " + "; ".join(notes) + "." if notes else ""


def legend_fibsem(x: _Inputs, record: dict, model: dict, numbers: dict) -> list[str]:
    s, em = record["settings"], record["compared_dataset"]
    dens = x.csv("densities")
    n_rep = len(record["replicas"])
    nn = x.csv("nearest_neighbour")
    nn_max = {"hek": 200, "glutamate": 300}[em]             # as in figure_code/render_fibsem.py
    beyond = ", ".join(f"{NAMES[k]} {100 * (g['nn_nm'].dropna() > nn_max).mean():.1f}%"
                       for k, g in nn.groupby("dataset", sort=False))
    sim_um3 = dens.loc[dens["dataset"] == "simulation", "volume_um3"].iloc[0]
    em_um3 = {k: dens.loc[dens["dataset"] == k, "volume_um3"].iloc[0] for k in dens["dataset"].unique()
              if k != "simulation"}
    vol = ", ".join(f"{NAMES[k]} {v:.1f} µm³" for k, v in em_um3.items())
    edge = " Qt cut by a face of the volume are left out, as in the segmentation." if record["edge_removed"] else ""
    sizes = x.csv("equal_size")
    shown = "/".join(dict.fromkeys(str(v) for v in sizes["target_qt"])) if len(sizes) else "equal numbers of"
    df = ", ".join(f"{NAMES[k]} {numbers[k]['D_f']:.2f}" for k in (em, "simulation")
                   if numbers[k].get("D_f") is not None)
    return [
        f"c, Qt in the imaged volume{'s' if len(em_um3) > 1 else ''} ({vol}) and in a virtual volume of the "
        f"simulation at {model['time_s']:g} s, not larger than that of the {NAMES[em]} ({sim_um3:.1f} µm³). "
        f"Particles of one agglomerate share a color; dark gray particles are not part of agglomerates. Raw "
        f"images are shown on the three far faces of the boxes.{edge} Agglomerates in all panels: DBSCAN, ε = {s['eps_nm']:g} nm, at least {s['min_samples']} Qt.",
        f"d, Qt and agglomerates per volume.{_density_note(x)}{_error_bars(n_rep)}",
        f"e, Nearest-neighbor distances between Qt centers. Distances above {nn_max} nm are not shown ({beyond}).",
        "f, Pair-correlation function g(r) of the Qt in agglomerates; numbers, position of the highest peak.",
        f"g, Number of Qt against radius of gyration of every agglomerate. Dashed lines, fits N ~ Rg^Df to agglomerates "
        f"of at least {numbers[em]['D_f_min_qt']} Qt" + (f" (Df: {df})." if df else "."),
        f"h, Agglomerates of about {shown} Qt, longest axis horizontal. Scale bar, 100 nm.",
        f"i, Share of the Qt in agglomerates of each size; 1, no other Qt within {s['eps_nm']:g} nm; 2–4, in a small "
        f"group outside the agglomerates (Qt within {s['eps_nm']:g} nm of each other).",
        "j, Convex-hull volume of the agglomerates; numbers, median and number of agglomerates.",
        "k, Number of bonds of the bound particles in the simulation.",
        f"Experimental data are from one volume of one cell per condition; simulation, {_replicas(n_rep)}. Analyses "
        "are descriptive."]


def legend_sem(x: _Inputs, record: dict, model: dict, numbers: dict) -> list[str]:
    n = numbers
    section = x.json("section")
    per_unit = {"replica": "runs", "block": "blocks of consecutive sections"}[n["simulation"]["unit"]]
    fields, cells = n["sem"]["qt_per_um2_fields"]["n"], n["sem"]["qt_per_um2_cells"]["n"]
    least = section["min_agglomerates_per_field"]
    selected = ("" if not least else f" Experiment and simulation: only fields with at least {least} "
                f"agglomerate{'s' if least > 1 else ''} are used in panels d–j.")
    cut = " Agglomerates touching the edge of a field are left out of g and j." if section["edge_agglomerates_excluded"] else ""
    thick = f"{section['section_nm']:g}-nm"
    fits = ", ".join(f"{k} {v['D']:.2f}" for k, v in (("SEM", n["sem"]), ("simulation", n["simulation"]))
                     if v["D"] is not None)
    return [
        f"c, Left, SEM image of a glutamate-stimulated neuron, without and with the outlines of "
        f"the Qt (colors, agglomerates; white, other Qt). Right, virtual SEM image of the simulation at "
        f"{model['time_s']:g} s: a {thick} section is cut from the box (dashed, field of view) and the profiles of "
        f"its Qt (side view: orange, in the section) are projected; of all virtual fields, the one with the "
        f"largest agglomerate is shown. Profiles below {section['min_profile_nm']:g} nm are not counted, overlapping ones merge. Scale bars, 500 nm.",
        f"d, Qt and agglomerates per image area. Dots, SEM fields ({fields}) and cells ({cells}), virtual fields "
        f"({n['simulation']['qt_per_um2_fields']['n']}); lines, median and 95% bootstrap interval.{selected}",
        "e, Nearest-neighbor distances between Qt; numbers, center of the highest bin.",
        "f, Pair-correlation function in the image plane (bands, 95% bootstrap interval); dashed, randomly placed Qt.",
        f"g, Number of Qt against radius of gyration of every agglomerate; dashed lines, fits N ~ Rg^D"
        + (f" (D: {fits})." if fits else "."),
        "h, Diameter of the Qt profiles.",
        "i, Share of the Qt in linked groups of each size (bars, 95% bootstrap interval).",
        f"j, Convex-hull area of the agglomerates; numbers, median and number of agglomerates.{cut}",
        "k, Number of bonds of the bound particles in the simulation." + _error_bars(len(record["replicas"])),
        "Agglomerates: at least 5 Qt linked by distances of at most 75 nm. Bootstrap: SEM cells, simulation "
        f"{per_unit} (n = {n['simulation']['n_units']}) resampled. Simulation, {_replicas(len(record['replicas']))}."]


def legend(folder: Path, mode: str) -> str:
    """The draft legend, one paragraph."""
    x = _Inputs(folder)
    record, model, numbers = x.json("prepared"), x.json("model"), x.json("numbers")
    own = legend_sem if mode == "neuron_sem" else legend_fibsem
    return " ".join([f"Figure XXX | {TITLE[mode]}.", *legend_model(model), *own(x, record, model, numbers)])


# ------------------------------------------------------------------------------------------------ the files
def _format_declarations(mode: str, n_rep: int) -> dict:
    sem = mode == "neuron_sem"
    bars = ({"value": "95% confidence interval", "reason": "Panels d, f and i show 95% bootstrap intervals (legend); "
             "bars of panel k as in the FIB-SEM figures."} if sem else
            {"value": "s.d.", "reason": f"Simulation bars of panels d and i–k show mean and s.d. of {n_rep} runs; the "
             "experiment is one volume per condition."} if n_rep >= MIN_REPLICAS else
            {"value": "none", "reason": "One volume per condition and fewer than three simulation runs."})
    return {"scale_bar": {"value": True, "reason": "500 nm in panels b and c; the sketches have labelled sizes." if sem
                          else "500 nm in panel b, 100 nm in panel h; the boxes of panel c have axes in µm."},
            "error_bars": bars,
            "panel_labels_on_images": {"value": sem, "reason": "The scale-bar value stands on two images and the "
                                       "section thickness on the side view of panel c." if sem else
                                       "Axis labels of panel c lie beside its images; all letters are outside."}}


def _json(path: Path, d: dict) -> None:
    path.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_folder_files(folder: Path, mode: str) -> None:
    """Write the files of the manuscript repository around a drawn figure (existing ones are replaced)."""
    name, today = folder.name, datetime.date.today().isoformat()
    record = json.loads((folder / "inputs" / "prepared.json").read_text(encoding="utf-8"))
    sem, text = mode == "neuron_sem", legend(folder, mode)
    main = f"{name}_final_figure"
    source = ("EM data: " + ", ".join(Path(f["path"]).name for e in record["em"].values() for f in e["inputs"])
              + "." if not sem else
              f"EM data: the SEM reference {record['sem_reference']} of qtft-EMcomparison.")
    (folder / "02_code" / "requirements.txt").write_text("".join(f"{p}\n" for p in PACKAGES))
    (folder / "README.md").write_text(f"""# {name}

![Assembled figure](outputs/{main}.png)

<!-- figure-legend:start -->
{text}
<!-- figure-legend:end -->

DRAFT, not reviewed; see [STATUS.md](STATUS.md). 180 × 170 mm; vector versions: [PDF](outputs/{main}.pdf), [SVG](outputs/{main}.svg).

## Render (from Git alone)

    python figures/{name}/02_code/render.py

Needs {", ".join(PACKAGES)} and Arial; up to 3 minutes. `inputs/` holds everything that is drawn; nothing is computed
in `02_code/` beyond histograms, medians, and means and standard deviations over the simulation runs.

## Rebuild of the inputs

In the simulation run `{record["run_name"]}`, with qtft (simulation) and qtft-EMcomparison (commit `{record["qtft_em_commit"]}`):
`qtft.manuscript_export(run)`, then `qtft_em.manuscript.manuscript_figures(run)`. `inputs/prepared.json` records
the run, the frame, all settings and the checksums of the source files. {source}
""", encoding="utf-8")
    (folder / "LEGEND.md").write_text(f"""# {TITLE[mode]}

**Figure identifier:** `{name}`
**Status:** draft written from the values in `inputs/` when the figure was made ({today}); not reviewed. The final
legend is written and approved in the manuscript Google Doc.

{text}

**Legend versus the generated figure:** written from the same values; not checked by hand.

**Open questions / missing information:** stimulation protocol of the EM samples; final simulation run.
""", encoding="utf-8")
    (folder / "STATUS.md").write_text(f"""# Status ({today}): DRAFT, not reviewed

- Made from the simulation run `{record["run_name"]}` ({_replicas(len(record["replicas"]))}, frame at {record["time_s"]:g} s).
- {source}
- Not done: scientific review, approval of the legend, test of the vector files in Illustrator or Inkscape.
""" + ("- Baseline: segmentation not curated by hand, unlike the glutamate volume.\n" if mode == "neuron_fibsem" else ""),
                                      encoding="utf-8")
    (folder / "AGENTS.md").write_text(f"""# Agent rules for {name}

- Default mode is `render`. `inputs/` comes from qtft and qtft-EMcomparison: never edit it by hand, rebuild it there.
- Experiment and simulation go through the same analysis; do not change settings for only one of them.
- Do not claim anything that was not run; keep STATUS.md honest.
""", encoding="utf-8")
    _json(folder / "BUILD_MODES.json", {
        "schema": 1, "render_scripts": ["02_code/render.py"], "source_driver_relative_path": None,
        "rebuild_note": "No wrapper rebuild: the inputs are made by qtft and qtft-EMcomparison (README.md).",
        "required_outputs": [f"{main}.pdf", f"{main}.svg", f"{main}.png", f"{name}_numbers_for_legend.txt"]})
    _json(folder / "TESTED_ENVIRONMENT.json", {"python": platform.python_version(), **{p: version(p) for p in PACKAGES},
                                               "font": "Arial", "tested_os": platform.system(), "scope": "Render from inputs/."})
    (folder / ".gitignore").write_text("provenance/\n__pycache__/\n")
    (folder / ".gitattributes").write_text("# Keep bytes exactly as built (hashes in manifest.json depend on them).\n"
                                           "* -text\noutputs/*.svg -text -whitespace\n")
    (folder / "outputs" / "README.md").write_text(
        f"# Outputs\n\nDeliverable: `{main}.pdf` (also SVG and PNG). `{name}_numbers_for_legend.txt`: quoted numbers.\n",
        encoding="utf-8")
    if sem:
        vendor, extra = {"status": "NOT_APPLICABLE", "reason": SEM_REASON}, {}
    else:
        vendor = {"status": "MISSING", "reason": "The EM panels are made from FIB-SEM image stacks and masks whose native "
                                                 "acquisition files have not been supplied; the simulation has none."}
        extra = {"exports_committed_without_receipt": {
            "reason": "The FIB-SEM acquisition files are missing, so a build receipt cannot be issued; the exports "
                      "come from the committed code and inputs.", "declared": today}}
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "manifest.json"
                   and "__pycache__" not in p.parts and "provenance" not in p.relative_to(folder).parts)
    _json(folder / "manifest.json", {
        "schema": 1, "figure_id": name, "status": "DRAFT_NOT_REVIEWED",
        "figure_type": "not yet assigned (main or supplementary)", "scientific_legend_approval": "PENDING",
        "scope": f"{TITLE[mode]} (descriptive).", "source_run": record["run_name"],
        "vendor_acquisition_files": vendor, **extra,
        "format_declarations": _format_declarations(mode, len(record["replicas"])),
        "files_in_git": {p.relative_to(folder).as_posix(): {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                                           "bytes": p.stat().st_size} for p in files}})
