"""Draws the simulation figure next to FIB-SEM data from inputs/: python 02_code/render.py → outputs/

Needs numpy, scipy, pandas, matplotlib and Arial; nothing else. a model, b snapshots of the simulation, c imaged boxes
and simulation box, d densities, e nearest-neighbour distances, f pair correlation, g size against radius of gyration,
h agglomerates of similar size, i Qt per agglomerate size, j agglomerate volumes, k bonds per particle.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import panels as p  # noqa: E402

# dataset: (heading of its box, short name, colour); the last experiment is the one compared in f–j
EXPERIMENTS = {
    "baseline": ("Baseline neuron (FIB-SEM)", "Baseline", "#3a3a3a"),
    "glutamate": ("Glutamate neuron (FIB-SEM)", "Glutamate", "#0072B2"),
    "hek": ("HEK293T cell (FIB-SEM)", "HEK", "#000000"),
}
NN_MAX_NM = {"glutamate": 300, "hek": 200}                  # range of panel e
VOLUME_EDGES = {"glutamate": p.VOLUME_EDGES_FINE, "hek": p.VOLUME_EDGES}   # panel j: neuron volumes span few decades
SPHERES = {"hek": "#6b7b8c"}                                # panel h: grey, black spheres would show no shape
COLUMNS, WIDTH, HEIGHT = (10, 56, 102, 148), 31, 26        # panels e–g, k (mm)
ROW_C, ROW_D, ROW_H = 43.1, 93, 134


def main():
    p.set_style()
    record, boxes, numbers, model = (p.values(n) for n in ("prepared", "boxes", "numbers", "model"))
    shown = [n for n in EXPERIMENTS if n in boxes]
    em = record["compared_dataset"]
    nn_max = NN_MAX_NM[em]
    volume_edges = VOLUME_EDGES[em]
    headings = [(n, EXPERIMENTS[n][0], EXPERIMENTS[n][2]) for n in shown] + [
        (p.SIM, f"Simulation, {p._influx_label(model['time_s'], model)}", p.SIM_COLOR)]
    everything = [(n, *EXPERIMENTS[n][1:]) for n in shown] + [(p.SIM, "Simulation", p.SIM_COLOR)]
    pair = [d for d in everything if d[0] in (em, p.SIM)]
    agg = p.table("agglomerates")
    page = p.Page()

    page.letter(0, 1, "a", "Model")
    p.panel_model(page, 2, 4, model, p.table("calcium"))
    page.letter(90, 1, "b")
    p.panel_snapshots(page, 90, 5.5, model, p.table("snapshots"))
    page.letter(0, ROW_C, "c")
    p.panel_boxes(page, ROW_C + 0.2, headings, boxes, p.table("particles"), centre=len(shown) == 1)

    short = [(n, "Sim." if n == p.SIM else label, c) for n, label, c in everything]
    page.letter(0, ROW_D - 5, "d")
    p.panel_densities(page, 9, ROW_D, HEIGHT, short, p.table("densities"),
                      [("qt_per_um3", "Qt per µm³"), ("agglomerates_per_um3", "Agglomerates per µm³")])
    page.letter(47, ROW_D - 5, "e")
    beyond = p.panel_nearest(page.axes(COLUMNS[1], ROW_D, WIDTH, HEIGHT), everything, p.table("nearest_neighbour"),
                             nn_max)
    page.letter(93, ROW_D - 5, "f")
    p.panel_pair_correlation(page.axes(COLUMNS[2], ROW_D, WIDTH, HEIGHT), pair, p.table("pair_correlation"), numbers)
    page.letter(139, ROW_D - 5, "g")
    p.panel_gyration(page.axes(COLUMNS[3], ROW_D, WIDTH, HEIGHT), pair, agg, numbers)

    page.letter(0, ROW_H - 6, "h", "Agglomerates of similar size")
    p.panel_equal_size(page, 2, ROW_H - 2, 55, 33, pair, p.table("equal_size"), SPHERES)
    page.letter(60, ROW_H - 6, "i")
    groups = p.table("group_sizes")
    p.panel_group_sizes(page.axes(68, ROW_H, 27, HEIGHT - 1), pair, groups[groups["dataset"].isin([em, p.SIM])])
    page.letter(99, ROW_H - 6, "j")
    p.panel_size_histogram(page.axes(107, ROW_H, 29, HEIGHT - 1), pair, agg, "hull_volume_um3", volume_edges,
                           "Agglomerate volume (×10$^{-3}$ µm³)")
    page.letter(139, ROW_H - 6, "k")
    p.panel_coordination(page.axes(COLUMNS[3], ROW_H, WIDTH, HEIGHT - 1), p.table("coordination"))

    page.save(record["figure"])
    p.save_numbers(record["figure"], numbers, [
        f"{n}, Qt with a nearest neighbour beyond {nn_max} nm (not in panel e): {v}" for n, v in beyond.items()])


if __name__ == "__main__":
    main()
