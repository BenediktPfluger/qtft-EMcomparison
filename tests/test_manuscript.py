"""Prepared inputs of the manuscript figures (qtft_em.manuscript) on synthetic data; slow: the real EM data."""

import hashlib
import importlib
import json
import re
import subprocess
import sys

import matplotlib
import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy.spatial import ConvexHull

matplotlib.use("Agg")

from matplotlib.image import imread, imsave  # noqa: E402

from qtft_em.manuscript import FIGURES, ManuscriptSettings, em_inputs, manuscript_figures, prepare  # noqa: E402
from qtft_em.manuscript.agglomerates import dbscan_labels, hull_volumes, sphere_volume  # noqa: E402
from qtft_em.manuscript.figure import CODE, draw  # noqa: E402
from qtft_em.manuscript import folder_files  # noqa: E402
from qtft_em.manuscript.particles import (particles_from_labels, particles_from_mask,  # noqa: E402
                                          reduce_labels)
from qtft_em.manuscript.prepare import bound_shares, size_shares, snapshot_cutout  # noqa: E402
from test_simulation import write_export  # noqa: E402

R = 27.5


def blob(centre, n_side=2, step=50.0):
    """n_side³ spheres on a cubic lattice around a centre."""
    g = (np.indices((n_side,) * 3).reshape(3, -1).T - (n_side - 1) / 2) * step
    return np.asarray(centre, float) + g


# ------------------------------------------------------------------------------------------------ agglomerates
def test_dbscan_labels():
    P = np.vstack([blob((500, 500, 500)), blob((500, 500, 1500), 3), [[900, 900, 900]], blob((100, 100, 100))[:4]])
    lab = dbscan_labels(P, 75, 4)
    assert sorted(np.bincount(lab)[1:]) == [4, 8, 27]
    assert lab[8 + 27] == 0 and len(set(lab[:8])) == 1 and len(set(lab[8:35])) == 1
    assert (dbscan_labels(P, 10, 5) == 0).all() and len(dbscan_labels(np.zeros((0, 3)), 75, 5)) == 0


def test_sphere_volume_is_a_reduced_mask():
    """The label volume equals spheres rasterised on 4 nm voxels, reduced to 8 nm blocks as the manuscript does."""
    P = np.array([[40.0, 61.3, 52.1], [100.2, 61.3, 52.1], [8.0, 20.0, 20.0]])        # the last one sticks out
    size = np.array([132, 120, 108])                       # odd number of voxels along z (33) and x (27)
    count, number = sphere_volume(P, R, size, 4.0, 2)
    grid = (np.indices(size // 4).reshape(3, -1).T + 0.5) * 4
    mask = np.zeros(tuple(size // 4), int)
    for k, p in enumerate(P, start=1):
        mask.reshape(-1)[((grid - p) ** 2).sum(1) <= R ** 2] = k
    pad = np.pad(mask, [(0, n % 2) for n in mask.shape])
    b = pad.reshape(pad.shape[0] // 2, 2, pad.shape[1] // 2, 2, pad.shape[2] // 2, 2)
    inner = tuple(slice(0, n // 2) for n in mask.shape)     # whole blocks (half ones also hold the padding)
    assert count.shape == b.shape[::2]
    assert np.array_equal(count[inner], (b > 0).sum((1, 3, 5))[inner])
    assert np.array_equal(number[inner] > 0, b.max((1, 3, 5))[inner] > 0)


def test_hull_volumes():
    P = np.vstack([blob((200, 200, 200)), blob((200, 200, 700), 3)])
    labels = np.repeat([1, 2], [8, 27])
    _, number = sphere_volume(P, R, (1000, 1000, 1000), 4.0, 2)
    v = hull_volumes(number, labels, 8.0)
    for k in (1, 2):
        blocks = np.argwhere(np.isin(number, np.flatnonzero(labels == k) + 1))
        corners = np.vstack([blocks + [i, j, m] for i in (0, 1) for j in (0, 1) for m in (0, 1)])
        assert v[k] == pytest.approx(ConvexHull(corners * 0.008).volume, rel=1e-9)
    assert 0.0005 < v[1] < v[2]
    assert hull_volumes(number, np.zeros(35, int), 8.0) == {}


def test_size_shares():
    """Alone, in a small linked group outside the agglomerates, in an agglomerate of 5 and one of 7."""
    pts = np.array([[0, 0, 0], [1000, 0, 0], [1050, 0, 0], [2000, 0, 0]]
                   + [[3000 + 10 * i, 0, 0] for i in range(5)] + [[4000 + 10 * i, 0, 0] for i in range(7)], float)
    labels = np.r_[0, 0, 0, 0, np.full(5, 1), np.full(7, 2)]
    assert size_shares(pts, labels, [(5, 6), (7, None)], 75.0) == [("1", 2), ("2–4", 2), ("5–6", 5), ("7+", 7)]


# ------------------------------------------------------------------------------------------------ EM inputs
VOXELS = (101, 150, 200)         # 404 x 600 x 800 nm


R_EM = 22.0                      # fake cages: smaller than their distance, so that the binary mask separates them


def fake_data(root):
    """The raw data folders of the three FIB-SEM datasets: a mask and an image each."""
    rng = np.random.default_rng(0)
    P = np.vstack([blob((150, 150, 150)), blob((250, 420, 500), 3), [[60, 500, 100]]])
    vox = np.indices(VOXELS).reshape(3, -1).T
    mask = np.zeros(VOXELS, np.uint16)
    for k, q in enumerate(P, start=1):
        mask.reshape(-1)[((vox * 4 - q) ** 2).sum(1) <= R_EM ** 2] = k + 10
    for name, src in em_inputs.SOURCES.items():
        m = mask.copy()
        m[90, 20, 20:24] = 5                                            # a speck
        if name == "baseline":
            m[40:50, -10:, 180:190] = 6                                 # a particle cut by a face
        d = root / src.folder / "raw"
        d.mkdir(parents=True)
        tifffile.imwrite(d / src.mask_file, (m > 0).astype(np.uint8) * 255 if src.binary else m)
        tifffile.imwrite(d / src.image_file, rng.integers(0, 255, VOXELS, dtype=np.uint8))
    return root


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return fake_data(tmp_path_factory.mktemp("em"))


def test_particles_from_labels():
    lab = np.zeros((20, 20, 20), np.uint16)
    lab[5:8, 5:8, 5:8], lab[0:3, 10:13, 10:13], lab[12:15, 12:15, 12:16], lab[17, 3, 3] = 7, 3, 9, 4
    t, ids = particles_from_labels(lab, 27, True)
    assert t["voxels"].tolist() == [27, 36] and t.loc[0, ["z_vox", "y_vox", "x_vox"]].tolist() == [6, 6, 6]
    assert np.array_equal(ids, np.select([lab == 7, lab == 9], [1, 2]))
    assert len(particles_from_labels(lab, 27, False)[0]) == 3 and len(particles_from_labels(lab, 1, False)[0]) == 4
    assert len(particles_from_labels(lab * 0, 1, True)[0]) == 0


def test_particles_from_mask():
    """Touching spheres are split, a single one and a speck are not."""
    vox = np.indices((40, 60, 40)).reshape(3, -1).T
    mask = np.zeros((40, 60, 40), bool)
    for c in ((20, 15, 20), (20, 29, 20), (20, 50, 20)):
        mask.reshape(-1)[((vox - c) ** 2).sum(1) <= 7.3 ** 2] = True
    mask[2, 2, 2] = True
    t, ids = particles_from_mask(mask, 200, 1900, 7, 1.0)
    assert len(t) == 3 and np.allclose(sorted(t["y_vox"]), [15, 29, 50], atol=0.5)
    assert np.array_equal(np.bincount(ids.ravel())[1:], t["voxels"])
    assert len(particles_from_mask(mask, 200, 10 ** 6, 7, 1.0)[0]) == 2


def test_reduce_labels():
    ids = np.zeros((5, 4, 6), np.uint16)
    ids[0, 0, 0], ids[1, 1, 1], ids[4, 3, 5] = 2, 7, 3
    count, number = reduce_labels(ids, 2)
    assert count.shape == (3, 2, 3) and count[0, 0, 0] == 2 and number[0, 0, 0] == 7
    assert count[2, 1, 2] == 1 and number[2, 1, 2] == 3 and count.sum() == 3


def test_load_cell(data):
    up, down, base = (em_inputs.load_cell(n, data) for n in ("glutamate", "hek", "baseline"))
    assert len(up.points) == len(down.points) == len(base.points) == 36  # no speck, no particle cut by a face
    assert np.allclose(up.size_zyx, [404, 600, 800]) and np.allclose(up.radius_nm, R_EM, atol=0.5)
    turned = down.points.copy()                                         # turned over: z upward
    turned[:, 0] = 404 - turned[:, 0]
    by_place = lambda a: a[np.lexsort(a.T)]                             # noqa: E731  (the two number differently)
    assert np.allclose(by_place(turned), by_place(up.points))
    assert np.array_equal(down.number > 0, (up.number > 0)[::-1])
    image = tifffile.imread(data / "hek_fibsem" / "raw" / em_inputs.SOURCES["hek"].image_file)
    assert np.array_equal(down.faces["floor"], image[-1][::4, ::4])
    assert np.array_equal(down.faces["back"], image[:, -1][::4, ::4][::-1])
    assert np.array_equal(down.faces["left"], image[:, :, 0][::4, ::4][::-1])
    image = tifffile.imread(data / "neuron_fibsem" / "raw" / em_inputs.SOURCES["glutamate"].image_file)
    assert np.array_equal(up.faces["floor"], image[0][::4, ::4])
    for c in (up, down):                                                # every particle lies in its own blocks
        for k, p in enumerate(c.points, start=1):
            mid = (np.argwhere(c.number == k).mean(0) + 0.5) * c.block_nm
            assert np.abs(mid - p).max() < 9                            # the turned volume is off by half a block
    with pytest.raises(FileNotFoundError, match="raw data of hek missing"):
        em_inputs.load_cell("hek", data / "missing")


def test_cell_made_again_after_a_change(tmp_path, monkeypatch):
    fake_data(tmp_path)
    em_inputs.load_cell("baseline", tmp_path)
    made = []
    build = em_inputs.build_cell
    monkeypatch.setattr(em_inputs, "build_cell", lambda *a: made.append(a) or build(*a))
    em_inputs.load_cell("baseline", tmp_path)
    assert not made
    src = em_inputs.SOURCES["baseline"]
    mask = tmp_path / src.folder / "raw" / src.mask_file
    m = tifffile.imread(mask)
    m[m == 11] = 0
    tifffile.imwrite(mask, m)
    assert len(em_inputs.load_cell("baseline", tmp_path).points) == 35 and len(made) == 1
    monkeypatch.setattr(em_inputs, "VERSION", 99)
    em_inputs.load_cell("baseline", tmp_path)
    assert len(made) == 2


# ------------------------------------------------------------------------------------------------ prepare
def fake_run(root, box=1000.0, n_replicas=2, wobble=7.0):
    rng = np.random.default_rng(1)
    xyz = {f"rep_{k + 1:02d}": np.vstack([blob(rng.random(3) * box, 3), blob(rng.random(3) * box),
                                          rng.random((20, 3)) * box]) for k in range(n_replicas)}
    run = write_export(root / "run", xyz, box=box)
    (run / "params.json").write_text(json.dumps({"params": {"box_length": box, "boundary": "periodic"}}))
    d = run / "manuscript_figures" / "simulation_data"
    d.mkdir(parents=True)
    snap = pd.concat([pd.DataFrame({"time_s": t, "step": s, "particle_id": np.arange(1, 41),
                                    "species": ["Qt"] * 20 + ["Ft"] * 20, "x_nm": rng.random(40) * box,
                                    "y_nm": rng.random(40) * box, "z_nm": rng.random(40) * box, "n_bonds": 0})
                      for t, s in ((10.0, 50), (40.0, 100))])
    snap.to_csv(d / "snapshots.csv", index=False)
    pd.DataFrame([(r, sp, b, n) for r in xyz for sp in ("Qt", "Ft") for b, n in ((0, 5), (1, 3), (2, 1))],
                 columns=["replica", "species", "n_bonds", "n_particles"]).to_csv(d / "coordination.csv", index=False)
    pd.DataFrame({"time_s": [0, 40.0], "calcium_uM": [0.1, 1], "loading": [0, 1.0]}).to_csv(d / "calcium.csv",
                                                                                            index=False)
    (d / "metadata.json").write_text(json.dumps({
        "run_name": run.name, "replicas": list(xyz), "coordination": {"step": 100, "time_s": 40.0},
        "snapshots": {"times_s": [10.0, 40.0]}, "periodic": True, "box_size_xyz_nm": [box] * 3,
        "model": {"qt_radius_nm": R, "ft_radius_nm": 12.0, "bond_r0_nm": 39.5, "bond_geometry": "anchored",
                  "k_on_per_s": 1200.0, "k_off_ca_per_s": 0.1, "k_off_free_per_s": 1.0, "qt_per_um3": 30.0,
                  "ft_per_um3": 300.0,
                  "anchor_wobble_nm": wobble, "t_influx_start_s": 10.0, "t_influx_end_s": 40.0}}))
    return run


SMALL = ManuscriptSettings(equal_sizes_neuron=(8, 27), equal_sizes_hek=(8, 27))


@pytest.fixture(scope="module")
def prepared(data, tmp_path_factory):
    run = fake_run(tmp_path_factory.mktemp("sim"))
    return run, prepare(run, settings=SMALL, data_dir=data)


def test_prepare_fibsem(prepared, data):
    run, done = prepared
    assert set(done) == {"hek_fibsem", "neuron_fibsem"}                 # 1 µm box: no SEM figure
    for mode, names in (("hek_fibsem", {"hek", "simulation"}),
                        ("neuron_fibsem", {"baseline", "glutamate", "simulation"})):
        d = done[mode]
        assert d == run / "manuscript_figures" / FIGURES[mode] / "inputs"
        dens = pd.read_csv(d / "densities.csv", keep_default_na=False)
        part = pd.read_csv(d / "particles.csv", keep_default_na=False)
        agg = pd.read_csv(d / "agglomerates.csv", keep_default_na=False)
        assert set(dens["dataset"]) == names and list(dens["replica"]).count("rep_02") == 1
        for r in dens.itertuples():                                     # the tables agree with each other
            here = lambda t: t[(t["dataset"] == r.dataset) & (t["replica"] == r.replica)]  # noqa: E731, B023
            assert len(here(part)) == r.n_qt and len(here(agg)) == r.n_agglomerates
            assert here(agg)["n_qt"].sum() == (here(part)["agglomerate"] > 0).sum()
        groups = pd.read_csv(d / "group_sizes.csv", keep_default_na=False)
        assert np.allclose(groups.groupby(["dataset", "replica"])["percent"].sum(), 100)
        em = [n for n in names if n in ("hek", "glutamate")][0]
        e = agg[agg["dataset"] == em]
        assert sorted(e["n_qt"]) == [8, 27] and (e["hull_volume_um3"].astype(float) > 0).all()
        curves = pd.read_csv(d / "pair_correlation.csv", keep_default_na=False)
        assert set(curves["dataset"]) <= {em, "simulation"}
        boxes = json.loads((d / "boxes.json").read_text())
        for n in names:
            with np.load(d / f"volume_{n}.npz") as z:
                assert z["number"].max() <= boxes[n]["n_particles"]
                assert list(z["number"].shape) == [-(-v // 2) for v in boxes[n]["volume_voxels_zyx"]]
        assert boxes["simulation"]["volume_voxels_zyx"] == list(VOXELS) and boxes["simulation"]["faces"] == []
        assert (d / f"face_{em}_floor.png").exists() and not (d / "face_simulation_floor.png").exists()
        rec = json.loads((d / "prepared.json").read_text())
        assert rec["run_name"] == run.name and rec["compared_dataset"] == em and set(rec["em"]) == names - {"simulation"}
        assert rec["edge_removed"] == (mode == "neuron_fibsem")
        pair = pd.read_csv(d / "equal_size.csv").groupby(["target_qt", "dataset"])["n_qt"].agg(["first", "size"])
        assert (pair["first"] == pair["size"]).all() and pair.loc[(27, em), "first"] == 27


def test_edge_particles_removed(prepared):
    """Neuron: no simulated sphere reaches a face of its virtual volume; HEK: some may."""
    p = pd.read_csv(prepared[1]["neuron_fibsem"] / "particles.csv")
    p = p[p["dataset"] == "simulation"]
    size = np.array(VOXELS)[::-1] * 4
    assert (p[["x_nm", "y_nm", "z_nm"]].to_numpy() >= R - 0.01).all()
    assert (p[["x_nm", "y_nm", "z_nm"]].to_numpy() <= size - R + 0.01).all()


def test_shared_inputs(prepared):
    for d in prepared[1].values():
        c = pd.read_csv(d / "coordination.csv")
        assert (c["n_bonds"] > 0).all() and np.allclose(c.groupby(["replica", "species"])["percent_of_bound"].sum(), 100)
        model = json.loads((d / "model.json").read_text())
        assert model["ft_radius_nm"] == 12.0 and model["snapshot_cube_nm"] == [1000.0] * 3
        assert len(pd.read_csv(d / "snapshots.csv")) == 80                # box smaller than the cut-out: all of it


def test_bound_shares():
    """A replica without particles of some number of bonds counts as 0 % there."""
    rows = [("a", "Qt", 0, 9), ("a", "Qt", 5, 90), ("a", "Qt", 6, 10), ("b", "Qt", 5, 100), ("c", "Qt", 5, 7),
            ("a", "Ft", 1, 4), ("b", "Ft", 0, 3)]
    t = bound_shares(pd.DataFrame(rows, columns=["replica", "species", "n_bonds", "n_particles"]))
    qt = t[t["species"] == "Qt"].pivot(index="replica", columns="n_bonds", values="percent_of_bound")
    assert qt[6].tolist() == [10, 0, 0] and qt[5].tolist() == [90, 100, 100]
    assert t[t["species"] == "Ft"]["replica"].tolist() == ["a"]          # no bound Ft in b: no percentage
    assert bound_shares(pd.DataFrame(rows[:1], columns=["replica", "species", "n_bonds", "n_particles"])).empty


def test_snapshot_cutout():
    """The cube is the one closest to the average number of Qt, across the periodic faces."""
    rng = np.random.default_rng(2)
    xyz = rng.random((4000, 3)) * 3000
    xyz[:2000] = 100 + rng.random((2000, 3)) * 500                      # crowded corner
    snap = pd.DataFrame({"step": 1, "species": "Qt", "x_nm": xyz[:, 0], "y_nm": xyz[:, 1], "z_nm": xyz[:, 2]})
    for periodic in (True, False):
        cut, size = snapshot_cutout(snap, [3000] * 3, periodic)
        assert size == [1500.0] * 3 and abs(len(cut) - 500) < 60
        assert (cut[["x_nm", "y_nm", "z_nm"]].to_numpy() >= 0).all()
        assert (cut[["x_nm", "y_nm", "z_nm"]].to_numpy() < 1500).all()


def test_prepare_errors(tmp_path, data):
    run = fake_run(tmp_path)
    with pytest.raises(ValueError, match="unknown figure"):
        prepare(run, ["hek"], data_dir=data)
    with pytest.raises(ValueError, match="not possible"):
        prepare(run, ["neuron_sem"], data_dir=data)
    meta = run / "manuscript_figures" / "simulation_data" / "metadata.json"
    good = meta.read_text()
    meta.write_text(good.replace('"step": 100', '"step": 90'))
    with pytest.raises(ValueError, match="same run and frame"):
        prepare(run, data_dir=data)
    meta.unlink()
    with pytest.raises(FileNotFoundError, match="manuscript_export"):
        prepare(run, data_dir=data)
    meta.write_text(good)
    keep = run / "manuscript_figures" / FIGURES["hek_fibsem"] / "inputs"
    keep.mkdir(parents=True)
    (keep / "old.csv").write_text("x")
    with pytest.raises(FileNotFoundError):                              # a failing preparation keeps the old inputs
        prepare(run, ["hek_fibsem"], data_dir=tmp_path / "none")
    assert (keep / "old.csv").exists() and not keep.with_name("inputs.new").exists()
    prepare(run, ["hek_fibsem"], settings=SMALL, data_dir=data)
    assert not (keep / "old.csv").exists()


def test_run_without_agglomerates(tmp_path, data):
    """Nothing agglomerated: the figure inputs are written, without fits."""
    run = fake_run(tmp_path, n_replicas=1)
    csv = run / "em_export" / "qt_positions.csv"
    t = pd.read_csv(csv, keep_default_na=False)
    t = t.iloc[[0, 30, 40, 45]]
    t.to_csv(csv, index=False)
    d = prepare(run, ["hek_fibsem"], settings=SMALL, data_dir=data)["hek_fibsem"]
    n = json.loads((d / "numbers.json").read_text())["simulation"]
    assert n["n_agglomerates"] == 0 and n["D_f"] is None and n["hull_median_um3"] is None


# ------------------------------------------------------------------------------------------------ drawing
def check_svg(path):
    """Page 180 × 170 mm, Arial only, text 5–7 pt (panel letters 8 pt): the limits of the manuscript."""
    svg = path.read_text()
    w, h = (float(re.search(rf'{k}="([0-9.]+)pt"', svg).group(1)) / 72 * 25.4 for k in ("width", "height"))
    assert (w, h) == (pytest.approx(180, abs=0.1), pytest.approx(170, abs=0.1))
    fonts = re.findall(r"font: ([^;\"]+)", svg) + re.findall(r"font-family: ?([^;\"]+)", svg)
    sizes = {float(v) for f in fonts for v in re.findall(r"([0-9.]+)px", f)}
    sizes |= {float(v) for v in re.findall(r"font-size: ?([0-9.]+)px", svg)}
    assert fonts and all("Arial" in f for f in fonts), set(fonts)
    assert min(sizes) >= 5 and sorted(sizes)[-1] <= 8, sizes


FIBSEM = pytest.mark.parametrize("mode", ["hek_fibsem", "neuron_fibsem"])


@FIBSEM
def test_figure_fibsem(tmp_path, data, mode):
    """Drawn from its own folder, also after the folder was moved; three replicas (with error bars)."""
    run = fake_run(tmp_path, n_replicas=3)
    folder = manuscript_figures(run, [mode], SMALL, data)[mode]
    name = FIGURES[mode]
    assert sorted(p.name for p in (folder / "outputs").iterdir()) == [*(
        f"{name}_{e}" for e in ("final_figure.pdf", "final_figure.png", "final_figure.svg", "numbers_for_legend.txt")), "README.md"]
    check_svg(folder / "outputs" / f"{name}_final_figure.svg")
    for f in (folder / "02_code").glob("*.py"):
        assert not re.search(r"^\s*(from|import) +(qtft|\.)", f.read_text(), re.M), f.name
    moved = folder.rename(tmp_path / "elsewhere")
    check_folder(moved)
    first = {p: p.read_bytes() for p in (moved / "outputs").iterdir()}
    subprocess.run([sys.executable, "-I", str(moved / "02_code" / "render.py")], check=True, capture_output=True)
    assert {p: p.read_bytes() for p in (moved / "outputs").iterdir()} == first      # the same files again
    assert not list(moved.rglob("__pycache__"))


def check_folder(folder):
    """The files and rules of the manuscript repository for a figure folder."""
    manifest = json.loads((folder / "manifest.json").read_text())
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} - {"manifest.json"}
    assert set(manifest["files_in_git"]) == files
    for f, r in manifest["files_in_git"].items():
        assert hashlib.sha256((folder / f).read_bytes()).hexdigest() == r["sha256"]
    assert {"README.md", "LEGEND.md", "STATUS.md", "AGENTS.md", "BUILD_MODES.json", "TESTED_ENVIRONMENT.json"} <= files
    assert all(manifest["format_declarations"][k]["reason"] for k in ("scale_bar", "error_bars",
                                                                      "panel_labels_on_images"))
    build = json.loads((folder / "BUILD_MODES.json").read_text())
    assert all(f"outputs/{f}" in files for f in build["required_outputs"])
    readme = (folder / "README.md").read_text()
    image, legend = re.search(r"^!\[.*\]\((outputs/.*png)\)\n\n<!-- figure-legend:start -->\n(.+)\n"
                              r"<!-- figure-legend:end -->", readme, re.M).groups()
    assert image in files
    assert all(f" {c}, " in legend for c in "abcdefghijk") and not re.search(r"None|nan|\{", legend)
    for f in files:                                                     # no personal data, no absolute paths
        if f.endswith((".py", ".md", ".json", ".txt", ".csv")):
            assert not re.search(r"/home/|/tmp/|/Users/|@\w+\.\w+", (folder / f).read_text()), f


@FIBSEM
def test_figure_without_agglomerates(tmp_path, data, mode):
    """Nothing agglomerated, one replica, freely tilting bonds: still a figure."""
    run = fake_run(tmp_path, n_replicas=1, wobble=None)
    csv = run / "em_export" / "qt_positions.csv"
    pd.read_csv(csv, keep_default_na=False).iloc[[0, 30, 40, 45]].to_csv(csv, index=False)
    folder = manuscript_figures(run, [mode], SMALL, data)[mode]
    check_svg(folder / "outputs" / f"{FIGURES[mode]}_final_figure.svg")


def test_replica_stats(monkeypatch):
    monkeypatch.syspath_prepend(str(CODE))
    monkeypatch.syspath_prepend(str(CODE.parents[1] / "figures"))
    stats = importlib.import_module("panels").replica_stats
    t = pd.DataFrame({"replica": ["a", "b", "c"], "v": [1.0, 2.0, 3.0]})
    mean, sd, v = stats(t, "v")
    assert (mean, sd, list(v)) == (2.0, 1.0, [1, 2, 3])
    assert stats(t[:2], "v")[1] is None                                  # two replicas: no error bar


def test_times(monkeypatch):
    monkeypatch.syspath_prepend(str(CODE))
    monkeypatch.syspath_prepend(str(CODE.parents[1] / "figures"))
    p = importlib.import_module("panels")
    model = {"t_influx_start_s": 0.2, "t_influx_end_s": 30.2}
    assert [p._phase(t, model) for t in (0.2, 5.2, 30.200000000000003, 31)] == [
        "baseline", "Ca$^{2{+}}$ influx", "end of Ca$^{2{+}}$ influx", "after Ca$^{2{+}}$ influx"]
    assert p._time_ticks([0, 30.2, 0.2], 32) == [0, 30.2] and p._time_ticks([0, 40, 10], 43) == [0, 10, 40]
    influx = "Ca$^{2{+}}$ influx"
    assert [p._influx_label(t, model) for t in (0.2, 12.7, 30.200000000000003, 30.1999999, 40.2)] == [
        "baseline", f"12.5 s {influx}", f"30 s {influx}", f"30 s {influx}", f"30 s {influx} + 10 s"]


def test_failed_drawing_keeps_the_figure(tmp_path):
    folder = tmp_path / "figure"
    for sub in ("inputs", "outputs"):
        (folder / sub).mkdir(parents=True)
    (folder / "outputs" / "old.pdf").write_text("x")
    with pytest.raises(RuntimeError, match="failed"):                    # no inputs
        draw(folder, "hek_fibsem")
    assert [p.name for p in (folder / "outputs").iterdir()] == ["old.pdf"]
    assert not (folder / "outputs.old").exists()


def test_density_note(tmp_path):
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs/boxes.json").write_text(json.dumps({n: {
        "volume_voxels_zyx": [100, 100, 1000], "voxel_nm": 4} for n in ("glutamate", "simulation")}))
    ends = {"glutamate": (500, 2500), "simulation": (0, 100)}
    pd.concat([pd.DataFrame({"dataset": n, "x_nm": x, "y_nm": (0, 400), "z_nm": (0, 400)}) for n, x in
               ends.items()]).to_csv(tmp_path / "inputs/particles.csv", index=False)
    note = folder_files._density_note(folder_files._Inputs(tmp_path))
    assert "x = 0.5 and 2.5 µm of 4.0 µm" in note and note.count("lie between") == 1


# ------------------------------------------------------------------------------------------------ real data
@pytest.mark.slow
@pytest.mark.parametrize("name", list(em_inputs.SOURCES))
def test_real_cells(name):
    """The raw data gives cages of a plausible size that lie in their own blocks, and agglomerates."""
    src = em_inputs.SOURCES[name]
    if not (em_inputs.DATA_DIR / src.folder / "raw" / src.mask_file).exists():
        pytest.skip("no raw data")
    from qtft_em.manuscript.prepare import em_sample
    x = em_sample(em_inputs.load_cell(name), ManuscriptSettings())
    assert 22 < np.median(x.radius_nm) < 32 and x.number.max() == len(x.points)
    assert x.labels.max() > 0 and min(x.hull_um3.values()) > 0
    block = np.clip((x.points / 8).astype(int), 0, np.array(x.number.shape) - 1)
    assert (x.count[tuple(block.T)] > 0).mean() > 0.9


@pytest.mark.slow
def test_figure_sem(tmp_path):
    from qtft_em.modes import neuron_sem as ns
    if not (ns.reference_dir() / "manifest.json").exists() or not list(ns.RAW_DIR.glob("*.tif")):
        pytest.skip("no SEM reference or example image")
    rng = np.random.default_rng(3)
    box = 4300.0
    xyz = np.vstack([blob(rng.random(3) * box, 3) + rng.normal(0, 5, (27, 3)) for _ in range(60)])
    run = fake_run(tmp_path, box=box)
    import shutil
    shutil.rmtree(run / "em_export")
    write_export(tmp_path / "run2", {"rep_01": xyz, "rep_02": xyz[::-1]}, box=box)
    shutil.move(tmp_path / "run2" / "em_export", run / "em_export")
    csv = run / "em_export" / "qt_positions.csv"
    pd.read_csv(csv, keep_default_na=False).assign(cluster_size_qt=27).to_csv(csv, index=False)
    meta = run / "em_export" / "metadata.json"
    meta.write_text(meta.read_text().replace('"run2"', '"run"'))
    d = manuscript_figures(run, ["neuron_sem"])["neuron_sem"] / "inputs"
    check_svg(d.parent / "outputs" / f"{FIGURES['neuron_sem']}_final_figure.svg")
    check_folder(d.parent)
    assert "only fields with at least 1 agglomerate are used" in (d.parent / "README.md").read_text()
    qt, sec = pd.read_csv(d / "section_qt.csv"), json.loads((d / "section.json").read_text())
    img = pd.read_csv(d / "section_image.csv")
    # the section lies at the middle of the box, the field of view in its centre
    mid = qt[qt["in_section"]]
    reach = np.sqrt(R ** 2 - 20 ** 2)
    assert mid["d_nm"].between(box / 2 - reach - 0.01, box / 2 + 70 + reach + 0.01).all()
    u0, v0 = sec["field_corner_uv_nm"]
    field = qt[qt["in_field"]]
    assert field["in_section"].all() and field["u_nm"].between(u0, box - u0).all()
    # image positions = particles of the field, merged where they overlap
    assert 0 < len(img) <= len(field)
    from scipy.spatial import cKDTree
    far = cKDTree(field[["u_nm", "v_nm"]].to_numpy() - [u0, v0]).query(img[["x_nm", "y_nm"]].to_numpy())[0]
    assert (far < 60).all() and (far < 0.05).mean() > 0.5
    n = json.loads((d / "numbers.json").read_text())
    assert set(n) == {"sem", "simulation"} and n["sem"]["unit"] == "cell"
    dens = pd.read_csv(d / "densities.csv")
    assert set(zip(dens["dataset"], dens["group"])) == {("sem", "fields"), ("sem", "cells"), ("simulation", "fields")}
    field_info = json.loads((d / "sem_field.json").read_text())
    assert imread(d / "sem_field.png").shape[:2] == tuple(field_info["size_px"][::-1])
    out = pd.read_csv(d / "sem_outlines.csv")
    assert out["outline"].nunique() >= field_info["n_qt"]


# ------------------------------------------------------------------------------------------------ manuscript repository
def test_to_manuscript_repo(tmp_path):
    """Faces come from the experiment figure, repository-only manifest fields and the Drive section stay."""
    from matplotlib.image import imsave
    from qtft_em.manuscript import to_manuscript_repo
    face = (np.arange(12 * 20).reshape(12, 20) % 256).astype(np.uint8)
    fig = tmp_path / "run" / "Figure_X"
    (fig / "inputs").mkdir(parents=True)
    imsave(fig / "inputs" / "face_glutamate_floor.png", face, cmap="gray", vmin=0, vmax=255)
    (fig / "inputs" / "particles.csv").write_text("x\n1\n")
    (fig / "README.md").write_text("# Figure_X\n\n`inputs/` holds everything that is drawn; more.\n")
    (fig / "manifest.json").write_text(json.dumps({"files_in_git": {
        "README.md": {}, "inputs/particles.csv": {}, "inputs/face_glutamate_floor.png": {}}}))
    repo = tmp_path / "repo"
    other = repo / "figures" / "Figure_FIB-SEM_neuron_glutamate" / "inputs" / "prepared_panels"
    other.mkdir(parents=True)
    imsave(other / "face_z_first.png", face, cmap="gray", vmin=0, vmax=255)

    dst = to_manuscript_repo(fig, repo)
    assert not list((dst / "inputs").glob("face_*.png"))
    faces = json.loads((dst / "inputs" / "faces.json").read_text())
    assert faces == {"glutamate": {"floor": "../Figure_FIB-SEM_neuron_glutamate/inputs/prepared_panels/face_z_first.png"}}
    assert (dst / faces["glutamate"]["floor"]).resolve() == (other / "face_z_first.png").resolve()
    m = json.loads((dst / "manifest.json").read_text())
    assert set(m["files_in_git"]) == {"README.md", "inputs/particles.csv", "inputs/faces.json"}
    assert "inputs/prepared_panels/face_z_first.png" in m["depends_on_figures"]["Figure_FIB-SEM_neuron_glutamate"]["reads"]
    assert "except the wall images of panel c" in (dst / "README.md").read_text()

    m["drive_folder_id"] = "abc"
    (dst / "manifest.json").write_text(json.dumps(m))
    (dst / "README.md").write_text((dst / "README.md").read_text() + "\n## Data on Google Drive\n\nlink\n")
    with pytest.raises(FileExistsError):
        to_manuscript_repo(fig, repo)
    dst = to_manuscript_repo(fig, repo, replace=True)
    assert json.loads((dst / "manifest.json").read_text())["drive_folder_id"] == "abc"
    assert (dst / "README.md").read_text().endswith("## Data on Google Drive\n\nlink\n")

    imsave(other / "face_z_first.png", 255 - face, cmap="gray", vmin=0, vmax=255)       # another image
    with pytest.raises(ValueError, match="differs"):
        to_manuscript_repo(fig, repo, replace=True)


def test_wall_image_grey_or_rgba(tmp_path, monkeypatch):
    """Panel c reads its own RGBA faces and the single-channel grey faces of the experiment figures alike."""
    from matplotlib.image import imsave
    from PIL import Image
    monkeypatch.syspath_prepend(str(CODE))
    monkeypatch.syspath_prepend(str(CODE.parents[1] / "figures"))
    p = importlib.import_module("panels")
    face = (np.arange(6 * 9).reshape(6, 9) * 4).astype(np.uint8)
    fig = tmp_path / "Figure_X"
    (fig / "inputs").mkdir(parents=True)
    imsave(fig / "inputs" / "face_glutamate_floor.png", face, cmap="gray", vmin=0, vmax=255)
    monkeypatch.setattr(p, "FIGURE", fig)
    monkeypatch.setattr(p, "INPUTS", fig / "inputs")
    own = p.wall_image("glutamate", "floor")                    # the grey colour map of imsave rounds by up to 1
    assert own.shape == face.shape and np.abs(own.astype(int) - face).max() <= 1
    other = tmp_path / "Figure_Y" / "inputs" / "prepared_panels"
    other.mkdir(parents=True)
    Image.fromarray(face, mode="L").save(other / "face_z_first.png")
    (fig / "inputs" / "faces.json").write_text(json.dumps(
        {"glutamate": {"floor": "../Figure_Y/inputs/prepared_panels/face_z_first.png"}}))
    assert np.array_equal(p.wall_image("glutamate", "floor"), face)
