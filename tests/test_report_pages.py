"""Report pages: peak labels, the 3D view and the SEM example page (synthetic data)."""

import json

import matplotlib
import numpy as np
import pandas as pd
import pytest
import tifffile

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from qtft_em.figures import peak_labels, peak_x  # noqa: E402
from qtft_em.figures import sem_example as se  # noqa: E402
from qtft_em.figures.view3d import Scene, centre_window, cube_page  # noqa: E402
from qtft_em.report import report_name  # noqa: E402


def test_report_name():
    assert report_name("neuron_sem") == "report_neuron_sem.pdf"


def test_peak_labels_beside_their_peaks():
    assert peak_x([10, 20, 30], [1, 5, 2]) == 20 and peak_x([1, 2], [0, 0]) is None
    fig, ax = plt.subplots()
    ax.set_xlim(0, 100)
    peak_labels(ax, [(60.0, "k"), (40.0, "b"), (None, "r")])
    texts = sorted(ax.texts, key=lambda t: t.get_position()[0])
    assert [t.get_text() for t in texts] == ["$r$ = 40 nm", "$r$ = 60 nm"]
    assert texts[0].get_position()[0] < 0.40 < 0.60 < texts[1].get_position()[0]      # left of / right of the peak
    plt.close(fig)


def test_centre_window_and_cube_page():
    P = np.array([[10.0, 10, 10], [990, 990, 990]])
    Q, off = centre_window(P, [1000] * 3, [950] * 3, [100] * 3)
    assert np.allclose(off, 450) and np.allclose(Q, [[510, 510, 510], [490, 490, 490]])   # both inside the window
    sc = Scene("box", np.random.default_rng(0).random((50, 3)) * 1000, np.r_[np.ones(10, int), np.zeros(40, int)],
               27.5, [1000] * 3, [(off, [100] * 3)])
    fig = cube_page([sc, sc], "3D", "caption")
    assert len(fig.axes) == 2
    plt.close(fig)


def _fake_example(tmp_path):
    fov = pd.Series({"organised_path": "Exp\\Cell1\\FOV\\img_01.tif", "round": "R3_blind", "seg_key": "Exp/img_01.tif"})
    raw, outl = se.example_files(tmp_path, fov)
    assert raw == tmp_path / "img_01.tif" and outl == tmp_path / "img_01.json"            # flat in raw/
    tifffile.imwrite(raw, np.full((768, 1024), 120, np.uint8))
    n, feats, rows = 64, [], []
    for i, (x, y) in enumerate([(100.0, 100.0), (200.0, 300.0)], start=1):
        area = 120.0
        rad = np.sqrt(2 * area / (n * np.sin(2 * np.pi / n)))
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.c_[x + rad * np.cos(t), y + rad * np.sin(t)].tolist()
        feats.append({"properties": {"id": i, "classification": {"name": "Qt"}},
                      "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]}})
        rows.append({"Object ID": i, "Class": "Qt", "Area": area, "X Position": x, "Y Position": y,
                     "cluster_merged": -1})
    outl.write_text(json.dumps({"features": feats}))
    return raw, outl, pd.DataFrame(rows)


def test_sem_example_page(tmp_path):
    raw, outl, part = _fake_example(tmp_path)
    img = se.read_image(raw)
    assert img.shape == (se.DATA_BAR_ROW, 1024)                     # data bar cut off
    outlines = se.read_outlines(outl, part)
    assert set(outlines) == {1, 2}
    with pytest.raises(ValueError):
        se.read_outlines(outl, part.assign(Area=part["Area"] + 5))    # geometry must match the curated table
    fm = pd.DataFrame({"key": ["a", "b", "c"], "passes_selection_filter": [True, True, False]})
    cm = pd.DataFrame({"key": ["a", "b", "c"], "n_qt": [6, 9, 30]})
    assert se.pick_virtual_fov(fm, cm) == "b"                         # largest agglomerate among those passing
    det = pd.DataFrame({"x_nm": [500.0, 560.0], "y_nm": [400.0, 400.0], "diam_nm": [55.0, 55.0], "cluster": [0, -1]})
    fig = se.example_page(dict(img=img, px_nm=4.0, particles=part, outlines=outlines, title="SEM"),
                          [dict(det=det, W_nm=4096.0, H_nm=2900.0, title="simulation")], "caption")
    assert len(fig.axes) == 4
    plt.close(fig)


def test_group_sizes_and_class_shares():
    from qtft_em import metrics_2d as m2
    from qtft_em.figures.sem import qt_class_shares
    xy = np.r_[[[0.0, 0]], [[1000.0 + 50 * i, 0] for i in range(3)], [[3000.0 + 50 * i, 0] for i in range(6)]]
    g = m2.group_size_per_point(xy, 75.0)
    assert g.tolist() == [1, 3, 3, 3] + [6] * 6
    assert m2.qt_class_counts(g) == [1, 3, 6, 0, 0]
    F = pd.DataFrame({"unit": ["a", "b"], "n_qt": [10, 10], **{c: v for c, v in zip(m2.QT_CLASS_NAMES,
                                                                                    [[1, 1], [3, 3], [6, 6], [0, 0], [0, 0]])}})
    share, lo, hi = qt_class_shares(F)
    assert np.allclose(share, [0.1, 0.3, 0.6, 0, 0]) and np.allclose(lo, share) and np.allclose(hi, share)


def test_fibsem_size_classes_add_up():
    from qtft_em.datasets import Dataset
    from qtft_em.figures.fibsem import SIZE_CLASSES, size_class_shares
    sd = pd.DataFrame({"n_qt": [5, 12, 60], "n_agglomerates": [2, 1, 1]})
    res = {"key_values": {"n_qt": 100, "frac_isolated": 0.1, "frac_small_groups": 0.08}, "size_distribution": sd}
    v = size_class_shares(Dataset("x", res))
    assert len(v) == len(SIZE_CLASSES) and np.allclose(v, [0.1, 0.08, 0.10, 0.12, 0.0, 0.60]) and np.isclose(sum(v), 1)


def test_hek_size_classes_only_for_hek():
    from qtft_em.datasets import Dataset
    from qtft_em.figures import fibsem as ff
    sd = pd.DataFrame({"n_qt": [5, 60, 300, 1500], "n_agglomerates": [2, 1, 1, 1]})
    res = {"key_values": {"n_qt": 2000, "frac_isolated": 0.05, "frac_small_groups": 0.03}, "size_distribution": sd}
    v = ff.size_class_shares(Dataset("x", res), ff.HEK_SIZE_CLASSES)
    assert np.allclose(v, [0.05, 0.03, 0.005, 0.03, 0.15, 0.75])
    cap = {m: next(c for n, _, c, _ in ff.figures(m) if n == "agglomeration") for m in ("hek_fibsem", "neuron_fibsem")}
    assert "201–1000 and more than 1000" in cap["hek_fibsem"] and "21–50 and more than 50" in cap["neuron_fibsem"]
    fig, ax = plt.subplots()
    next(f for n, _, _, f in ff.figures("hek_fibsem") if n == "agglomeration")(ax, [Dataset("x", res)])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "2–4", "5–50", "51–\n200", "201–\n1000", "1001+"]
    plt.close(fig)


def test_fibsem_methods_slice_and_window_pieces(tmp_path):
    from qtft_em.figures import fibsem_methods as fm
    assert fm._intervals(900.0, 300.0, 1000.0) == [(900.0, 1000.0), (0.0, 200.0)]   # crosses the face
    assert fm._intervals(100.0, 300.0, 1000.0) == [(100.0, 400.0)]
    nz = 140
    lab = np.zeros((nz, 60, 90), np.uint16)
    lab[50, 10:14, 70:74], lab[50, 20:24, 80:84], lab[1, 5:9, 5:9] = 1, 2, 3
    tifffile.imwrite(tmp_path / "lab.tif", lab, compression="zlib")
    tifffile.imwrite(tmp_path / "raw.tif", np.full((nz, 60, 90), 100, np.uint8))
    cages = pd.DataFrame({"label": [1, 2, 3, 4], "z_vox": [50.0, 50.0, 1.0, 1.0], "y_vox": [12.0, 22.0, 7.0, 8.0],
                          "x_vox": [72.0, 82.0, 7.0, 9.0], "included": [True, True, True, True]})
    sl = fm.em_slice(tmp_path / "raw.tif", tmp_path / "lab.tif", cages, 4.0, crop_nm=(120.0, 160.0))
    assert sl["z"] == 50                                       # not the face slice, though it has as many centres
    assert sl["raw"].shape == (30, 40) and set(np.unique(sl["labels"])) == {0, 1, 2}


def test_fibsem_methods_densities_counted_like_the_em():
    from qtft_em.figures import fibsem_methods as fm
    em = {"label": "EM", "cages": pd.DataFrame({"included": [True] * 8 + [False] * 2}),
          "volume_zyx_nm": [1000.0, 1000.0, 2000.0]}                          # 2 µm³
    info = {"box_zyx_nm": [2000.0] * 3, "volume_zyx_nm": [1000.0, 1000.0, 2000.0],
            "windows": {"rep_01": {"offset_zyx_nm": [0, 0, 0], "n_qt": 18, "n_qt_removed_at_faces": 2}}}
    res = {"key_values": {"simulation": info}, "per_replica": {"rep_01": {"n_qt": 18}}}
    D = fm.densities(em, res, {"rep_01": 40})
    assert np.allclose(D["rho_volume"], [4.0, 9.0])          # EM 8 / 2 µm³; run 18 analysed (after removal) / 2 µm³
    assert D["rho_box"].iloc[1] == 5.0 and D["removed"].iloc[1] == 2


def test_closeups_pick_sizes_and_page():
    from qtft_em.figures import closeups as cu
    em_t = pd.DataFrame({"n_qt": [10, 12, 14, 30, 100], "touches_border": [False] * 5,
                         "excluded_geometry": [False] * 5}, index=[1, 2, 3, 4, 5])
    assert cu.targets(em_t) == [14, 28, 72]                      # median, twice, 90th percentile
    sim_t = pd.DataFrame({"n_qt": [7, 25, 29], "touches_border": [False, False, True]}, index=[1, 2, 3])
    assert cu.pick(sim_t, 28) == 2                               # 25 away from the border is within a factor 1.5
    assert cu.pick(sim_t, 28, used={2}) == 3                     # otherwise the closer one cut by the border
    assert cu.pick(sim_t.assign(touches_border=[False, True, True]), 28) == 3
    P = np.array([[0.0, 0, 0], [0, 0, 60], [0, 0, 200]])
    m = cu.metrics(P, 75.0)
    assert m["n"] == 3 and np.isclose(m["neighbours"], 2 / 3) and m["rg"] > 0

    def ds(table, color):                                         # every agglomerate a line of Qt 55 nm apart
        pts, labs = [], []
        for lab, n in table["n_qt"].items():
            pts += [[0.0, 1000.0 * lab, 55.0 * i] for i in range(n)]
            labs += [lab] * n
        return dict(label=color, color=color, points=np.array(pts), labels=np.array(labs), radius_nm=27.5,
                    table=table)
    fig = cu.closeup_page([ds(em_t, "black"), ds(sim_t, "#0072B2")], 75.0, "close-ups")
    assert len(fig.axes) == 3 * 2
    plt.close(fig)
