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
    assert raw == tmp_path / se.RAW_SUBDIR / "Exp/Cell1/FOV/img_01.tif"
    assert outl == tmp_path / se.OUTLINE_SUBDIRS["R3_blind"] / "Exp/img_01.json"
    raw.parent.mkdir(parents=True)
    outl.parent.mkdir(parents=True)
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
