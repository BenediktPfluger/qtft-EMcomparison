"""2D SEM metrics (metrics_2d) on hand-made frames, and (slow, with the legacy data) the reproduction of 02a."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from qtft_em import REPO_ROOT
from qtft_em import metrics_2d as m2
from qtft_em import statistics as st

S = m2.SemSettings(d_min_nm=30.0, n_random=3, n_random_sweep=2, n_boot=200, n_perm=99)


def test_settings_derived_and_roundtrip():
    assert S.rmax == 600 and S.edge == 75.0 and S.size_class_names == ["clusters_5_10", "clusters_11_20", "clusters_21plus"]
    assert len(S.nn_edges) == 81 and np.allclose(S.gr_r[:2], [10, 30])
    from qtft_em.modes.neuron_sem import NeuronSemSettings
    st = NeuronSemSettings(sem=S)
    assert NeuronSemSettings.from_dict(json.loads(json.dumps(st.as_dict()))) == st
    assert st.version == "Glutamate_R3_min1cluster_link75nm-min5_cells-min1_edge-excluded"


def test_groups_and_partition():
    xy = np.r_[np.c_[np.arange(6) * 70.0, np.zeros(6)], np.c_[np.arange(5) * 70.0, np.full(5, 500.0)],
               [[2000.0, 2000.0]]]
    pr, d = m2.link_pairs(xy, 75)
    lab = m2.groups_from_pairs(len(xy), pr, d, 75, 5)
    assert lab[:6].tolist() == [0] * 6 and lab[6:11].tolist() == [1] * 5 and lab[11] == -1
    assert m2.partition(lab) == {frozenset(range(6)), frozenset(range(6, 11))}


def test_window_owned_and_overlap():
    w = m2.Window(1000.0, 800.0, 4.0)
    assert w.area == 800000.0 and w.overlap(np.array([100.0]), np.array([0.0]))[0] == 900 * 800
    w2 = m2.Window(1000.0, 800.0, 4.0, rects_px=[(0, 0, 50, 200)])        # 200 x 800 nm counted elsewhere
    assert w2.area == pytest.approx(800000.0 - 200 * 800)
    assert w2.owned([[100, 100], [300, 100]]).tolist() == [False, True]


def test_random_points_min_distance():
    pts = m2.random_points(200, 2000, 1500, 30.0, np.random.default_rng(0))
    d = np.hypot(*(pts[:, None, :] - pts[None, :, :]).transpose(2, 0, 1))
    assert d[np.triu_indices(200, 1)].min() >= 30.0 and (pts >= 0).all()


def test_point_and_fov_metrics():
    xy = np.r_[np.c_[np.arange(6) * 60.0 + 200, np.full(6, 300.0)], [[900.0, 600.0]]]
    win = m2.Window(1000.0, 800.0, 4.0)
    o = m2.point_metrics(xy, win, S)
    assert o["n"] == 7 and o["n_clusters"] == 1 and o["n_in_clusters"] == 6 and o["sizes"].tolist() == [6]
    assert o["nn_le_link"] == 6 and o["gr_den"] == 7 * 6 and len(o["sweep_in"]) == len(S.sweep)
    f = m2.fov_metrics("img_1", xy, win, 1000.0, 800.0, S)
    again = m2.fov_metrics("img_1", xy, win, 1000.0, 800.0, S)
    assert np.array_equal(f["rnd_gr_num"], again["rnd_gr_num"])                  # seeded by the image key
    assert f["rnd_n_clusters"] < 1                                              # 7 random Qt rarely cluster


def test_cluster_shape_line():
    xy = np.c_[np.arange(5) * 50.0 + 500, np.full(5, 400.0)]
    c = m2.cluster_shape(xy, 50.0, W=1000, H=800, link=75)
    assert c["n_qt"] == 5 and c["rg_nm"] == pytest.approx(np.sqrt(np.mean((np.arange(5) * 50 - 100.0) ** 2)))
    assert c["max_diameter_nm"] == pytest.approx(250.0) and np.isinf(c["elongation"])
    assert c["coordination"] == pytest.approx(8 / 5) and not c["touches_edge"]
    assert m2.cluster_shape(xy - [480, 0], 50.0, W=1000, H=800)["touches_edge"]


def test_statistics():
    rng = np.random.default_rng(0)
    lo, hi = st.boot_median_ci(rng.normal(10, 1, 30), S, np.random.default_rng(1))
    assert lo < 10 < hi
    res = st.compare(rng.normal(2, 1, 20), rng.normal(0, 1, 20), S, np.random.default_rng(2))
    assert res["median_diff"] > 1 and res["auc"] > 0.8 and res["p"] < 0.05
    assert np.allclose(st.holm([0.01, 0.04, np.nan]), [0.02, 0.04, np.nan], equal_nan=True)
    assert all(np.isnan(st.wilson(0, 0))) and st.wilson(5, 10)[0] < 0.5 < st.wilson(5, 10)[1]


LEG = REPO_ROOT / "legacy" / "neuron_sem" / "results" / "sel_Glutamate_R3_min1cluster_link75nm-min5" / "02_metrics" / \
    "cells-min1_edge-excluded"


@pytest.mark.slow
@pytest.mark.skipif(not (LEG / "_cache").exists(), reason="legacy SEM results not present")
def test_reproduce_legacy_02a():
    """The ported reference gives the 02a tables (agglomerates as sets: the numbering of equally large agglomerates of
    one overlap group depends on the pandas version), D of the size-Rg fit, and the 02a per-FOV cache."""
    from qtft_em.modes import neuron_sem as sem
    out = sem.build_reference()
    T = LEG / "all" / "tables"

    def same(a, b, sort=None):
        if sort:
            a, b = a.sort_values(sort), b.sort_values(sort)
        a, b = a.reset_index(drop=True), b.reset_index(drop=True)
        assert len(a) == len(b)
        for c in [c for c in a.columns if c in b.columns]:
            if a[c].dtype.kind in "fiub" and b[c].dtype.kind in "fiub":
                assert np.allclose(a[c].astype(float), b[c].astype(float), rtol=1e-12, atol=1e-12, equal_nan=True), c
            else:
                assert (a[c].astype(object).fillna("").astype(str) == b[c].astype(object).fillna("").astype(str)).all(), c

    same(pd.read_csv(T / "fov_metrics.csv"), pd.read_csv(out / "fov_metrics.csv"))
    same(pd.read_csv(T / "cell_metrics.csv"), pd.read_csv(out / "cell_metrics.csv"))
    same(pd.read_csv(T / "cluster_metrics.csv").drop(columns="cluster"),
         pd.read_csv(out / "cluster_metrics.csv").drop(columns="cluster"), sort=["overlap_group", "key", "n_qt", "rg_nm"])
    same(pd.read_csv(T / "particle_metrics.csv"), pd.read_csv(out / "particle_metrics.csv"))
    same(pd.read_csv(T / "summary_per_condition.csv"), pd.read_csv(out / "summary.csv"))
    fo, fn = pd.read_csv(T / "fractal_dimension.csv"), pd.read_csv(out / "fractal_dimension.csv")
    assert np.allclose(fo["n_clusters"], fn["n_clusters"])          # same agglomerates; the fit is turned round since
    ok = np.isfinite(fn["nu"])                                        # the legacy (log R_g on log n, D = 1/nu)
    assert ok.any() and np.allclose(fn.loc[ok, "df"], 1 / fn.loc[ok, "nu"])
    old = pickle.loads(next((LEG / "_cache").glob("fov_metrics_*.pkl")).read_bytes())
    new = pickle.loads(next(sem.CACHE_DIR.glob("fov_metrics_*.pkl")).read_bytes())

    def eq(x, y):
        if isinstance(x, dict):
            return x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
        return np.array_equal(np.asarray(x), np.asarray(y), equal_nan=np.asarray(x).dtype.kind == "f")

    assert old.keys() == new.keys() and all(eq(old[k], new[k]) for k in old)
