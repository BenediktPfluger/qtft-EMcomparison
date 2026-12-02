import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from qtft_em import REPO_ROOT  # noqa: E402
from qtft_em.agglomerates import linked_groups  # noqa: E402
from qtft_em.datasets import datasets  # noqa: E402
from qtft_em.modes.fibsem import FibsemSettings, analyse, load_result, save_result, write_figures  # noqa: E402
from qtft_em.viewer import show_only  # noqa: E402

RNG = np.random.default_rng(3)


def blobs(n_blobs=6, per=40, spread=60.0, L=3000.0):
    """Compact random agglomerates of touching-ish cages plus a few isolated cages."""
    centres = RNG.random((n_blobs, 3)) * (L - 400) + 200
    pts = [c + RNG.normal(0, spread, (per, 3)) for c in centres]
    return np.vstack(pts + [RNG.random((10, 3)) * L])


@pytest.fixture(scope="module")
def result():
    P = blobs()
    g = linked_groups(P)
    s = FibsemSettings(n_bootstrap=20, r_max_nm=1000)
    res = analyse(P, g["agglomerate"], particle_radius_nm=27.5, settings=s)
    res["nn_all"] = np.ones(5)
    return res


def test_analyse_outputs(result):
    kv = result["key_values"]
    assert kv["n_agglomerates"] == len(result["table"]) >= 1
    assert {"Df", "dn", "dm", "nn_median_nm", "gr_peak_nm"} <= set(kv)
    assert set(result["fractal"]["quantity"]) == {"D_f", "nu", "tau", "beta", "d_n", "d_m"}
    assert result["table"]["Rg_nm"].notna().all()


def test_replica_units():
    P = blobs()
    g = linked_groups(P)
    unit = np.where(np.arange(len(P)) % 2, "rep_01", "rep_02")
    lab = g["agglomerate"].to_numpy()
    unit = pd.Series(lab).map({a: ("rep_01" if a % 2 else "rep_02") for a in np.unique(lab)}).to_numpy()
    res = analyse(P, lab, unit=unit, units=["rep_01", "rep_02", "rep_03"], particle_radius_nm=27.5,
                  settings=FibsemSettings(n_bootstrap=20, r_max_nm=1000))
    assert res["by_replica"] and res["spread"]["Df"][2] >= 1 and "replica" in res["table"].columns


def test_save_load_figures(result, tmp_path):
    save_result(result, tmp_path / "ref")
    back = load_result(tmp_path / "ref")
    assert back["key_values"] == json.loads(json.dumps(result["key_values"]))
    assert np.allclose(back["neighbours"]["curve"], result["neighbours"]["curve"])
    report = write_figures(datasets(("exp", back), [("run A", result)]), tmp_path / "out", "test", "hek_fibsem",
                           png_pages=False)
    assert report.name == "report_hek_fibsem.pdf" and report.stat().st_size > 0
    assert (tmp_path / "out" / "figures" / "rg_vs_n" / "rg_vs_n.svg").exists()


def test_viewer_show_only():
    class L:
        def __init__(self): self.visible, self.opacity = True, 1.0
    class V:
        layers = {"raw": L(), "cages": L(), "agglomerates": L()}
    v = V()
    show_only(v, "raw", ["cages", "agglomerates"], "segmentation", "agglomerates")
    assert [v.layers[n].visible for n in ("raw", "cages", "agglomerates")] == [False, False, True]
    show_only(v, "raw", ["cages", "agglomerates"], "overlay", "cages")
    assert [v.layers[n].visible for n in ("raw", "cages", "agglomerates")] == [True, True, False]
    assert v.layers["cages"].opacity == 0.5


def test_video(tmp_path):
    from qtft_em.video import raw_vs_segmentation
    raw = RNG.integers(0, 255, (4, 40, 60), dtype=np.uint8)
    lab = (raw > 200).astype(np.uint16)
    out = raw_vs_segmentation(raw, lab, tmp_path / "v.mp4", fps=4, dpi=40, scalebar_nm=100, scalebar_height_nm=8)
    assert out.stat().st_size > 0


# ---------------------------------------------------------------------------- legacy reproduction (slow)
LEGACY = REPO_ROOT / "legacy" / "hek_fibsem"
CHANGED = {"Df", "Df_err_stat", "Df_replica_mean", "Df_replica_sd"}   # D_f fitted the other way round than the legacy


@pytest.mark.slow
@pytest.mark.skipif(not (LEGACY / "data" / "fibsem" / "fibsem_encapsulin_labels.tif").exists(),
                    reason="legacy HEK data not present")
def test_reproduce_legacy_hek():
    """With the legacy cluster labels, the ported analysis gives the legacy key values and per-cluster tables
    of the HEK pipeline (notebook 06), for the FIB-SEM data and the simulation."""
    import tifffile
    from qtft_em.segmentation import group_voxels
    fib = pd.read_csv(LEGACY / "data/fibsem/fibsem_encapsulin_centroids_clustered.csv")
    sim = pd.read_csv(LEGACY / "data/sim/sim_encapsulin_centroids_clustered.csv", keep_default_na=False)
    meta = json.loads((LEGACY / "data/sim/sim_metadata.json").read_text())
    ext = []
    for d in (fib, sim[~sim["percolating"].astype(bool)]):
        for _, g in d.groupby("cluster"):
            if len(g) >= 10:
                P = g[["z_nm", "y_nm", "x_nm"]].to_numpy()
                ext.append(np.linalg.norm(P.max(0) - P.min(0)))
    s = FibsemSettings(r_max_nm=1.3 * max(ext), nr_fit=(11, 26), mr_fit=(5, 26))   # the legacy grid and windows
    cages = tifffile.imread(LEGACY / "data/fibsem/fibsem_encapsulin_labels.tif")
    sizes = fib["cluster"].value_counts()
    vox, border = group_voxels(cages, fib["label"], fib["cluster"], sizes.index[sizes >= s.shape_min])
    del cages
    perc = sim.groupby("cluster")["percolating"].first()
    results = {
        "fibsem": analyse(fib[["z_nm", "y_nm", "x_nm"]], fib["cluster"], voxels=vox, border=border, settings=s),
        "sim": analyse(sim[["z_nm", "y_nm", "x_nm"]], sim["cluster"], unit=sim["replica"], units=meta["replicas"],
                       excluded=perc[perc.astype(bool)].index, particle_radius_nm=float(sim["radius_nm"].iloc[0]),
                       settings=s),
    }
    rename = {"n_qt_in_agglomerates": "n_encapsulins", "n_agglomerates": "n_clusters",
              "n_agglomerates_nn": "n_clusters_nn", "n_agglomerates_shape": "n_clusters_shape",
              "n_agglomerates_large": "n_clusters_large", "median_large_extent_nm": "median_large_cluster_extent_nm",
              "n_agglomerates_touches_border": "n_clusters_touches_border"}
    for name, res in results.items():
        old = json.loads((LEGACY / f"results/{name}/tables/{name}_key_values.json").read_text())
        compared = 0
        for k, v in res["key_values"].items():
            o = old.get(rename.get(k, k), "missing")
            if o == "missing" or k in CHANGED:
                continue
            compared += 1
            assert (o is None and v is None) or np.allclose(o, v, rtol=1e-9, atol=1e-9), (name, k, o, v)
        assert compared >= 20, (name, compared)
        om = pd.read_csv(LEGACY / f"results/{name}/tables/{name}_cluster_metrics.csv", index_col=0)
        nm = res["table"].rename(columns={"n_qt": "n"})
        cols = [c for c in om.columns if c in nm.columns and om[c].dtype.kind in "fi"]
        assert len(cols) >= 25
        assert np.allclose(om[cols].to_numpy(float), nm.loc[om.index, cols].to_numpy(float), rtol=1e-9, atol=1e-6,
                           equal_nan=True)
