"""Virtual SEM sections (sectioning) and the SEM comparison; slow: reproduction of the old 03a / 04a results."""

import json
import pickle

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from qtft_em import REPO_ROOT  # noqa: E402
from qtft_em import metrics_2d as m2  # noqa: E402
from qtft_em import sectioning as sc  # noqa: E402

SS = sc.SectionSettings.legacy()                    # the rule of 03a (55 nm, centre inside)


def test_section_settings():
    assert SS.reach == 0.0 and SS.effective_thickness == 70.0
    assert sc.SectionSettings.legacy(min_profile_nm=40.0).effective_thickness == pytest.approx(
        70 + 2 * np.sqrt(27.5 ** 2 - 20 ** 2))


def test_cut_section_geometry():
    L = np.array([1000.0, 1000.0, 1000.0])
    P = np.array([[35.0, 100, 100], [69.0, 200, 200], [71.0, 300, 300], [995.0, 400, 400], [35.0, 950, 100]])
    idx, uv, depth, prof, in_sec = sc.cut_section(P, L, "x", 0, 0.0, 0.0, 600.0, 500.0, SS)
    assert in_sec.tolist() == [True, True, False, False, True]          # centre inside [0, 70)
    assert idx.tolist() == [0, 1] and np.allclose(uv, [[100, 100], [200, 200]])   # index 4 outside the window
    assert np.allclose(prof, 55.0)                                        # centre inside: full profile
    wide = sc.SectionSettings.legacy(min_profile_nm=2 * np.sqrt(27.5 ** 2 - 10 ** 2))   # reach 10 nm
    idx, _, depth, prof, _ = sc.cut_section(P, L, "x", 0, 0.0, 0.0, 600.0, 500.0, wide)
    assert idx.tolist() == [0, 1, 2, 3] and depth[3] == pytest.approx(-5.0)   # wraps below the lower face
    assert prof[2] == pytest.approx(2 * np.sqrt(27.5 ** 2 - 1.0)) and prof[0] == 55.0


def test_merge_detections():
    xy = np.array([[0.0, 0], [20, 0], [100, 0]])
    grp, pos = sc.merge_detections(xy, 30.0)
    assert grp.tolist() == [0, 0, 1] and np.allclose(pos, [[10, 0], [100, 0]])
    assert sc.merge_detections(xy, None)[0].tolist() == [0, 1, 2]


def test_sections_and_metrics_synthetic():
    rng = np.random.default_rng(0)
    L = 3000.0
    pts = np.vstack([c + rng.normal(0, 60, (30, 3)) for c in rng.random((6, 3)) * L] + [rng.random((60, 3)) * L]) % L
    t = pd.DataFrame({"replica": "rep_01", "particle_id": np.arange(len(pts)) + 1, "x_nm": pts[:, 0],
                      "y_nm": pts[:, 1], "z_nm": pts[:, 2], "cluster": 1, "cluster_size_qt": 1})
    s = m2.SemSettings(d_min_nm=30.0, n_random=2, n_random_sweep=1)
    SEC, DET, QT = sc.sections(t, [L] * 3, 1000.0, 700.0, 4.0, 30.0, SS)
    assert len(SEC) == 3 * int(L // 70) and set(SEC.axis) == {"x", "y", "z"}
    assert SEC.block.str.endswith("|00").sum() == 3 * 8
    FOV, DET, QT, CL, FM = sc.section_metrics(SEC, DET, QT, 1000.0, 700.0, 4.0, s, SS, 50.0, min_clusters_per_fov=1)
    assert (FOV.n_qt == SEC.n_detections).all() and FOV.passes_selection_filter.eq(FOV.n_clusters >= 1).all()
    assert len(CL) == FOV.n_clusters.sum() and (DET.diam_shape_nm <= 50.0 + 1e-9).all()
    with pytest.raises(ValueError):
        sc.sections(t, [800.0] * 3, 1000.0, 700.0, 4.0, 30.0, SS)


LEG = REPO_ROOT / "legacy" / "neuron_sem"
OLD = LEG / "results" / "sim_Qt15_Ft60_L5000_sec70nm-cap27.5"


@pytest.mark.slow
@pytest.mark.skipif(not (OLD / "03_sections" / "_cache").exists(), reason="legacy SEM simulation results not present")
def test_reproduce_legacy_03a_04a(tmp_path):
    """Sections of the old export: the 03a tables and cache; the 04a comparison table."""
    from qtft_em.modes import neuron_sem as sem
    from qtft_em.simulation import SimRun
    ref = sem.reference_dir()
    if not (ref / "manifest.json").exists():
        sem.build_reference(figures=False)
    table = pd.read_csv(LEG / "lammps_simulation_sem_export" / "sem_qt_positions.csv", keep_default_na=False,
                        na_values={"wall_gap_nm": [""]})
    meta = json.loads((LEG / "lammps_simulation_sem_export" / "sem_metadata.json").read_text())
    res = sem.process_run(SimRun(tmp_path, table, meta), section_settings=sc.SectionSettings.legacy())
    T = OLD / "03_sections" / "tables"
    for name, new in (("fov_metrics", res["tables"]["fov_metrics"]), ("cluster_metrics", res["tables"]["cluster_metrics"]),
                      ("qt_in_fovs", res["tables"]["qt_in_fovs"]),
                      ("detections", res["tables"]["detections"].rename(columns={"Image origin": "key",
                                                                                 "Object ID": "detection_id"}))):
        old = pd.read_csv(T / f"{name}.csv")
        assert len(old) == len(new), name
        for c in [c for c in old.columns if c in new.columns]:
            a, b = old[c], new[c].reset_index(drop=True)
            if a.dtype.kind in "fiub" and b.dtype.kind in "fiub":
                assert np.allclose(a.astype(float), b.astype(float), rtol=1e-10, atol=1e-9, equal_nan=True), (name, c)
            else:
                assert (a.astype(object).fillna("").astype(str) == b.astype(object).fillna("").astype(str)).all(), (name, c)
    exp = sem.load_reference_dataset()
    new = sem.comparison_table(exp, res)
    old = pd.read_csv(OLD / "04_comparison" / "tables" / "comparison_table.csv")
    m = old.merge(new, on=["level", "metric"], suffixes=("_old", "_new"))
    assert len(m) == len(old) == len(new)
    m = m[m["metric"] != "size-Rg slope D"]        # fitted the other way round than 04a (log R_g on log n, D = 1/nu)
    for c in [c for c in old.columns if c in new.columns and old[c].dtype.kind in "fi"]:
        assert np.allclose(m[c + "_old"].astype(float), m[c + "_new"].astype(float), rtol=1e-9, atol=1e-12,
                           equal_nan=True), c


def test_profile_rule_for_53_nm():
    """A 53 nm Qt counts if its cut is >= 40 nm: centres up to 17.4 nm outside, profiles 40–53 nm, about two
    thirds of them the full 53 nm (centre inside)."""
    rng = np.random.default_rng(0)
    L = np.array([3000.0] * 3)
    t = pd.DataFrame({"replica": "rep_01", "particle_id": np.arange(4000), "cluster": 0, "cluster_size_qt": 1,
                      **dict(zip(["x_nm", "y_nm", "z_nm"], (rng.uniform(0, 3000, (4000, 3))).T))})
    ss = sc.SectionSettings().resolved(53.0)
    assert ss.qt_diameter_nm == 53.0 and ss.reach == pytest.approx(17.385, abs=1e-3)
    _, _, QT = sc.sections(t, L, 2000.0, 1500.0, 4.0, None, ss)
    p = QT.profile_nm.to_numpy()
    assert p.min() >= 40.0 - 1e-9 and p.max() <= 53.0 + 1e-9
    assert np.mean(np.isclose(p, 53.0)) == pytest.approx(70 / ss.effective_thickness, abs=0.03)
    with pytest.raises(ValueError):
        sc.sections(t, L, 2000.0, 1500.0, 4.0, None, sc.SectionSettings(min_profile_nm=60.0).resolved(53.0))
    with pytest.raises(ValueError):
        sc.sections(t, L, 2000.0, 1500.0, 4.0, None, sc.SectionSettings())   # diameter not resolved
