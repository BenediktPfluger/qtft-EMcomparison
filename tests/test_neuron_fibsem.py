"""Neuronal FIB-SEM mode: settings (curated default, r9 with P variants), selection, and (slow, with the data) the
handover numbers of the r9 mask and the references."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from qtft_em.modes import hek_fibsem as hek
from qtft_em.modes import neuron_fibsem as neu


def test_versions_and_settings_roundtrip():
    s = neu.NeuronSettings()
    assert s.version == "curated1129_link75nm-min5_split2800" and s.edge_removed and s.prob_file is None
    assert s.edge_margin_nm == pytest.approx(102.5)
    assert [replace(neu.R9, p_min=p).version for p in neu.P_VARIANTS] == [
        "r9-all_link75nm-min5_split2800", "r9-p0.5_link75nm-min5_split2800", "r9-p0.8_link75nm-min5_split2800"]
    assert not neu.R9.edge_removed
    r = replace(neu.R9, p_min=0.5, split_min_qt=None)
    assert r.version == "r9-p0.5_link75nm-min5"
    for x in (s, r):
        assert neu.NeuronSettings.from_dict(json.loads(json.dumps(x.as_dict()))) == x
    with pytest.raises(ValueError):
        neu.NeuronSettings(p_min=0.5)                         # the curated mask has no probability table
    h = hek.HekSettings()
    assert hek.HekSettings.from_dict(json.loads(json.dumps(h.as_dict()))) == h
    assert h.version == "mask-v2_link75nm-min5_split2800" and not h.edge_removed


def test_select_speckles_and_p_correct():
    cages = pd.DataFrame({"label": [1, 2, 3, 4], "n_voxels": [1200, 1300, 1250, 9], "p_correct": [0.2, 0.5, 0.9, 0.9]})
    assert neu.NEURON.select(cages, neu.NeuronSettings()).tolist() == [True, True, True, False]
    assert neu.NEURON.select(cages, neu.R9).tolist() == [True, True, True, False]
    assert neu.NEURON.select(cages, replace(neu.R9, p_min=0.5)).tolist() == [False, True, True, False]
    assert neu.NEURON.select(cages, replace(neu.R9, p_min=0.8)).tolist() == [False, False, True, False]


REF_R9 = neu.REF_DIR / neu.R9.version
REF_CUR = neu.REF_DIR / neu.NeuronSettings().version


@pytest.mark.slow
@pytest.mark.skipif(not (neu.RAW_DIR / neu.R9.mask_file).exists(), reason="r9 mask not present")
def test_handover_numbers_r9():
    """All r9 cages, DBSCAN 75 nm / min 5 (check only): NN median 58.7 nm, 57 % in 43 agglomerates (largest 53),
    27 % isolated; the P variants select 1336 / 1020 / 820 cages."""
    from sklearn.cluster import DBSCAN
    from qtft_em.metrics_3d import nearest_neighbour
    _, table, info = neu.segment(neu.R9)
    assert len(table) == 1336 and table["p_correct"].notna().all() and len(info["inputs"]) == 2
    P = table[["z_nm", "y_nm", "x_nm"]].to_numpy()
    nn = nearest_neighbour(P)
    db = DBSCAN(eps=75, min_samples=5).fit(P).labels_
    sizes = pd.Series(db[db >= 0]).value_counts()
    assert round(float(np.median(nn)), 1) == 58.7
    assert round(100 * (db >= 0).mean()) == 57 and len(sizes) == 43 and sizes.max() == 53
    assert round(100 * (nn > 75).mean(), 1) == 26.5
    for p, n in zip(neu.P_VARIANTS, (1336, 1020, 820)):
        assert int(neu.NEURON.select(table, replace(neu.R9, p_min=p)).sum()) == n


@pytest.mark.slow
@pytest.mark.skipif(not (REF_R9 / "key_values.json").exists(), reason="r9 reference not built")
def test_reference_files_r9():
    kv = json.loads((REF_R9 / "key_values.json").read_text())
    assert kv["n_qt"] == kv["n_cages_segmented"] == 1336 and kv["volume_zyx_nm"] == [3004.0, 3816.0, 6700.0]
    cages = pd.read_csv(REF_R9 / "cages.csv")
    assert cages["included"].all() and {"p_correct", "agglomerate", "component"} <= set(cages.columns)
    assert neu.settings_of(REF_R9.name) == neu.R9


@pytest.mark.slow
@pytest.mark.skipif(not (REF_CUR / "key_values.json").exists(), reason="curated reference not built")
def test_reference_files_curated():
    """989 objects, 4 speckles left out; no cage reaches a face; border agglomerates flagged by the centre margin."""
    kv = json.loads((REF_CUR / "key_values.json").read_text())
    assert kv["n_cages_segmented"] == 989 and kv["n_qt"] == 985
    cages = pd.read_csv(REF_CUR / "cages.csv")
    assert (~cages["included"]).sum() == 4 and (cages.loc[~cages["included"], "n_voxels"] < 100).all()
    agg = pd.read_csv(REF_CUR / "agglomerates.csv")
    inc = cages[cages["included"] & (cages["agglomerate"] > 0)]
    L = np.array(kv["volume_zyx_nm"])
    P = inc[["z_nm", "y_nm", "x_nm"]].to_numpy()
    near = np.minimum(P, L - P).min(1) < neu.NeuronSettings().edge_margin_nm
    expected = set(inc.loc[near, "agglomerate"].astype(int))
    flagged = set(agg.loc[agg["touches_border"].astype(bool), "agglomerate"].astype(int))
    assert flagged == expected and kv["n_agglomerates_touches_border"] == len(expected) > 0
    assert neu.settings_of(REF_CUR.name) == neu.NeuronSettings()
