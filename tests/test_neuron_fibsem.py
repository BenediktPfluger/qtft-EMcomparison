"""Neuronal FIB-SEM mode: settings, P(correct) selection, and (slow, with the data) the handover numbers of the r9
mask and the references."""

import json

import numpy as np
import pandas as pd
import pytest

from qtft_em.modes import hek_fibsem as hek
from qtft_em.modes import neuron_fibsem as neu


def test_versions_and_settings_roundtrip():
    assert [neu.NeuronSettings(p_min=p).version for p in neu.P_VARIANTS] == [
        "r9-all_link75nm-min5_split2800", "r9-p0.5_link75nm-min5_split2800", "r9-p0.8_link75nm-min5_split2800"]
    s = neu.NeuronSettings(p_min=0.5, split_min_qt=None)
    assert s.version == "r9-p0.5_link75nm-min5" and s.rule.split_min_qt is None
    back = neu.NeuronSettings.from_dict(json.loads(json.dumps(s.as_dict())))
    assert back == s
    h = hek.HekSettings()
    assert hek.HekSettings.from_dict(json.loads(json.dumps(h.as_dict()))) == h
    assert h.version == "mask-v2_link75nm-min5_split2800"


def test_select_by_p_correct():
    cages = pd.DataFrame({"label": [1, 2, 3], "p_correct": [0.2, 0.5, 0.9]})
    assert neu.NEURON.select(cages, neu.NeuronSettings()).tolist() == [True, True, True]
    assert neu.NEURON.select(cages, neu.NeuronSettings(p_min=0.5)).tolist() == [False, True, True]
    assert neu.NEURON.select(cages, neu.NeuronSettings(p_min=0.8)).tolist() == [False, False, True]


REF_ALL = neu.REF_DIR / "r9-all_link75nm-min5_split2800"


@pytest.mark.slow
@pytest.mark.skipif(not (neu.RAW_DIR / neu.NeuronSettings().mask_file).exists(), reason="r9 mask not present")
def test_handover_numbers_and_references():
    """All r9 cages, DBSCAN 75 nm / min 5 (check only): NN median 58.7 nm, 57 % in 43 agglomerates (largest 53),
    27 % isolated; the P variants select 1336 / 1020 / 820 cages."""
    from sklearn.cluster import DBSCAN
    from qtft_em.metrics_3d import nearest_neighbour
    _, table, info = neu.segment()
    assert len(table) == 1336 and table["p_correct"].notna().all() and len(info["inputs"]) == 2
    P = table[["z_nm", "y_nm", "x_nm"]].to_numpy()
    nn = nearest_neighbour(P)
    db = DBSCAN(eps=75, min_samples=5).fit(P).labels_
    sizes = pd.Series(db[db >= 0]).value_counts()
    assert round(float(np.median(nn)), 1) == 58.7
    assert round(100 * (db >= 0).mean()) == 57 and len(sizes) == 43 and sizes.max() == 53
    assert round(100 * (nn > 75).mean(), 1) == 26.5
    for p, n in zip(neu.P_VARIANTS, (1336, 1020, 820)):
        assert int(neu.NEURON.select(table, neu.NeuronSettings(p_min=p)).sum()) == n


@pytest.mark.slow
@pytest.mark.skipif(not (REF_ALL / "key_values.json").exists(), reason="neuron reference not built")
def test_reference_files():
    kv = json.loads((REF_ALL / "key_values.json").read_text())
    assert kv["n_qt"] == kv["n_cages_segmented"] == 1336 and kv["volume_zyx_nm"] == [3004.0, 3816.0, 6700.0]
    cages = pd.read_csv(REF_ALL / "cages.csv")
    assert cages["included"].all() and {"p_correct", "agglomerate", "component"} <= set(cages.columns)
    assert neu.settings_of(REF_ALL.name) == neu.NeuronSettings()
