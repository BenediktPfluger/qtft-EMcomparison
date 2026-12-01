"""Reading a qtft EM export, virtual FIB-SEM volumes and processing a run like the experiment (synthetic export)."""

import json

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from qtft_em import REPO_ROOT  # noqa: E402
from qtft_em.modes.fibsem import FibsemSettings, process_run  # noqa: E402
from qtft_em.modes.fibsem_mode import FibsemModeSettings  # noqa: E402
from qtft_em.simulation import read_run  # noqa: E402
from qtft_em.volumes import cut_window, random_offset, window_size  # noqa: E402

L = 2000.0
SETTINGS = FibsemSettings(n_bootstrap=20, r_max_nm=1000)


def chain_xyz(start, n, step=50.0, axis=0):
    P = np.tile(np.asarray(start, float), (n, 1))
    P[:, axis] += step * np.arange(n)
    return P


def write_export(run_dir, replicas, box=L, periodic=True):
    """A minimal EM export as qtft.em_export_run writes it (x, y, z order); replicas: {name: xyz array}."""
    rows = []
    for rep, xyz in replicas.items():
        for i, (x, y, z) in enumerate(xyz):
            w = np.mod([x, y, z], box) if periodic else np.array([x, y, z])
            rows.append({"replica": rep, "particle_id": i + 1, "x_nm": w[0], "y_nm": w[1], "z_nm": w[2],
                         "x_unwrapped_nm": x, "y_unwrapped_nm": y, "z_unwrapped_nm": z, "radius_nm": 27.5,
                         "cluster": 1, "percolating": False})
    d = run_dir / "em_export"
    d.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(d / "qt_positions.csv", index=False)
    meta = {"run_name": run_dir.name, "replicas": list(replicas), "step": 100, "time_s": 40.0, "frame": "end",
            "periodic": periodic, "boundary": "periodic" if periodic else "reflect",
            "box_size_xyz_nm": [box] * 3, "qt_radius_nm": 27.5, "parameters": {"qt_per_um3": 15.0}}
    (d / "metadata.json").write_text(json.dumps(meta))
    return run_dir


def test_read_run(tmp_path):
    run = write_export(tmp_path / "r", {"rep_01": chain_xyz((1990, 100, 100), 3)})
    sim = read_run(run)
    assert sim.replicas == ["rep_01"] and sim.periodic and np.allclose(sim.box_zyx, L)
    P = sim.positions("rep_01")
    assert np.allclose(P[0], [100, 100, 1990]) and np.allclose(P[1], [100, 100, 40])          # (z, y, x), wrapped
    assert np.allclose(sim.positions("rep_01", unwrapped=True)[1], [100, 100, 2040])
    with pytest.raises(FileNotFoundError):
        read_run(tmp_path / "missing")


def test_volumes():
    assert window_size([2004, 3132, 8772], [5000] * 3).tolist() == [2004, 3132, 5000]
    rng = np.random.default_rng(0)
    off = random_offset([1000] * 3, [600] * 3, rng, periodic=False)
    assert (off >= 0).all() and (off <= 400).all()
    P = np.array([[10.0, 10, 10], [990, 990, 990], [500, 500, 500]])
    mask, W = cut_window(P, [1000] * 3, [100] * 3, [950] * 3, periodic=True)        # wraps around the faces
    assert mask.tolist() == [True, True, False] and np.allclose(W, [[60, 60, 60], [40, 40, 40]])
    mask, _ = cut_window(P, [1000] * 3, [100] * 3, [950] * 3, periodic=False)
    assert mask.tolist() == [False, True, False]
    with pytest.raises(ValueError):
        cut_window(P, [1000] * 3, [1100, 100, 100], [0, 0, 0], periodic=True)


def test_process_run_box_and_volume(tmp_path):
    across = chain_xyz((1900, 1000, 1000), 8)           # crosses the periodic x face: one agglomerate of 8
    small = chain_xyz((500, 300, 300), 3)               # small group of 3
    lone = np.array([[1000.0, 1700, 300]])
    run = write_export(tmp_path / "r", {"rep_01": np.vstack([across, small, lone]),
                                         "rep_02": np.vstack([across, small, lone]) + [0, 0, 500]})
    sim = read_run(run)
    rule = FibsemModeSettings(split_min_qt=None, fibsem=SETTINGS)
    box = process_run(sim, [L, L, L], rule, variant="box")
    kv = box["key_values"]
    assert kv["n_qt"] == 24 and kv["n_agglomerates"] == 2 and kv["largest_agglomerate_qt"] == 8
    assert kv["frac_agglomerated"] == pytest.approx(16 / 24) and kv["frac_isolated"] == pytest.approx(2 / 24)
    assert np.allclose(box["table"]["extent_x_nm"], 350.0)                        # put together across the face
    assert set(box["table"]["replica"]) == {"rep_01", "rep_02"}
    # window of the full box: the agglomerate across the face is cut in two (3 + 5), the 3-piece is too small
    vol = process_run(sim, [L, L, L], rule, variant="volume", seed=1)
    assert vol["key_values"]["simulation"]["volume_zyx_nm"] == [L, L, L]
    assert vol["key_values"]["n_qt"] == 24
    # border flag: a cage sphere (r = 27.5 nm) of the agglomerate reaches a face of its replica's window
    for rep, row in vol["table"].set_index("replica").iterrows():
        off = np.array(vol["key_values"]["simulation"]["windows"][rep]["offset_zyx_nm"])
        rel = np.mod(sim.positions(rep)[:8] - off, L)
        assert row["touches_border"] == bool(((rel < 27.5) | (L - rel < 27.5)).any())
    # same seed, same result; another seed, other windows
    again = process_run(sim, [L, L, L], rule, variant="volume", seed=1)
    assert again["key_values"] == vol["key_values"]
    small_win = process_run(sim, [500, 500, 500], rule, variant="volume", seed=2)
    w = small_win["key_values"]["simulation"]
    assert w["volume_zyx_nm"] == [500, 500, 500] and set(w["windows"]) == {"rep_01", "rep_02"}


def test_process_run_edge_removed(tmp_path):
    """Edge-removed segmentation: Qt whose sphere reaches a window face are dropped, agglomerates with a centre
    within edge_margin_nm (27.5 + 75 nm) of a face are at the border; without it only a sphere reaching a face."""
    lone = np.array([[10.0, 1000, 1000]])                       # sphere reaches the x = 0 face
    near = chain_xyz((40, 500, 500), 6)                         # first centre 40 nm from the face: kept, at the border
    mid = chain_xyz((800, 1500, 1500), 6)                       # far from every face
    run = write_export(tmp_path / "r", {"rep_01": np.vstack([lone, near, mid])}, periodic=False)
    sim = read_run(run)
    on = process_run(sim, [L, L, L], FibsemModeSettings(split_min_qt=None, edge_removed=True, fibsem=SETTINGS))
    off = process_run(sim, [L, L, L], FibsemModeSettings(split_min_qt=None, fibsem=SETTINGS))
    w = on["key_values"]["simulation"]["windows"]["rep_01"]
    assert w["n_qt_removed_at_faces"] == 1 and w["n_qt"] == 12 and on["key_values"]["n_qt"] == 12
    assert off["key_values"]["n_qt"] == 13
    assert sorted(on["table"]["touches_border"].tolist()) == [False, True]
    assert on["key_values"]["n_agglomerates_touches_border"] == 1
    assert off["key_values"]["n_agglomerates_touches_border"] == 0


REF = REPO_ROOT / "data" / "hek_fibsem" / "reference" / "mask-v2_link75nm-min5_split2800"


@pytest.mark.slow
@pytest.mark.skipif(not (REF / "manifest.json").exists(), reason="HEK reference not built")
def test_compare_runs_hek(tmp_path):
    """End to end: a synthetic run against the HEK reference, alone and twice (identical results)."""
    from qtft_em.modes import hek_fibsem as hek
    rng = np.random.default_rng(0)
    blobs = np.vstack([c + rng.normal(0, 60, (40, 3)) for c in rng.random((8, 3)) * 1600 + 200])
    run = write_export(tmp_path / "Qt15_Ft60_L2000_kon1_x", {"rep_01": blobs, "rep_02": blobs[::-1] + 7})
    out = hek.compare_runs([run, run], tmp_path / "cmp", version=REF.name)
    rec = json.loads((out / "comparison.json").read_text())
    assert [r["label"] for r in rec["runs"]] == ["Qt15_Ft60_L2000 (1)", "Qt15_Ft60_L2000 (2)"]
    assert rec["reference_version"] == REF.name and rec["variant"] == "volume"
    assert (out / "report_hek_fibsem.pdf").exists() and (out / "figures" / "legend" / "legend.pdf").exists()
    kv = json.loads((out / "runs" / run.name / "key_values.json").read_text())
    assert kv["simulation"]["volume_zyx_nm"] == [2000.0, 2000.0, 2000.0]        # clipped to the box
