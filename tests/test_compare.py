"""compare / compare_runs: modes from the run, the comparison of all modes and the summary."""

import json
import sys
from pathlib import Path
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from qtft_em import compare_runs, modes_for  # noqa: E402
from qtft_em.modes import hek_fibsem, neuron_fibsem, neuron_sem  # noqa: E402


def write_params(run_dir, t_influx_s, box=5000.0, boundary="periodic", git=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    git = git or {"commit": "abcdef0123456789", "dirty": False}
    (run_dir / "params.json").write_text(json.dumps({"params": {"t_influx_s": t_influx_s, "box_length": box,
                                                                "boundary": boundary}, "git": git}))
    return run_dir


def test_modes_for(tmp_path):
    """Every run gets every mode, whatever its protocol; neuron_sem only in a periodic box larger than the SEM frame."""
    for name, influx in (("hek", 30.0), ("neuron", 2.0)):
        m, why = modes_for(write_params(tmp_path / name, influx))
        assert m == ["hek_fibsem", "neuron_fibsem", "neuron_sem"] and why == {}
    m, why = modes_for(write_params(tmp_path / "small", 2.0, box=4000.0))
    assert m == ["hek_fibsem", "neuron_fibsem"] and "4100" in why["neuron_sem"]
    m, why = modes_for(write_params(tmp_path / "walls", 30.0, boundary="reflect"))
    assert m == ["hek_fibsem", "neuron_fibsem"] and "reflect" in why["neuron_sem"]


REFS = (hek_fibsem.reference_dir(), neuron_fibsem.reference_dir(), neuron_sem.reference_dir())


@pytest.mark.slow
@pytest.mark.skipif(not all((r / "manifest.json").exists() for r in REFS), reason="references not built")
def test_compare_runs_all_modes(tmp_path):
    """A synthetic run (5 µm periodic box) in all three modes; summary across them; a subset of modes."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_simulation import write_export
    rng = np.random.default_rng(1)
    L = 5000.0
    blobs = np.vstack([c + rng.normal(0, 60, (25, 3)) for c in rng.random((20, 3)) * L] + [rng.random((150, 3)) * L])
    run = write_export(tmp_path / "Qt15_Ft60_L5000_kon1_neuron", {"rep_01": blobs % L}, box=L)
    t = pd.read_csv(run / "em_export" / "qt_positions.csv")
    t["cluster_size_qt"] = 1
    t.to_csv(run / "em_export" / "qt_positions.csv", index=False)
    write_params(run, 2.0, L)
    out = compare_runs([run], tmp_path / "cmp")
    rec = json.loads((out / "comparison.json").read_text())
    assert rec["modes_used"] == {m: [run.name] for m in ("hek_fibsem", "neuron_fibsem", "neuron_sem")}
    assert rec["left_out"] == {} and rec["qtft_commits"] == {run.name: "abcdef0"}
    assert rec["settings"]["variant"] == "volume" and rec["settings"]["seed"] == 0
    for m in rec["modes_used"]:
        assert json.loads((out / m / "comparison.json").read_text())["runs"][0]["qtft_commit"] == "abcdef0"
    assert (out / "summary.pdf").exists() and (out / "neuron_sem" / "comparison_table.csv").exists()
    assert (out / "neuron_sem" / "methods_neuron_sem.pdf").exists() and (out / "neuron_sem" / "report_pages").exists()
    for m in ("hek_fibsem", "neuron_fibsem"):                          # FIB-SEM methods report, F01–F05
        assert (out / m / f"methods_{m}.pdf").exists() and len(list((out / m / "methods_pages").glob("*.png"))) == 5
    sem_run = json.loads((out / "neuron_sem" / "comparison.json").read_text())["runs"][0]
    assert sem_run["unit_kind"] == "block"                               # one replica: blocks of sections
    F = pd.read_csv(out / "neuron_sem" / "runs" / run.name / "fov_metrics.csv")
    from qtft_em.metrics_2d import QT_CLASS_NAMES
    assert (F[QT_CLASS_NAMES].sum(axis=1) == F.n_qt).all()             # every counted Qt in one size class
    s = pd.read_csv(out / "summary.csv")
    assert set(s["mode"]) == {"hek_fibsem", "neuron_fibsem", "neuron_sem"} and "simulation" in s.columns
    out2 = compare_runs([run], tmp_path / "cmp2", modes=["hek_fibsem"])
    assert json.loads((out2 / "comparison.json").read_text())["modes_used"] == {"hek_fibsem": [run.name]}
    small = write_params(tmp_path / "small", 2.0, box=4000.0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with pytest.raises(ValueError):
            compare_runs([small], tmp_path / "cmp3", modes=["neuron_sem"])        # nothing left to compare
    assert any("left out" in str(x.message) for x in w)


def test_qtft_commit(tmp_path):
    from qtft_em.runs import qtft_commit
    assert qtft_commit(write_params(tmp_path / "a", 2.0)) == "abcdef0"
    assert qtft_commit(write_params(tmp_path / "b", 2.0, git={"commit": "1234567890", "dirty": True})) == "1234567+dirty"
    assert qtft_commit(write_params(tmp_path / "c", 2.0, git={"commit": None, "dirty": False})) == "unknown"
    assert qtft_commit(tmp_path / "missing") == "unknown"


def test_variant_and_seed_reach_every_mode(tmp_path, monkeypatch):
    """compare_runs passes variant and seed to both FIB-SEM modes and the seed to the SEM sections; an unknown
    variant fails before anything runs."""
    cmp = sys.modules["qtft_em.compare"]                 # the module (qtft_em.compare is also the function)
    calls = {}

    def stand_in(mode):
        def run(run_dirs, out, **kw):
            calls[mode] = kw
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / "comparison.json").write_text(json.dumps({"reference_version": "v"}))
            return Path(out), []
        return run
    monkeypatch.setattr(hek_fibsem.HEK, "compare_runs", stand_in("hek_fibsem"))
    monkeypatch.setattr(neuron_fibsem.NEURON, "compare_runs", stand_in("neuron_fibsem"))
    monkeypatch.setattr(neuron_sem, "compare_runs", stand_in("neuron_sem"))
    monkeypatch.setattr(cmp, "_summary", lambda *a, **k: None)
    run = write_params(tmp_path / "Qt15_Ft60_L5000_kon1", 2.0)
    out = compare_runs([run], tmp_path / "cmp", variant="box", seed=3)
    for m in ("hek_fibsem", "neuron_fibsem"):
        assert calls[m]["variant"] == "box" and calls[m]["seed"] == 3
    assert calls["neuron_sem"]["section_settings"].seed == 3 and "variant" not in calls["neuron_sem"]
    rec = json.loads((out / "comparison.json").read_text())
    assert rec["settings"]["variant"] == "box" and rec["settings"]["seed"] == 3
    with pytest.raises(ValueError):
        compare_runs([run], tmp_path / "cmp2", variant="window")


def test_labels_and_colors():
    from qtft_em.runs import labels_and_colors
    from qtft_em.style import run_color
    labels, colors = labels_and_colors(["/x/Qt15_Ft60_L5000_kon1", "/y/Qt15_Ft60_L5000_kon2", "/z/Qt20_Ft80_L4000_k"])
    assert labels == ["Qt15_Ft60_L5000 (1)", "Qt15_Ft60_L5000 (2)", "Qt20_Ft80_L4000"]
    assert colors == [run_color(0), run_color(1), run_color(2)]
    assert labels_and_colors(["/x/Qt15_Ft60_L5000_kon1"])[0] == ["simulation"]          # one run: no run label
    assert labels_and_colors(["/x/Qt15_Ft60_L5000_kon1"], labels=["mine"])[0] == ["mine"]
    with pytest.raises(ValueError):
        labels_and_colors(["/a", "/b"], labels=["only one"])


@pytest.mark.slow
@pytest.mark.skipif(not all((r / "manifest.json").exists() for r in REFS), reason="references not built")
def test_run_keeps_label_and_colour_when_left_out_elsewhere(tmp_path):
    """A 4 µm run (no SEM) before a 5 µm run: the 5 µm run has the same label and colour in every mode and once in
    the summary."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_simulation import write_export
    rng = np.random.default_rng(2)
    runs = []
    for name, L in (("Qt15_Ft60_L4000_kon1", 4000.0), ("Qt15_Ft60_L5000_kon1", 5000.0)):
        pts = np.vstack([c + rng.normal(0, 60, (25, 3)) for c in rng.random((12, 3)) * L]) % L
        run = write_export(tmp_path / name, {"rep_01": pts}, box=L)
        t = pd.read_csv(run / "em_export" / "qt_positions.csv")
        t["cluster_size_qt"] = 1
        t.to_csv(run / "em_export" / "qt_positions.csv", index=False)
        write_params(run, 2.0, L)
        runs.append(run)
    out = compare_runs(runs, tmp_path / "cmp")
    rec = json.loads((out / "comparison.json").read_text())
    assert rec["modes_used"]["neuron_sem"] == [runs[1].name] and runs[0].name in rec["left_out"]
    seen = {}
    for m in ("hek_fibsem", "neuron_fibsem", "neuron_sem"):
        for r in json.loads((out / m / "comparison.json").read_text())["runs"]:
            seen.setdefault(r["run_name"], set()).add(r["label"])
    assert seen == {runs[0].name: {"Qt15_Ft60_L4000"}, runs[1].name: {"Qt15_Ft60_L5000"}}
    s = pd.read_csv(out / "summary.csv")
    assert [c for c in s.columns if c.startswith("Qt15")] == ["Qt15_Ft60_L4000", "Qt15_Ft60_L5000"]


@pytest.mark.slow
@pytest.mark.skipif(not (neuron_sem.reference_dir() / "manifest.json").exists(), reason="SEM reference not built")
def test_sem_resamples_replicas(tmp_path):
    """SEM intervals: whole replicas resampled from 5 replicas on, blocks of sections below."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_simulation import write_export
    from qtft_em.simulation import read_run
    rng = np.random.default_rng(2)
    L = 5000.0

    def blobs():
        return np.vstack([c + rng.normal(0, 60, (25, 3)) for c in rng.random((20, 3)) * L] +
                         [rng.random((150, 3)) * L]) % L
    s = neuron_sem.settings_of(None).sem
    assert neuron_sem.resampling_unit(s.min_cells_for_stats, s) == "replica"
    assert neuron_sem.resampling_unit(s.min_cells_for_stats - 1, s) == "block"
    reps = {f"rep_{k:02d}": blobs() for k in range(1, 6)}
    for name, r in (("many", reps), ("one", {"rep_01": reps["rep_01"]})):
        run = write_export(tmp_path / name, r, box=L)
        t = pd.read_csv(run / "em_export" / "qt_positions.csv")
        t["cluster_size_qt"] = 1
        t.to_csv(run / "em_export" / "qt_positions.csv", index=False)
        write_params(run, 2.0, L)
        res = neuron_sem.process_run(read_run(run))
        if name == "many":
            assert res["info"]["unit_kind"] == "replica" and res["info"]["n_units"] == 5
            assert set(res["F"].unit) == set(reps) and set(res["CL"].unit) <= set(reps)
            assert "5 replicas resampled" in neuron_sem.unit_text(res["info"])
        else:
            assert res["info"]["unit_kind"] == "block" and res["F"].unit.str.startswith("rep_01|").all()
            assert "too narrow" in neuron_sem.unit_text(res["info"])
