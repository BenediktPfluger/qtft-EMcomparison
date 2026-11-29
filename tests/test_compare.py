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


def write_params(run_dir, t_influx_s, box=5000.0, boundary="periodic"):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "params.json").write_text(json.dumps({"params": {"t_influx_s": t_influx_s, "box_length": box,
                                                                "boundary": boundary}}))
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
    assert rec["left_out"] == {}
    assert (out / "summary.pdf").exists() and (out / "neuron_sem" / "comparison_table.csv").exists()
    s = pd.read_csv(out / "summary.csv")
    assert set(s["mode"]) == {"hek_fibsem", "neuron_fibsem", "neuron_sem"} and "Qt15_Ft60_L5000" in s.columns
    out2 = compare_runs([run], tmp_path / "cmp2", modes=["hek_fibsem"])
    assert json.loads((out2 / "comparison.json").read_text())["modes_used"] == {"hek_fibsem": [run.name]}
    small = write_params(tmp_path / "small", 2.0, box=4000.0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with pytest.raises(ValueError):
            compare_runs([small], tmp_path / "cmp3", modes=["neuron_sem"])        # nothing left to compare
    assert any("left out" in str(x.message) for x in w)
