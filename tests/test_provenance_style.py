import hashlib

import matplotlib

matplotlib.use("Agg")

from qtft_em import provenance, style  # noqa: E402


def test_md5_and_manifest(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"x" * 10_000_000)
    assert provenance.md5(f) == hashlib.md5(f.read_bytes()).hexdigest()
    rec = provenance.file_record(f, root=tmp_path)
    assert rec == {"path": "a.bin", "bytes": 10_000_000, "md5": provenance.md5(f)}
    man = provenance.manifest([rec], {"link_nm": 75.0}, mode="test")
    path = provenance.write_manifest(tmp_path / "out" / "manifest.json", man)
    back = provenance.read_manifest(path)
    assert back["inputs"] == [rec] and back["settings"] == {"link_nm": 75.0} and back["mode"] == "test"
    assert back["qtft_em_commit"] != ""


def test_panel_and_save(tmp_path):
    with style.style():
        fig, ax = style.panel()
        ax.plot([0, 1], [0, 1], color=style.run_color(0))
        paths = style.save(fig, tmp_path / "fig" / "test")
    assert [p.suffix for p in paths] == [".pdf", ".svg", ".png"] and all(p.stat().st_size > 0 for p in paths)
    w, h = fig.get_size_inches()
    assert round(w / style.MM) == 45 and round(h / style.MM) == 40
