import qtft_em


def test_import_and_paths():
    assert qtft_em.__version__
    assert (qtft_em.REPO_ROOT / "pyproject.toml").is_file()
    assert qtft_em.DATA_DIR == qtft_em.REPO_ROOT / "data"
