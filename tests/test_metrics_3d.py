import numpy as np
import pytest

from qtft_em import metrics_3d as m
from qtft_em.agglomerates import linked_groups
from qtft_em.statistics import bootstrap_fit_units, bootstrap_slope_se, per_unit, spread

RNG = np.random.default_rng(1)


def poisson(n, L):
    return RNG.random((n, 3)) * L


def fcc_ball(a, radius):
    """Face-centred cubic lattice points (cube edge a) inside a ball."""
    k = np.arange(-int(radius / a) - 1, int(radius / a) + 2)
    base = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    g = np.array(np.meshgrid(k, k, k, indexing="ij")).reshape(3, -1).T
    P = ((g[:, None, :] + base[None]) * a).reshape(-1, 3)
    return P[np.linalg.norm(P, axis=1) <= radius]


def test_gyration_line_and_symmetric_shape():
    line = np.c_[np.zeros(11), np.zeros(11), np.arange(11.0)]
    Rg, k2, ba, ca, _ = m.gyration(line)
    assert k2 == pytest.approx(1.0) and ba == pytest.approx(0.0, abs=1e-7)
    assert Rg == pytest.approx(np.sqrt(np.mean((np.arange(11) - 5.0) ** 2)))
    octa = np.vstack([np.eye(3), -np.eye(3)]) * 10.0
    Rg, k2, ba, ca, _ = m.gyration(octa)
    assert k2 == pytest.approx(0.0, abs=1e-12) and ba == pytest.approx(1.0) and ca == pytest.approx(1.0)
    assert Rg == pytest.approx(10.0)
    assert m.gyration([[0, 0, 0], [0, 0, 30.0]])[0] == pytest.approx(15.0)


def test_summary_and_size_distribution():
    P = np.vstack([np.c_[np.zeros(6), np.zeros(6), 50 * np.arange(6.0)],
                   np.c_[np.zeros(3), np.full(3, 1000.0), 50 * np.arange(3.0)],
                   [[0, 5000, 0.0]]])
    s = m.agglomeration_summary(linked_groups(P))
    assert s["n_qt"] == 10 and s["n_agglomerates"] == 1 and s["largest_agglomerate_qt"] == 6
    assert s["frac_agglomerated"] == pytest.approx(0.6) and s["frac_isolated"] == pytest.approx(0.1)
    assert s["frac_small_groups"] == pytest.approx(0.3)
    d = m.size_distribution([6, 6, 10])
    assert d.to_dict("list") == {"n_qt": [6, 10], "n_agglomerates": [2, 1], "cumulative_agglomerates": [2, 3]}


def test_nearest_neighbour_poisson_clark_evans():
    L, n = 2000.0, 8000
    nn = m.nearest_neighbour(poisson(n, L), box=L)
    expected = 0.554 * (n / L**3) ** (-1 / 3)
    assert nn.mean() == pytest.approx(expected, rel=0.03)


def test_agglomerate_table():
    chain = np.c_[np.zeros(12), np.zeros(12), 50 * np.arange(12.0)]
    t = m.agglomerate_table({1: chain, 2: chain[:3]})
    assert t.loc[1, "n_qt"] == 12 and t.loc[1, "nn_median_nm"] == pytest.approx(50.0)
    assert t.loc[1, "extent_x_nm"] == pytest.approx(550.0) and t.loc[1, "kappa2"] == pytest.approx(1.0)
    assert np.isnan(t.loc[2, "nn_mean_nm"]) and np.isnan(t.loc[2, "kappa2"]) and t.loc[2, "Rg_nm"] > 0


def test_packing_fraction():
    ball = fcc_ball(a=55 * np.sqrt(2), radius=300.0)                   # touching 55 nm spheres, fcc (0.74)
    _, v_env, phi = m.packing_fraction(ball, 27.5)
    assert 0.5 < phi < 0.74
    flat = np.c_[np.zeros(9), RNG.random(9), RNG.random(9)] * 100      # coplanar: no hull
    assert np.isnan(m.packing_fraction(flat, 27.5)[2])


def test_fit_rg_exact_power_law():
    rg = np.array([50.0, 80, 120, 200, 400])
    Df, c0, se = m.fit_rg(3.0 * rg**2.5, rg)
    assert Df == pytest.approx(2.5) and np.exp(c0) == pytest.approx(3.0) and se == pytest.approx(0, abs=1e-10)
    assert np.isnan(m.fit_rg([5], [10])[0])


def test_pair_correlation_poisson_is_one():
    L = 1000.0
    P = poisson(3000, L)
    edges = np.arange(0, 104, 4.0)
    mid, gr, obs, exp, ids = m.pair_correlation({1: P}, {1: L**3}, edges)
    # finite cube, no edge correction: g(r) = set covariance of the cube / volume (pairs near the faces missing)
    x = mid / L
    cube = 1 - 1.5 * x + 2 / np.pi * x**2 - x**3 / (4 * np.pi)
    sel = (mid > 30) & (mid < 100)
    assert ids == [1] and np.mean(gr[sel] / cube[sel]) == pytest.approx(1.0, abs=0.05)


def test_neighbours_within_radius_dimension():
    L = 1000.0
    R = m.radius_grid(20.0, 100.0, 12)
    prof, w, _ = m.neighbours_within_radius({1: poisson(4000, L)}, R)
    assert m.loglog_slope(np.log(R), prof.sum(0) / w.sum()) == pytest.approx(3.0, abs=0.15)   # space-filling
    line = np.c_[np.zeros(400), np.zeros(400), 10 * np.arange(400.0)]
    prof, w, _ = m.neighbours_within_radius({1: line}, R)
    assert m.loglog_slope(np.log(R), prof.sum(0) / w.sum()) == pytest.approx(1.0, abs=0.05)   # a line


def test_sphere_voxels_and_volume_within_radius():
    vox = m.sphere_union_voxels(np.zeros((1, 3)), 27.5, 4.0)
    assert len(vox) * 4.0**3 == pytest.approx(4 / 3 * np.pi * 27.5**3, rel=0.05)
    centre = {1: np.zeros((1, 3))}
    R = np.array([10.0, 50.0])
    prof, w, ids = m.volume_within_radius(centre, {1: vox * 4.0}, R, 4.0**3)
    assert ids == [1] and prof[0, 1] == pytest.approx(len(vox) * 64.0)       # whole sphere within 50 nm
    assert prof[0, 0] == pytest.approx(4 / 3 * np.pi * 10.0**3, rel=0.25)


def test_slope_helpers():
    R = m.radius_grid(10, 1000, 20)
    curve = 2.0 * R**1.7
    mask, i0, i1 = m.fit_window(len(R), (3, 15))
    assert (i0, i1, mask.sum()) == (3, 15, 13)
    assert np.allclose(m.local_slope(curve, R), 1.7)
    starts = np.arange(0, 10)
    sv = m.slope_vs_start(curve, R, 15, starts)
    assert np.allclose(sv, 1.7) and m.window_systematic(starts, sv, 3, 3) == pytest.approx(0.0, abs=1e-12)


def test_statistics():
    R = m.radius_grid(10, 1000, 10)
    rows = np.tile(R**2, (5, 1))
    assert bootstrap_slope_se(rows, np.ones(5), R, np.ones(10, bool), 50) == pytest.approx(0.0, abs=1e-12)
    P, W = per_unit(rows[:3], [1, 2, 3], ["a", "b", "c"], {"a": "r1", "b": "r1", "c": "r2"}, ["r1", "r2", "r3"])
    assert W.tolist() == [3, 3, 0] and np.allclose(P[0], 2 * R**2) and not P[2].any()
    rg = np.array([50.0, 80, 120, 200, 400, 60])
    n = 3 * rg**2
    assert bootstrap_fit_units(n, rg, ["a", "a", "b", "b", "c", "c"], ["a", "b", "c"], 50) == pytest.approx(0, abs=1e-9)
    assert spread([1.0, 3.0, np.nan]) == (2.0, pytest.approx(np.sqrt(2)), 2)


def test_trend_fits_and_plateau_window():
    from qtft_em import fits
    rng = np.random.default_rng(1)
    N = np.round(np.geomspace(10, 2000, 200))
    Rg = 30 * N**0.45 * np.exp(rng.normal(0, 0.25, len(N)))
    nu, _, _ = fits.power_fit(N, Rg)
    assert abs(nu - 0.45) < 0.03                                  # R_g on N: unbiased
    Df, c0, _ = m.fit_rg(N, Rg)
    assert np.isclose(Df, 1 / nu)
    k = rng.zipf(2.5, 3000)
    tail = fits.powerlaw_tail(k)
    assert abs(tail["tau"] - 2.5) < 0.15 and tail["kmin"] <= 3
    R = np.geomspace(42, 5000, 45)
    curve = np.where(R < 120, (R / 120) ** 3, (R / 120) ** 2.1) / (1 + (R / 1500) ** 2.1)
    i0, i1 = fits.plateau_window(R, m.local_slope(curve, R), 120, 1500, 1.7, 0.25)
    assert R[i1] / R[i0] >= 1.7 and 120 <= R[i0] < R[i1] <= 1500
    assert fits.plateau_window(R, m.local_slope(curve, R), 120, 180, 1.7, 0.25) is None    # range too short
