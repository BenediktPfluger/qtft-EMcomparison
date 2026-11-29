import numpy as np
import pandas as pd
import pytest

from qtft_em.agglomerates import linked_groups, link_pairs, minimum_image, touches_border, unwrap_groups


def chain(n, spacing, start=(0.0, 0.0, 0.0), axis=2):
    P = np.tile(np.asarray(start, float), (n, 1))
    P[:, axis] += spacing * np.arange(n)
    return P


def test_rule_75nm_min5():
    big = chain(10, 50.0, (0, 0, 0))                 # one agglomerate of 10
    five = chain(5, 70.0, (0, 1000, 0))              # exactly 5 at 70 nm: agglomerate
    four = chain(4, 60.0, (0, 2000, 0))              # 4 linked: small group, not agglomerated
    lone = np.array([[0, 3000, 0.0], [0, 3080, 0.0]])  # 80 nm apart: two isolated cages
    g = linked_groups(np.vstack([big, five, four, lone]))
    assert list(g["component_size"]) == [10] * 10 + [5] * 5 + [4] * 4 + [1, 1]
    assert g["agglomerated"].sum() == 15
    assert g.loc[:9, "agglomerate"].eq(1).all() and g.loc[10:14, "agglomerate"].eq(2).all()
    assert g.loc[15:, "agglomerate"].eq(0).all()
    assert list(g["isolated"]) == [False] * 19 + [True, True]


def test_link_distance_inclusive_and_numbering_by_size():
    P = np.vstack([chain(3, 75.0, (0, 0, 0)), chain(6, 75.0001, (0, 500, 0))])
    g = linked_groups(P, min_qt=3)
    assert list(g["component_size"]) == [3, 3, 3, 1, 1, 1, 1, 1, 1]     # 75 nm links, 75.0001 nm does not
    assert g.loc[0, "component"] == 1                                   # largest component first


def test_periodic_links_across_the_face():
    L = 1000.0
    P = np.array([[500, 500, 10.0], [500, 500, 980.0]])                 # 30 nm apart through the face at x = 0
    assert len(link_pairs(P)) == 0
    assert len(link_pairs(P, box=L)) == 1
    with pytest.raises(ValueError):
        link_pairs(P + [0, 0, 100], box=L)                               # 1080 is outside [0, L)


def test_unwrap_puts_a_group_together():
    L = 1000.0
    P = chain(6, 50.0, (300, 300, 880.0)) % L                           # crosses x = L
    g = linked_groups(P, box=L)
    U, spans = unwrap_groups(P, g["agglomerate"], box=L)
    assert spans.to_dict() == {1: ""}
    d = np.diff(U[:, 2])
    assert np.allclose(np.abs(d), 50.0) and np.ptp(U[:, 2]) == pytest.approx(250.0)
    assert np.allclose(minimum_image(U - P, L), 0.0)                    # only shifted by box lengths


def test_unwrap_flags_a_group_wrapping_around_the_box():
    L = 500.0
    P = chain(10, 50.0, (100, 100, 0.0))                                 # closes on itself along x
    g = linked_groups(P, box=L)
    _, spans = unwrap_groups(P, g["agglomerate"], box=L)
    assert spans[1] == "x"


def test_touches_border():
    P = np.array([[5, 50, 50], [50, 50, 50], [50, 50, 60.0]])
    lab = np.array([1, 1, 2])
    hit = touches_border(P, lab, lower=[0, 0, 0], upper=[100, 100, 100], margin_nm=10)
    assert hit.to_dict() == {1: True, 2: False}
    assert isinstance(hit, pd.Series)


def test_split_giants_cuts_two_lobes_at_the_neck():
    from qtft_em.agglomerates import split_giants
    rng = np.random.default_rng(0)

    def lobe(c, n=600, r=250.0):
        d = rng.normal(size=(n, 3))
        d *= (r * rng.random(n) ** (1 / 3) / np.linalg.norm(d, axis=1))[:, None]
        return np.asarray(c, float) + d

    neck = np.c_[np.full(16, 500.0), np.full(16, 500.0), np.linspace(750, 1450, 16)]   # one chain, 47 nm steps
    P = np.vstack([lobe((500, 500, 500)), lobe((500, 500, 1700)), neck])
    g = linked_groups(P)
    assert g["agglomerate"].max() == 1                                   # one linked agglomerate
    agg = split_giants(P, g["agglomerate"], split_min_qt=1000)
    assert set(np.unique(agg)) == {1, 2}                                 # two pieces, all still agglomerated
    assert (agg[:600] == agg[0]).all() and (agg[600:1200] == agg[600]).all() and agg[0] != agg[600]
    assert np.array_equal(split_giants(P, g["agglomerate"], split_min_qt=5000), g["agglomerate"])   # too small
    ball = lobe((0, 0, 0), n=1500, r=300.0) + 1000
    gb = linked_groups(ball)
    assert np.array_equal(split_giants(ball, gb["agglomerate"], split_min_qt=1000), gb["agglomerate"])  # solid: whole
