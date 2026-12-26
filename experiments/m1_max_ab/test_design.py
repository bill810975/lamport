"""Synthetic checks. Muse Glimmer provided examples for order and boundary effects."""

import math

import pytest
from analysis import peak, summarize
from design import ORDERS, PAIRS, training


def test_design():
    cells = training()
    assert len({(r.clients, r.prompt) for r in cells}) == len(cells) == 12
    assert sum(r.count for r in cells) == 432
    assert {r.clients for r in cells}.isdisjoint({8, 16})
    assert all(r.prompt != 512 and r.output != 64 for r in cells)
    assert tuple(p[1] for p in PAIRS[:4]) == ORDERS
    assert len({p[0] for p in PAIRS}) == 6


@pytest.mark.parametrize(
    ("intervals", "expected"),
    [
        ([], 0),
        ([(0, 5), (5, 10), (0, 10)], 2),
        ([(2, 4), (2, 4), (2, 4), (4, 6)], 3),
        ([(0, 10), (1, 9), (2, 8), (3, 7), (4, 6)], 5),
        ([(8, 10), (0, 2), (3, 5), (4, 6), (5, 7)], 2),
        ([(1, 4), (2, 6), (3, 5), (6, 9), (0, 3)], 3),
    ],
)
def test_overlap(intervals, expected):
    assert peak(intervals) == expected
    assert peak(reversed(intervals)) == expected


@pytest.mark.parametrize("bad", [(0, 0), (2, 1), (-1, 2), (False, 1), (0, math.inf), (math.nan, 1)])
def test_interval_errors(bad):
    with pytest.raises(ValueError):
        peak([bad])


@pytest.mark.parametrize(
    ("dp", "pd", "plan", "second"),
    [
        ((100, 50), (50, 100), 1, 0.5),  # just a second-launch slowdown
        ((100, 50), (100, 50), 0.5, 1),  # just a plan slowdown
        ((100, 100), (200, 50), 0.5, 2),  # two effects cancel in DP
        ((100, 100), (100, 100), 1, 1),
    ],
)
def test_effects(dp, pd, plan, second):
    rows = [(1, "DP", *dp), (2, "PD", *pd), (3, "PD", *pd), (4, "DP", *dp)]
    result = summarize(rows)
    assert result["plan_ratio"] == pytest.approx(plan)
    assert result["second_ratio"] == pytest.approx(second)


VALID = [(i, order, 10, 12) for i, order in enumerate(ORDERS, 1)]


@pytest.mark.parametrize(
    "bad",
    [
        VALID[:3],
        VALID * 2,
        [VALID[1], *VALID[1:]],
        [(1, "PD", 10, 12), *VALID[1:]],
        [(True, "DP", 10, 12), *VALID[1:]],
    ],
)
def test_reject_wrong_sequence(bad):
    with pytest.raises(ValueError):
        summarize(bad)


@pytest.mark.parametrize("rate", [False, True, None, math.inf, -math.inf, math.nan, -2, 0])
def test_reject_bad_rate(rate):
    for values in ((rate, 10), (10, rate)):
        with pytest.raises(ValueError):
            summarize([(1, "DP", *values), *VALID[1:]])
