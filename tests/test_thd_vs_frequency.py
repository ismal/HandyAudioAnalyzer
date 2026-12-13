"""Tests for the THD-vs-frequency helpers (run: python -m pytest -q tests diana/tests)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from freq_tab import avoid_mains, bandwidth_edges, freq_grid, mains_clearance  # noqa: E402


@pytest.mark.parametrize("mains", [50.0, 60.0])
def test_grid_misses_mains_lines(mains):
    grid = freq_grid(20, 20e3, 6, mains)
    plain = np.geomspace(20, 20e3, len(grid))
    assert len(grid) == 19
    for f, f0 in zip(grid, plain):
        assert abs(f / f0 - 1) <= 0.04 + 1e-9                 # nudged by at most 4 %
        assert mains_clearance(f, mains) >= 2.0                # first 5 harmonics clear


def test_avoid_mains_leaves_clear_frequencies_alone():
    assert avoid_mains(997.0, 50.0) == 997.0
    assert avoid_mains(1000.0, 50.0) != 1000.0                 # 1 kHz is a mains harmonic


def bw_points(f_lo, f_hi, p0=10.0):
    """Power at the THD level of a channel whose limit falls as a first-order roll-off at
    f_lo and f_hi (half power there)."""
    out = []
    for f in np.geomspace(10, 40e3, 31):
        p = p0 / (1 + (f_lo / f) ** 2) / (1 + (f / f_hi) ** 2)
        out.append(dict(freq=f, pmax=[p, None], chs=[0]))
    return out


def test_bandwidth_edges():
    p_ref, lo, hi = bandwidth_edges(bw_points(30.0, 25e3), 0)
    assert p_ref == pytest.approx(10.0, rel=0.01)
    assert lo == pytest.approx(30.0, rel=0.05)                 # log-log interpolation
    assert hi == pytest.approx(25e3, rel=0.05)


def test_bandwidth_edges_not_reached():
    p_ref, lo, hi = bandwidth_edges(bw_points(1.0, 1e6), 0)
    assert p_ref == pytest.approx(10.0, rel=0.01)
    assert lo is None and hi is None
    assert bandwidth_edges(bw_points(30.0, 25e3), 1) == (None, None, None)
