"""Review 2 PROBE-1: a tip range r = hw · k must set hardware range hw for any probe factor."""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bode_hs3                                                      # noqa: E402
from hs3_common import hw_range                                      # noqa: E402

HW = [0.2, 0.4, 0.8, 2.0, 4.0, 8.0, 20.0, 40.0, 80.0]


def test_hw_range_round_trip():
    for k in (1, 2, 10, 10.01, 10.09, 1.5, 99.02, 101, 0.5):
        for r in HW:
            assert hw_range(HW, r * k, k) == r, (k, r)
    assert hw_range(HW, 1.0, 1) == 2.0          # between ranges: the next one up
    assert hw_range(HW, 500, 1) == 80.0         # above all: the largest
    assert hw_range(HW, 0.001, 10) == 0.2


class _Ch:
    """A channel that, like a strict driver, takes the next range up for any excess."""
    ranges = HW

    def __init__(self):
        self._r = 8.0

    @property
    def range(self):
        return self._r

    @range.setter
    def range(self, v):
        self._r = next(h for h in HW if h >= v) if v <= HW[-1] else HW[-1]


def test_bode_set_range_with_odd_probe_factor():
    dev = bode_hs3.HS3.__new__(bode_hs3.HS3)
    dev.scp = SimpleNamespace(channels=[_Ch(), _Ch()])
    dev.k = (10.01, 1.0)
    for r in HW:
        assert abs(dev.set_range(0, r * 10.01) - r * 10.01) < 1e-9
