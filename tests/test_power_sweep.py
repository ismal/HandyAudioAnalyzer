"""Tests for the THD-vs-power helpers (run: python -m pytest -q tests diana/tests)."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from power_tab import parse_freqs, power_at_thd  # noqa: E402


def pts(rows):
    """rows: (power W, THD %) for channel 0."""
    return [dict(power=[p, float("nan")], thd=[t, float("nan")]) for p, t in rows]


def test_power_at_thd_log_log_interpolation():
    # THD doubles per power decade here: 1 % lies at sqrt(10) W between 1 W (0.5 %) and 10 W (2 %)
    p = power_at_thd(pts([(0.1, 0.25), (1.0, 0.5), (10.0, 2.0)]), 0, 1.0)
    assert p == pytest.approx(math.sqrt(10), rel=1e-9)


def test_power_at_thd_first_crossing_and_none():
    rows = [(0.01, 0.3), (0.1, 0.2), (1.0, 3.0), (2.0, 12.0)]
    assert power_at_thd(pts(rows), 0, 1.0) == pytest.approx(
        math.exp(math.log(0.1) + (math.log(1) - math.log(0.2)) / (math.log(3) - math.log(0.2))
                 * (math.log(1.0) - math.log(0.1))))
    assert power_at_thd(pts(rows), 0, 20.0) is None       # never reached
    assert power_at_thd(pts(rows), 1, 1.0) is None        # channel not measured


def test_parse_freqs():
    assert parse_freqs("1k, 40, 20") == [1000.0, 40.0, 20.0]
    assert parse_freqs("997") == [997.0]
    with pytest.raises(ValueError):
        parse_freqs("")
    with pytest.raises(ValueError):
        parse_freqs("50k")
