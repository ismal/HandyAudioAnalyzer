"""Tests for the Bode response / balance summary (run: python -m pytest -q tests diana/tests)."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bode_balance import balance_summary, channel_summary, interp_logf, wrap_deg  # noqa: E402

F = np.logspace(0, 6, 241)                               # 1 Hz … 1 MHz, 40 points/decade


def bandpass(f, f_lo, f_hi, gain_db=20.0, invert=False):
    h = 10 ** (gain_db / 20) * (1j * f / f_lo) / (1 + 1j * f / f_lo) / (1 + 1j * f / f_hi)
    h = -h if invert else h
    return 20 * np.log10(np.abs(h)), np.degrees(np.angle(h))


def test_first_order_band_edges():
    g, p = bandpass(F, 10.0, 50e3)
    s = channel_summary(F, g, p, 1e3)
    assert s.gain_db == pytest.approx(20.0, abs=0.01)
    assert not s.inverted
    lo3, hi3 = s.edges[3.0]
    assert lo3 == pytest.approx(10.0, rel=0.02) and hi3 == pytest.approx(50e3, rel=0.02)
    lo1, hi1 = s.edges[1.0]                              # first order: −1 dB at f_c·0.5088
    assert hi1 == pytest.approx(50e3 * 0.5088, rel=0.02)
    assert lo1 == pytest.approx(10.0 / 0.5088, rel=0.02)
    assert s.lf_peak is None and s.hf_peak is None


def test_edges_outside_sweep_are_none():
    f = np.logspace(math.log10(20), math.log10(20e3), 31)
    g, p = bandpass(f, 2.0, 500e3)
    s = channel_summary(f, g, p, 1e3)
    assert s.edges[3.0] == (None, None)


def test_hf_peak_and_inverted_polarity():
    w0, q = 30e3, 1.0
    h = -10 / (1 - (F / w0) ** 2 + 1j * F / (q * w0))   # 2nd-order low-pass, inverting
    g, p = 20 * np.log10(np.abs(h)), np.degrees(np.angle(h))
    s = channel_summary(F, g, p, 1e3)
    assert s.inverted
    assert s.hf_peak is not None
    assert s.hf_peak[1] == pytest.approx(20 * math.log10(q / math.sqrt(1 - 1 / (4 * q * q))),
                                         abs=0.05)


def test_balance_and_nan_points():
    g1, p1 = bandpass(F, 10.0, 50e3, 20.0)
    g2, p2 = bandpass(F, 12.0, 30e3, 19.0)
    g2 = g2.copy()
    g2[100] = float("nan")                                # a clipped point is skipped
    b = balance_summary(F, g1, p1, g2, p2, 1e3)
    assert b.diff_ref_db == pytest.approx(1.0, abs=0.02)
    assert not b.balanced
    assert b.f_max_db == pytest.approx(20e3, rel=0.06)   # widest at the top of the band
    assert not b.opposite_polarity
    g3, p3 = bandpass(F, 10.0, 50e3, 20.0, invert=True)
    b = balance_summary(F, g1, p1, g3, p3, 1e3)
    assert b.opposite_polarity and b.balanced and abs(b.max_deg) < 0.01


def test_helpers():
    assert wrap_deg(190) == pytest.approx(-170)
    assert wrap_deg(-180) == 180.0
    assert interp_logf([10, 1000], [0, 2], 100) == pytest.approx(1.0)
    assert interp_logf([10, 1000], [0, 2], 5) is None
    assert channel_summary([1e3], [0], [0]) is None
