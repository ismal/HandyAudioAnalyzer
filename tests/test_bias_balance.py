"""Tests for the Bias & balance tab's maths (balance_tab.py)."""

import cmath
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import balance_tab as bt  # noqa: E402


def test_balance_of_a_perfect_pair():
    db, ph, imb = bt.balance(-1.0)
    assert db == pytest.approx(0) and ph == pytest.approx(0, abs=1e-9) and imb == pytest.approx(0)


def test_balance_unequal_and_late():
    H = -1.04 * cmath.exp(-1j * math.radians(3.0))
    db, ph, imb = bt.balance(H)
    assert imb == pytest.approx(4.0)
    assert db == pytest.approx(20 * math.log10(1.04))
    assert ph == pytest.approx(-3.0)


def test_input_impedance_removes_the_scope():
    rs, f = 100e3, 1e3
    zin = 1 / (1 / 47e3 + 2j * math.pi * f * 150e-12)
    y_scope = bt.scope_admittance(f, 100e-12)
    zn = 1 / (1 / zin + y_scope)
    H = zn / (rs + zn)
    z = bt.input_impedance(H, rs, y_scope)
    assert abs(z - zin) / abs(zin) < 1e-9
    r, c = bt.r_parallel_c(z, f)
    assert r == pytest.approx(47e3) and c == pytest.approx(150e-12)


def test_input_impedance_open_without_current():
    assert bt.input_impedance(0.99999, 100e3, bt.scope_admittance(1e3, 100e-12)) is None


def test_open_calibration_interpolates():
    cal = [(100.0, 1e-6 + 1e-7j), (10e3, 1e-6 + 1e-5j)]
    y = bt.scope_admittance(1e3, 0, cal)
    assert y.real == pytest.approx(1e-6)
    assert y.imag == pytest.approx((1e-7 + 1e-5) / 2)


def test_bias_reading():
    fs, n, mains = 97656.25, 65536, 50.0
    t = np.arange(n) / fs
    x = 0.352 + 2e-3 * np.sin(2 * np.pi * 100 * t + 0.4) + 0.5e-3 * np.sin(2 * np.pi * 50 * t)
    r = bt.bias_reading(x, fs, mains, 10.0)
    assert r["dc"] == pytest.approx(0.352, abs=2e-5)
    assert r["i"] == pytest.approx(0.0352, rel=1e-3)
    assert r["ripple2"] == pytest.approx(2e-3 / math.sqrt(2), rel=1e-3)
    assert r["ripple1"] == pytest.approx(0.5e-3 / math.sqrt(2), rel=1e-3)
