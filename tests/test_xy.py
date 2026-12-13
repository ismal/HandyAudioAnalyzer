"""Tests for the XY transfer analysis (xy_analysis.py) on synthetic amplifiers."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import xy_analysis as xa  # noqa: E402

FS, N, F = 3.125e6, 131072, 1000.0


def amplifier(v, k=0.0, w=0.3, vpos=None, vneg=None):
    """Crossover (k: gain loss within ±w) and soft clipping (vpos / vneg)."""
    v = v - k * w * np.tanh(v / w)
    if vpos:
        v = np.where(v > 0, vpos * np.tanh(v / vpos), vneg * np.tanh(v / vneg))
    return v


def run(a=0.2, gain=20.0, tau=5e-6, sign=1, seed=1, **kw):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 1) + np.arange(N) / FS
    x = a * np.sin(2 * np.pi * F * t)
    y = sign * amplifier(gain * a * np.sin(2 * np.pi * F * (t - tau)), **kw)
    y = y + rng.normal(0, 3e-4, N)
    m = xa.bins_for(FS, F)
    return xa.fold(x, FS, F, m), xa.fold(y, FS, F, m)


def test_fold_keeps_one_cycle():
    m = xa.bins_for(FS, F)
    assert m == 3125
    t = np.arange(N) / FS
    y = xa.fold(np.sin(2 * np.pi * F * t), FS, F, m)
    assert abs(xa.fundamental(y)) == pytest.approx(1.0, rel=1e-3)


def test_linear_amplifier():
    r = xa.metrics(xa.transfer(*run()))
    assert r["gain"] == pytest.approx(20.0, rel=1e-3)
    assert r["phase"] == pytest.approx(-360 * F * 5e-6, abs=0.05)   # delay taken out
    assert not r["inverted"] and not r["kink"]
    assert r["kind_pos"] == r["kind_neg"] == "linear"
    assert r["dev_rms"] < 0.1


def test_crossover_kink():
    r = xa.metrics(xa.transfer(*run(k=0.25)))
    assert r["kink"]
    assert r["g_zero"] == pytest.approx(0.8, abs=0.03)
    assert r["kind_pos"] == "linear"


def test_asymmetric_clipping_inverted():
    r = xa.metrics(xa.transfer(*run(a=0.6, tau=20e-6, sign=-1, vpos=9.0, vneg=12.0)))
    assert r["inverted"] and r["gain"] < 0
    assert r["phase"] == pytest.approx(-360 * F * 20e-6, abs=0.1)
    # the inverted output flattens first on its negative side (vpos = 9 V of the original)
    assert r["g_neg"] < r["g_pos"] < 0.9
    assert r["kind_neg"] == r["kind_pos"] == "compressing"


def test_self_reference_matches():
    fx, fy = run(k=0.25)
    a = xa.metrics(xa.transfer(fx, fy))
    b = xa.metrics(xa.transfer(None, fy, self_ref=True))
    assert b["g_zero"] == pytest.approx(a["g_zero"], abs=0.01)
    assert b["dev_rms"] == pytest.approx(a["dev_rms"], rel=0.05)


def test_align_makes_records_averageable():
    m = 512
    ph = np.arange(m) / m * 2 * math.pi
    y1 = np.sin(ph + 0.3) + 0.1 * np.sin(3 * (ph + 0.3))
    y2 = np.sin(ph + 2.0) + 0.1 * np.sin(3 * (ph + 2.0))
    a1 = xa.align_to(y1, xa.fundamental(y1))
    a2 = xa.align_to(y2, xa.fundamental(y2))
    assert np.max(np.abs(a1 - a2)) < 1e-9
