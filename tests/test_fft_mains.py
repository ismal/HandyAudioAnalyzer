"""Mains markers in the FFT analysis: hum lines at k x mains and supply sidebands at
f0 +/- k x mains (F1, FFT-tab part)."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import thd_analysis as ta  # noqa: E402

FS, N, F0 = 48828.125, 32768, 997.0


def _signal(fm=50.03, hum=(0.3e-3, 1e-3, 0.2e-3), am=2e-3, noise=10e-6, seed=2):
    t = np.arange(N) / FS
    rng = np.random.default_rng(seed)
    x = math.sqrt(2) * (1 + am * np.cos(2 * np.pi * 2 * fm * t)) * np.sin(2 * np.pi * F0 * t)
    for k, v in enumerate(hum, 1):
        x += math.sqrt(2) * v * np.sin(2 * np.pi * k * fm * t + k)
    return x + noise * rng.standard_normal(N)


def test_hum_lines_and_mains_frequency():
    r = ta.analyze(_signal(), FS, f0_hint=1000, mains=50, f_low=20)
    assert r.mains_found and r.mains == pytest.approx(50.03, abs=0.01)
    hum = {m.k: m for m in r.hum_lines}
    for k, v in ((1, 0.3e-3), (2, 1e-3), (3, 0.2e-3)):
        assert not hum[k].upper_limit
        assert 20 * math.log10(hum[k].vrms / v) == pytest.approx(0, abs=0.2)
    assert all(hum[k].upper_limit for k in range(4, 11))
    assert r.hum_vrms == pytest.approx(math.sqrt(0.3e-3 ** 2 + 1e-3 ** 2 + 0.2e-3 ** 2), rel=0.02)


def test_supply_sidebands_from_ripple_modulation():
    r = ta.analyze(_signal(), FS, f0_hint=1000, mains=50, f_low=20)
    sb = {m.k: m for m in r.sidebands}
    for k in (-2, 2):                       # AM depth 2e-3: each sideband -60 dBc
        assert not sb[k].upper_limit
        assert 20 * math.log10(sb[k].vrms / r.v1_rms) == pytest.approx(-60, abs=0.3)
        assert sb[k].note.startswith("may include hum")     # 997 Hz is near 20 x 50 Hz
    assert all(sb[k].upper_limit for k in (-3, -1, 1, 3))


def test_no_hum_gives_nominal_mains_and_no_lines():
    r = ta.analyze(_signal(hum=(0, 0, 0), am=0, seed=4), FS, f0_hint=1000, mains=60, f_low=20)
    assert not r.mains_found and math.isnan(r.mains) and r.mains_nominal == 60
    assert r.hum_vrms == 0


def test_line_on_the_fundamental_is_not_measured():
    t = np.arange(N) / FS
    x = math.sqrt(2) * np.sin(2 * np.pi * 100.0 * t) + 1e-5 * np.random.default_rng(1).standard_normal(N)
    r = ta.analyze(x, FS, f0_hint=100, mains=50, f_low=20)
    line = r.hum_lines[1]                    # 100 Hz: the fundamental itself
    assert not line.available and "fundamental" in line.note
    assert "H2" in r.hum_lines[3].note       # 200 Hz = H2


def test_mains_not_analysed_by_default():
    r = ta.analyze(_signal(), FS, f0_hint=1000)
    assert r.mains_lines == [] and math.isnan(r.mains_nominal)


def test_normal_quantile():
    assert ta._norm_quantile(0.975) == pytest.approx(1.959964, abs=1e-6)
    assert ta._norm_quantile(0.001) == pytest.approx(-3.090232, abs=1e-6)
