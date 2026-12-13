"""Tests for hum_analysis (run: python -m pytest -q tests diana/tests)."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hum_analysis as ha  # noqa: E402

FS, N = 195312.5, 131072
HUM = {1: 1.5e-3, 2: 2.5e-3, 3: 0.4e-3, 5: 0.15e-3}
NOISE = 150e-6           # V rms over 0 … fs/2


def captures(mains=50.03, hum=HUM, noise=NOISE, extra=None, n_cap=4, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(N) / FS
    out = []
    for _ in range(n_cap):
        x = rng.normal(0, noise, N)
        for k, v in hum.items():
            x += math.sqrt(2) * v * np.cos(2 * np.pi * k * mains * t + rng.uniform(0, 6.3))
        for f, v in (extra or {}).items():
            x += math.sqrt(2) * v * np.cos(2 * np.pi * f * t + rng.uniform(0, 6.3))
        out.append(x)
    return out


def test_a_weighting_reference_values():
    # IEC 61672-1 table: "31.5 Hz" (exactly 10^1.5 Hz) -39.4, 100 Hz -19.1, 1 kHz 0,
    # 10 kHz -2.5 dB
    got = ha.a_weight_db([10 ** 1.5, 100, 1000, 10000])
    assert np.allclose(got, [-39.4, -19.1, 0.0, -2.5], atol=0.1)


def test_hum_lines_mains_and_totals():
    r = ha.analyze(captures(), FS, mains=50, f_low=20, f_high=20e3)
    assert r.mains_found
    assert r.mains == pytest.approx(50.03, abs=0.002)
    for ln in r.lines:
        true = HUM.get(ln.k, 0.0)
        assert ln.present == (true > 0)
        if true:
            assert ln.vrms == pytest.approx(true, rel=0.01)
    hum = math.sqrt(sum(v * v for v in HUM.values()))
    assert r.hum_rms == pytest.approx(hum, rel=0.005)
    bw = (r.f_high - r.f_low) / (FS / 2)
    assert r.noise_rms == pytest.approx(NOISE * math.sqrt(bw), rel=0.03)


def test_a_weighted_noise_matches_theory():
    r = ha.analyze(captures(), FS, mains=50, f_low=20, f_high=20e3)
    f = np.linspace(r.f_low, r.f_high, 200000)
    wa = 10 ** (ha.a_weight_db(f) / 10)
    theory = NOISE * math.sqrt(np.sum(wa) * (f[1] - f[0]) / (FS / 2))
    assert r.a_noise_rms == pytest.approx(theory, rel=0.03)


def test_60_hz_mains():
    r = ha.analyze(captures(mains=59.97), FS, mains=60)
    assert r.mains_found and r.mains == pytest.approx(59.97, abs=0.002)
    assert r.lines[1].vrms == pytest.approx(2.5e-3, rel=0.01)


def test_no_hum_and_a_stray_tone_is_not_hum():
    # 1 kHz is 20 x 50 Hz, but with no hum at 50/100/150 Hz it is not a hum line
    r = ha.analyze(captures(hum={}, extra={1000.0: 50e-6}), FS, mains=50, n_harmonics=25)
    assert not r.mains_found
    assert r.hum_rms == 0.0
    assert not any(ln.present for ln in r.lines)


def test_too_short_record_is_refused():
    x = captures(n_cap=1)[0][:32768]          # 6 Hz bins: 50 Hz lobes would overlap
    with pytest.raises(ValueError, match="too short"):
        ha.analyze([x], FS, mains=50)


def test_band_edges_follow_settings():
    r = ha.analyze(captures(), FS, mains=50, f_low=400, f_high=22e3)
    assert r.f_low == pytest.approx(400, abs=2 * r.df)
    assert r.f_high == pytest.approx(22e3, abs=2 * r.df)
    # hum below 400 Hz is outside the band: only noise remains in the totals
    assert r.hum_rms < 0.2e-3
