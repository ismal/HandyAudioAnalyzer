"""Tests for the square-wave, oscillation and overload-recovery analysis (step_analysis.py)."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import step_analysis as sa  # noqa: E402

HS3 = {16: 195312.5, 14: 3.125e6, 12: 10e6}


def measure(f, fs, f_l=None, f0=None, zeta=0.7, noise=0.005, seed=1):
    rng = np.random.default_rng(seed)
    h = lambda fr: sa.amp_response(fr, f_l, f0, zeta, 10.0)   # noqa: E731
    n = 131072
    x = sa.periodic_square(h, f, fs, n, t0=rng.uniform(0, 1 / f)) + rng.normal(0, noise, n)
    t0, p = sa.period_fit(sa.edges(x))
    assert p == pytest.approx(fs / f, rel=1e-6)
    return sa.square_metrics(sa.fold(x, t0, p, sa.fold_bins(p)), p / fs)


def test_square_capture_choice():
    assert sa.square_capture(1000, HS3, 131072) == (12, 10e6)
    bits, fs = sa.square_capture(40, HS3, 131072)
    assert bits == 14 and fs == pytest.approx(131072 * 40 / 4)


@pytest.mark.parametrize("f, zeta", [(1000, 0.3), (10e3, 0.3), (1000, 0.15)])
def test_second_order_step(f, zeta):
    """Overshoot exp(-πζ/√(1-ζ²)), damped ringing f0·√(1-ζ²) and ζ itself."""
    f0 = 60e3
    m = measure(f, 10e6, f0=f0, zeta=zeta)
    assert m["pp"] == pytest.approx(20.0, rel=0.01)
    assert m["overshoot"] == pytest.approx(100 * math.exp(-math.pi * zeta / math.sqrt(1 - zeta ** 2)),
                                           abs=0.6)
    assert m["undershoot"] == pytest.approx(m["overshoot"], abs=0.3)
    assert m["ring_hz"] == pytest.approx(f0 * math.sqrt(1 - zeta ** 2), rel=0.02)
    assert m["zeta"] == pytest.approx(zeta, abs=0.02)
    assert (m["tilt"] is None) == (f > sa.TILT_MAX_F)


def test_tilt_and_lf_corner():
    """A first-order high-pass at 3 Hz tilts a 40 Hz square by tanh(π·3/40 / 2)."""
    m = measure(40, 131072 * 40 / 4, f_l=3.0, f0=60e3, zeta=0.7)
    assert m["tilt"] == pytest.approx(100 * math.tanh(math.pi * 3 / 40 / 2), abs=0.3)
    assert m["f_l"] == pytest.approx(3.0, rel=0.05)
    assert m["overshoot"] == pytest.approx(4.6, abs=0.8)     # against the tilted plateau
    assert m["ring_hz"] is None                              # ζ 0.7: no visible ringing


def test_oscillation_check():
    fs, n = 10e6, 131072
    rng = np.random.default_rng(2)
    t = np.arange(n) / fs
    clean = (4 * np.sin(2 * np.pi * 1000.17 * t) + 0.02 * np.sin(2 * np.pi * 3000.51 * t)
             + rng.normal(0, 1e-3, n))
    r = sa.oscillation(clean, fs, 1000)
    assert r["verdict"] == "ok" and r["line_v"] < 1e-4
    # 50 mV pk oscillation at 1.234 MHz on the positive half cycles only
    osc = 0.05 * np.clip(np.sin(2 * np.pi * 1000.17 * t), 0, 1) * np.sin(2 * np.pi * 1.234e6 * t)
    r = sa.oscillation(clean + osc, fs, 1000)
    assert r["verdict"] == "oscillation"
    assert r["line_f"] == pytest.approx(1.234e6, abs=2e3)
    assert r["level"] > r["line_v"]                          # sidebands added up
    assert np.max(np.abs(r["residual"][n // 4:3 * n // 4])) == pytest.approx(0.05, rel=0.2)
    assert sa.oscillation(rng.normal(0, 1e-3, n), fs, None)["verdict"] == "ok"


def test_burst_buffer():
    fa, nb = 50e6 / 96, 262144
    buf, f, n_b = sa.burst_buffer(nb, fa, 1000, 0.05, 0.1)
    assert f * nb / fa == pytest.approx(round(f * nb / fa))   # whole cycles: seamless loop
    assert abs(f - 1000) < 1.5
    assert np.max(np.abs(buf[:n_b])) == pytest.approx(1.0, abs=1e-6)
    assert np.max(np.abs(buf[n_b:])) == pytest.approx(0.1, abs=1e-6)
    assert abs(buf[n_b]) < 0.01                               # switches at a zero crossing


def test_recovery_after_blocking():
    """Gain 3 dB down after the burst, recovering with τ = 80 ms."""
    fa, nb = 50e6 / 96, 262144
    buf, f, n_b = sa.burst_buffer(nb, fa, 1000, 0.1, 0.1)
    fs, n, t0 = 97656.25, 131072, 0.31
    tt = np.arange(n) / fs
    u = buf[((t0 + tt) * fa).astype(np.int64) % nb]
    after = (t0 + tt) % (nb / fa) - n_b / fa
    k0 = 1 - 10 ** (-3 / 20)
    y = 10 * u * np.where(after > 0, 1 - k0 * np.exp(-after / 0.08), 1)
    t, a, d = sa.envelope(y, fs, f)
    rec = next(r for r in (sa.recovery(t, a, d, 1.0, e, 0.1, 0.38) for e in sa.burst_ends(t, a))
               if r is not None)
    m = sa.recovery_metrics(*rec, 0.1, 0.1)
    assert m["dip_db"] == pytest.approx(-3.0, abs=0.25)
    k1 = 1 - 10 ** (-1 / 20)
    assert m["t_1db"] == pytest.approx(0.08 * math.log(k0 / k1), abs=0.003)
    assert m["burst_db"] == pytest.approx(0.0, abs=0.05)
    assert m["lf_shift"] < 1e-3
