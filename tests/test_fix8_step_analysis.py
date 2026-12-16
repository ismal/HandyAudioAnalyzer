"""Regression tests for the eighth-review fixes in step_analysis.py.

- DSP8-1: the square-wave plateau model. A straight line over 20 … 95 % of the half period
  gave a false overshoot under an LF roll-off (exponential plateau) and a false tilt / f_L
  when HF ringing had not decayed at 20 % of the half period.
"""

import math

import numpy as np
import pytest

import step_analysis as sa

FS = 10e6
N = 131072


def _metrics(f, f_l, f0, zeta, noise=0.0, seed=0):
    h = lambda fr: sa.amp_response(fr, f_l=f_l, f0=f0, zeta=zeta)  # noqa: E731
    fs = FS if N * f / FS >= 4 else N * f / 4
    x = sa.periodic_square(h, f, fs, N)
    if noise:
        x = x + np.random.default_rng(seed).normal(0, noise, N)
        x = np.round(x / (4 / 4096)) * (4 / 4096)            # 12-bit steps on ±2 V
    e = sa.edges(x)
    t0, p = sa.period_fit(e)
    y = sa.fold(x, t0, p, sa.fold_bins(p))
    return sa.square_metrics(y, p / fs)


def _tilt_theory(f, f_l):
    return 100 * math.tanh(math.pi * f_l / f / 2)


# --------------------------------------------------------------------------- DSP8-1 (a)
@pytest.mark.parametrize("f, f_l", [(100, 5), (100, 20), (50, 10), (40, 10), (1000, 50)])
def test_dsp8_1_lf_rolloff_gives_no_false_overshoot(f, f_l):
    # ζ = 1 at 200 kHz: the true overshoot is 0; the straight line read 2.9 % (100 Hz,
    # f_L 20 Hz) and 4.7 % (40 Hz, f_L 10 Hz)
    r = _metrics(f, f_l, 200e3, 1.0)
    assert r["overshoot"] < 0.3
    assert r["undershoot"] < 0.3
    assert r["tilt"] == pytest.approx(_tilt_theory(f, f_l), rel=0.01)
    assert r["f_l"] == pytest.approx(f_l, rel=0.01)


def test_dsp8_1_lf_rolloff_with_noise():
    for seed in range(2):
        r = _metrics(40, 10, 200e3, 1.0, noise=0.01, seed=seed)
        assert r["overshoot"] < 1.5                      # was 4.7 % without any noise
        assert r["f_l"] == pytest.approx(10, rel=0.02)


# --------------------------------------------------------------------------- DSP8-1 (b)
@pytest.mark.parametrize("f0, zeta", [(20e3, 0.1), (20e3, 0.2), (30e3, 0.05), (30e3, 0.1),
                                      (50e3, 0.05)])
def test_dsp8_1_undecayed_ringing_gives_no_false_tilt(f0, zeta):
    # DC-coupled: no tilt. 20 kHz ζ 0.1 read tilt 2.9 % and f_L 18.8 Hz
    r = _metrics(1000, None, f0, zeta)
    assert r["f_l"] is None
    assert abs(r["tilt"]) <= 0.05


@pytest.mark.parametrize("f0, zeta", [(20e3, 0.2), (30e3, 0.15), (25e3, 0.25)])
def test_dsp8_1_real_lf_corner_with_ringing(f0, zeta):
    # real f_L 5 Hz with a 20 kHz ζ 0.2 ring read 7.8 Hz
    r = _metrics(1000, 5, f0, zeta)
    assert r["f_l"] == pytest.approx(5, rel=0.1)
    assert r["tilt"] == pytest.approx(_tilt_theory(1000, 5), rel=0.1)


def test_dsp8_1_real_lf_corner_with_ringing_and_noise():
    for seed in range(2):
        r = _metrics(1000, 5, 20e3, 0.2, noise=0.01, seed=seed)
        assert r["f_l"] == pytest.approx(5, rel=0.1)


def test_dsp8_1_flat_plateau_with_noise_reports_no_tilt():
    # the exponential is used only when it fits significantly better than the line: noise
    # on a flat plateau must not pick a short time constant
    for f in (20, 100, 1000):
        for seed in range(3):
            r = _metrics(f, None, 50e3, 0.7, noise=0.01, seed=seed)
            assert r["f_l"] is None, (f, seed)
            assert abs(r["tilt"]) < 0.05


# --------------------------------------------------------------------------- unchanged
@pytest.mark.parametrize("f, f_l, f0, zeta", [(1000, 5, 50e3, 0.7), (1000, 20, 50e3, 0.3),
                                              (10000, None, 60e3, 0.2), (100, 2, 40e3, 0.5),
                                              (1000, None, 30e3, 0.1)])
def test_dsp8_1_normal_cases_stay_accurate(f, f_l, f0, zeta):
    r = _metrics(f, f_l, f0, zeta)
    os_th = 100 * math.exp(-math.pi * zeta / math.sqrt(1 - zeta * zeta))
    assert r["overshoot"] == pytest.approx(os_th, abs=0.7)
    if zeta < 0.6:
        assert r["zeta"] == pytest.approx(zeta, rel=0.03)
        assert r["ring_hz"] == pytest.approx(f0 * math.sqrt(1 - zeta * zeta), rel=0.02)
    if f_l:
        assert r["f_l"] == pytest.approx(f_l, rel=0.02)
    elif r["tilt"] is not None:
        assert r["f_l"] is None


# --------------------------------------------------------------------------- DSP8-5
def _q12(x, span=16.0):
    return np.round(x / (span / 4096)) * (span / 4096)


def test_dsp8_5_partial_cycle_sine_with_h3_is_not_clipped():
    # 20 Hz with 25 % H3 in 6.5 ms at 10 MSa/s, 12-bit steps on the 16 V range: the positive
    # side's 1 % band below its peak (2.8 mV) is narrower than one step (3.9 mV), so every
    # sample in it sat on one code and the record was flagged as clipped
    fs, n = 10e6, 65536
    t = np.arange(n) / fs
    for a, h3, ph in ((-0.25, 5 * np.pi / 6, np.pi / 18), (0.25, 11 * np.pi / 6, np.pi / 18)):
        th = 2 * np.pi * 20 * t + ph
        y = np.sin(th) + a * np.sin(3 * th + h3) + np.random.default_rng(0).normal(0, 1e-3, n)
        assert sa.waveform_clipped(_q12(y)) is False


def test_dsp8_5_quantised_clipping_still_caught():
    # the guard skips only sides whose band is narrower than one step: mild (5 %) and harder
    # clipping are still caught at 0.5 … 5 V on the 16 V range, tanh compression is not
    fs, n = 10e6, 131072
    t = np.arange(n) / fs + 0.37
    rng = np.random.default_rng(3)
    for f in (100, 1000, 10000):
        s = np.sin(2 * np.pi * f * t)
        for amp in (0.5, 1.0, 5.0):
            for c in (0.99, 0.95, 0.9):
                y = amp * np.clip(s, -c, c) / c + rng.normal(0, 1e-3, n)
                assert sa.waveform_clipped(_q12(y)) is True, (f, amp, c)
            for d in (1.2, 2.0, 3.0):
                y = amp * np.tanh(d * s) / np.tanh(d) + rng.normal(0, 1e-3, n)
                assert sa.waveform_clipped(_q12(y)) is False, (f, amp, d)
