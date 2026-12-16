"""Regression tests for the ninth-review fixes in step_analysis.py.

- DSP9-1: lightly damped ringing not decayed by 20 % of the half period was absorbed by the
  first pass's short exponential plateau: no ring was found, the second pass never ran, and
  tilt / overshoot were wrong without a warning.
- DSP9-2: the shortest plateau time constant (0.25 half periods) was too long for f_L above
  ≈ 1.27 f: overshoot 26 … 221 %, tilt above 100 %, no rise time.
"""

import math

import numpy as np
import pytest

import step_analysis as sa

FS = 10e6
N = 131072


def _metrics(f, f_l, f0, zeta, noise=0.0, seed=0):
    # as the reviewers' scripts: 12-bit steps on a 4 V span, optional noise
    h = lambda fr: sa.amp_response(fr, f_l=f_l, f0=f0, zeta=zeta)  # noqa: E731
    fs = FS if N * f / FS >= 4 else N * f / 4
    x = sa.periodic_square(h, f, fs, N)
    if noise:
        x = x + np.random.default_rng(seed).normal(0, noise, N)
    x = np.round(x / (4 / 4096)) * (4 / 4096)
    e = sa.edges(x)
    t0, p = sa.period_fit(e)
    y = sa.fold(x, t0, p, sa.fold_bins(p))
    return sa.square_metrics(y, p / fs)


def _periodic(f, f_l, f0, zeta):
    """One period of the steady-state response (rising edge at 0) on a fine grid."""
    h = lambda fr: sa.amp_response(fr, f_l=f_l, f0=f0, zeta=zeta)  # noqa: E731
    return sa.periodic_square(h, f, f * 65536, 65536)


def _overshoot_dc(f, f0, zeta):
    """True overshoot (% of the step) of a DC-coupled ±1 square: the plateau is at 1, the
    step 2 - ringing left over from the previous edge included."""
    return (float(np.max(_periodic(f, None, f0, zeta)[:32768])) - 1) / 2 * 100


def _tilt_theory(f, f_l):
    return 100 * math.tanh(math.pi * f_l / f / 2)


# --------------------------------------------------------------------------- DSP9-1
@pytest.mark.parametrize("f, f0, zeta", [(1000, 21e3, 0.05), (1000, 12e3, 0.1),
                                         (1000, 7e3, 0.2), (500, 6e3, 0.1),
                                         (1000, 11e3, 0.1), (1000, 16e3, 0.07),
                                         (1000, 31e3, 0.03)])
def test_dsp9_1_undecayed_light_ringing_is_found(f, f0, zeta):
    # DC-coupled: no tilt. The exponential plateau absorbed the ringing: 21 kHz ζ 0.05 read
    # tilt 19.7 % and overshoot 58.5 % (true 88.7 %), 12 kHz ζ 0.1 tilt 23.8 %, 7 kHz ζ 0.2
    # tilt −68 % and overshoot 125 %, 500 Hz with 6 kHz ζ 0.1 tilt 23.9 % - no ring, no
    # warning (ring_left < 15 %)
    for noise in (0.0, 0.005):
        r = _metrics(f, None, f0, zeta, noise=noise)
        assert r["ring_left"] < sa.RING_LEFT_WARN
        assert abs(r["tilt"]) < 0.5, (noise, r["tilt"])
        assert r["ring_hz"] == pytest.approx(f0 * math.sqrt(1 - zeta * zeta), rel=0.01)
        assert r["zeta"] == pytest.approx(zeta, rel=0.05)
        assert r["overshoot"] == pytest.approx(_overshoot_dc(f, f0, zeta), abs=2.0)
        assert r["undershoot"] == pytest.approx(_overshoot_dc(f, f0, zeta), abs=2.0)


def test_dsp9_1_real_lf_corner_with_light_ringing():
    # the ringing-found-on-the-line path must keep a real LF corner (f_L 3 Hz, 12 kHz ζ 0.1)
    r = _metrics(1000, 3, 12e3, 0.1)
    assert r["ring_hz"] == pytest.approx(12e3 * math.sqrt(0.99), rel=0.01)
    assert r["tilt"] == pytest.approx(_tilt_theory(1000, 3), abs=0.1)


@pytest.mark.parametrize("f0, zeta", [(18e3, 0.03), (7e3, 0.1), (8e3, 0.05)])
def test_dsp9_1_ringing_into_the_next_edge_still_warned(f0, zeta):
    # ringing that lasts to the next edge keeps its warning (the metrics are approximate)
    r = _metrics(1000, None, f0, zeta)
    assert r["ring_left"] > sa.RING_LEFT_WARN
    assert r["overshoot"] == r["overshoot"]          # a number, not NaN


# --------------------------------------------------------------------------- DSP9-2
@pytest.mark.parametrize("f, f_l", [(50, 70), (50, 80), (40, 80), (100, 150), (20, 30),
                                    (50, 60)])
@pytest.mark.parametrize("f0, zeta", [(100e3, 0.7), (200e3, 1.0)])
def test_dsp9_2_fast_lf_decay_is_measured(f, f_l, f0, zeta):
    # f_L above 1.27 f: the plateau decays faster than 0.25 half periods. It read overshoot
    # 26 … 221 % (true 4.6 % / 0), tilt up to 105 %, f_L 121 Hz for 80 Hz, no rise time
    for noise in (0.0, 0.005):
        r = _metrics(f, f_l, f0, zeta, noise=noise)
        os_true = 100 * math.exp(-math.pi * zeta / math.sqrt(1 - zeta * zeta)) if zeta < 1 \
            else 0.0
        assert r["overshoot"] == pytest.approx(os_true, abs=1.0)
        assert r["undershoot"] == pytest.approx(os_true, abs=1.0)
        assert r["tilt"] == pytest.approx(_tilt_theory(f, f_l), abs=0.05)
        assert r["f_l"] == pytest.approx(f_l, rel=0.01)
        assert r["rise"] is not None and r["fall"] is not None


@pytest.mark.parametrize("f", [50, 100, 1000])
def test_dsp9_2_rise_time_given_with_f_l_at_the_square_wave_frequency(f):
    # the step starts near the zero line, its mid crossing is at a few % of it and the 10 %
    # point came after it: no rise time at all (100 Hz with f_L 100 Hz)
    # (at 1 kHz the plateau droops by ≈ 2 % during the 2.7 µs edge: a little longer)
    r = _metrics(f, f, 200e3, 1.0)
    ref = _metrics(f, None, 200e3, 1.0)
    assert r["rise"] == pytest.approx(ref["rise"], rel=0.1)
    assert r["fall"] == pytest.approx(ref["fall"], rel=0.1)


@pytest.mark.parametrize("f, f_l", [(1000, 3000), (50, 200), (100, 500), (20, 100)])
def test_dsp9_2_tilt_below_100_and_no_f_l_beyond_measure(f, f_l):
    # tilt ≥ 99.9 %: f_L cannot be told apart (it was capped at 2.4 f and given), and a tilt
    # above 100 % (113 … 129 %) is an extrapolation error
    r = _metrics(f, f_l, 200e3, 1.0, noise=0.005)
    assert r["tilt"] <= sa.TILT_CAP < 100
    assert r["f_l"] is None


def test_dsp9_2_plateau_faster_than_the_bound_is_not_extrapolated():
    # f_L 7 f (τ 0.045 half periods, below PLATEAU_TAU_FAST): the plateau's level at the edge
    # cannot be extrapolated - no overshoot (NaN), rise time or f_L, tilt "all of it". It
    # read overshoot 6392 %, tilt 100.15 % and f_L 2.4 kHz
    r = _metrics(1000, 7000, 200e3, 1.0)
    assert math.isnan(r["overshoot"]) and math.isnan(r["undershoot"])
    assert r["rise"] is None and r["fall"] is None and r["f_h"] is None
    assert r["tilt"] == sa.TILT_CAP
    assert r["f_l"] is None


@pytest.mark.parametrize("f, f_l", [(1000, 300), (100, 60), (20, 15), (1000, 600)])
def test_dsp9_2_lf_corners_below_f_are_exact(f, f_l):
    # τ refined between the grid points: the grid alone read a false overshoot of 1 … 1.3 %
    # here (f_L 60 % … 75 % of the square-wave frequency)
    for f0, zeta in ((100e3, 0.7), (200e3, 1.0)):
        r = _metrics(f, f_l, f0, zeta)
        os_true = 100 * math.exp(-math.pi * zeta / math.sqrt(1 - zeta * zeta)) if zeta < 1 \
            else 0.0
        assert r["overshoot"] == pytest.approx(os_true, abs=0.5)
        assert r["tilt"] == pytest.approx(_tilt_theory(f, f_l), abs=0.05)
        assert r["f_l"] == pytest.approx(f_l, rel=0.01)


def test_square_metrics_speed():
    # the tab analyses 131072-sample records: the slowest case (low frequency, 32768 bins,
    # lightly damped ringing still there at the start of the plateau fit) stays well inside
    # a fraction of a second
    import time
    h = lambda fr: sa.amp_response(fr, f_l=5, f0=6e3, zeta=0.05)  # noqa: E731
    fs = N * 200 / 4
    x = sa.periodic_square(h, 200, fs, N)
    x = np.round(x / (4 / 4096)) * (4 / 4096)
    e = sa.edges(x)
    t0, p = sa.period_fit(e)
    y = sa.fold(x, t0, p, sa.fold_bins(p))
    sa.square_metrics(y, p / fs)
    t = time.perf_counter()
    for _ in range(3):
        sa.square_metrics(y, p / fs)
    assert (time.perf_counter() - t) / 3 < 0.5
