"""Regression tests for the tenth-review fixes in step_analysis.py.

- DSP10-1: a slow edge (an HF bandwidth up to ≈ 12× the square-wave frequency) was still
  settling where the plateau fit starts, and the DSP9-2 fast-decay refit took its settling for
  an LF decay: a DC-coupled amplifier read tilt 99.9 %, overshoot NaN and no rise time (1 kHz
  through 8 kHz ζ 0.7), or a wrong tilt and overshoot without a warning (6 kHz ζ 0.7: 61 %;
  9 kHz ζ 0.6: −23.7 % and 18.7 % for 9.5 %).
- Contract C2 (HIS10-1, for step_tab): square_metrics() returns "jump", the step at the edges
  without overshoot (twice the midband amplitude), and "edge_pp", the peak to peak of the
  plateau levels right after the edges - with LF tilt both are above the late-plateau pp.
"""

import math
import time

import numpy as np
import pytest

import step_analysis as sa

N = 131072
FS = {12: 10e6, 14: 3.125e6}


def _response(f_l, hf):
    """hf: ("2nd", f0, ζ) or ("1st", corner)"""
    if hf[0] == "1st":
        return lambda fr: sa.amp_response(fr, f_l=f_l) / (1 + 1j * fr / hf[1])
    return lambda fr: sa.amp_response(fr, f_l=f_l, f0=hf[1], zeta=hf[2])


def _metrics(f, f_l, hf, bits=12, noise=0.0, seed=0, folded=False):
    # as the reviewers' scripts: periodic square, steps of a 4 V span, optional noise
    fs = FS[bits] if N * f / FS[bits] >= 4 else N * f / 4
    x = sa.periodic_square(_response(f_l, hf), f, fs, N)
    if noise:
        x = x + np.random.default_rng(seed).normal(0, noise, N)
    q = 4 / 2 ** bits
    x = np.round(x / q) * q
    t0, p = sa.period_fit(sa.edges(x))
    y = sa.fold(x, t0, p, sa.fold_bins(p))
    r = sa.square_metrics(y, p / fs)
    return (r, y) if folded else r


def _truth_dc(f, hf):
    """(overshoot %, 10 … 90 % rise time) of the DC-coupled ±1 square, from a fine grid."""
    y = sa.periodic_square(_response(None, hf), f, f * 65536, 65536)
    os_ = (float(np.max(y[:32768])) - 1) / 2 * 100
    yy = np.concatenate([y[-16384:], y[:32768]])
    t = np.arange(len(yy)) / (f * 65536)
    i90 = int(np.argmax(yy >= 0.8))
    i10 = int(np.where(yy[:i90] < -0.8)[0][-1]) + 1
    return os_, t[i90] - t[i10]


def _tilt_theory(f, f_l):
    return 100 * math.tanh(math.pi * f_l / f / 2)


SLOW_EDGES = [
    (1000, ("2nd", 8e3, 0.7)),      # tilt 99.9 %, overshoot NaN, no rise time
    (1000, ("2nd", 8e3, 1.0)),
    (1000, ("2nd", 10e3, 1.0)),
    (1000, ("2nd", 12e3, 1.0)),
    (1000, ("2nd", 6e3, 0.7)),      # tilt 61 %, f_L 455 Hz, overshoot 0.09 % for 4.6
    (1000, ("2nd", 9e3, 0.6)),      # tilt −23.7 %, overshoot 18.7 % for 9.5
    (1000, ("2nd", 12e3, 0.6)),
    (1000, ("2nd", 6e3, 1.5)),
    (1000, ("2nd", 8e3, 1.5)),
    (1000, ("2nd", 12e3, 1.5)),     # tilt −125 %
    (1000, ("2nd", 20e3, 1.5)),
    (1000, ("1st", 5e3)),           # tilt −97.9 %, rise 20 µs for 70
    (1000, ("1st", 6e3)),
    (1000, ("1st", 8e3)),
    (500, ("1st", 5e3)),
    (500, ("2nd", 3e3, 1.5)),
]


# --------------------------------------------------------------------------- DSP10-1
@pytest.mark.parametrize("f, hf", SLOW_EDGES)
@pytest.mark.parametrize("bits, noise", [(12, 0.0), (14, 0.005)])
def test_dsp10_1_slow_edge_on_a_dc_coupled_amplifier(f, hf, bits, noise):
    # DC coupled: no tilt, the overshoot and the rise time of the edge itself
    r = _metrics(f, None, hf, bits, noise)
    os_true, rise_true = _truth_dc(f, hf)
    assert abs(r["tilt"]) < 0.6
    assert r["f_l"] is None or r["f_l"] < 0.01 * f
    for k in ("overshoot", "undershoot"):
        assert r[k] == pytest.approx(os_true, abs=1.5)
    for k in ("rise", "fall"):
        assert r[k] == pytest.approx(rise_true, rel=0.03)
    assert r["f_h"] == pytest.approx(0.35 / rise_true, rel=0.03)
    assert r["ring_left"] < sa.RING_LEFT_WARN


@pytest.mark.parametrize("f0, zeta", [(8e3, 0.7), (10e3, 1.0), (12e3, 0.7)])
@pytest.mark.parametrize("bits", [12, 14])
def test_dsp10_1_slow_edge_with_noise(f0, zeta, bits):
    # the verifier's v0_noise.py: 5 mV rms on a ±1 V step still read 99.9 %
    r = _metrics(1000, None, ("2nd", f0, zeta), bits, 0.005, seed=3)
    os_true, rise_true = _truth_dc(1000, ("2nd", f0, zeta))
    assert abs(r["tilt"]) < 0.6
    assert r["overshoot"] == pytest.approx(os_true, abs=1.0)
    assert r["rise"] == pytest.approx(rise_true, rel=0.03)


@pytest.mark.parametrize("f, f_l, hf", [(1000, 5, ("2nd", 8e3, 0.7)),
                                        (1000, 5, ("2nd", 10e3, 1.0)),
                                        (500, 5, ("1st", 5e3)),
                                        (972.8, 128.74, ("2nd", 10233, 1.486)),
                                        (1000, 100, ("2nd", 8e3, 1.0))])
def test_dsp10_1_slow_edge_with_a_real_lf_corner(f, f_l, hf):
    # the tilt of a real LF corner is still measured behind a slow edge, and the 10 … 90 %
    # levels follow the drooping plateau (973 Hz, f_L 129 Hz, 10 kHz ζ 1.5 read a tilt of
    # 17.2 % for 20.5)
    r = _metrics(f, f_l, hf)
    os_true, rise_true = _truth_dc(f, hf)
    t = _tilt_theory(f, f_l)
    assert r["tilt"] == pytest.approx(t, abs=max(0.6, 0.03 * t))
    assert r["rise"] == pytest.approx(rise_true, rel=0.06)
    assert r["overshoot"] == pytest.approx(os_true, abs=1.5)


@pytest.mark.parametrize("f, f_l, hf", [(1000, 3000, ("2nd", 8e3, 0.7)),
                                        (500, 1500, ("1st", 5e3)),
                                        (1000, 7000, ("2nd", 8e3, 1.5))])
def test_dsp10_1_fast_lf_decay_behind_a_slow_edge_still_refitted(f, f_l, hf):
    # f_L 3 f: the LF decay is as fast as the edge (τ 53 µs for a 42 µs rise), but a first
    # fit with a tilt above 100 % is impossible and the fast-decay refit stands - not an
    # overshoot of 73 % from that first fit
    r = _metrics(f, f_l, hf)
    assert r["tilt"] > 99
    for k in ("overshoot", "undershoot"):
        assert math.isnan(r[k]) or abs(r[k]) < 2


def test_dsp10_1_ring_found_before_the_slow_edge_refit_is_kept():
    # 888 Hz with 11 kHz ζ 0.54 (a 9.25 kHz ring): the refit after the slow edge absorbed the
    # ring the first pass had found, and it was no longer given
    r = _metrics(888.4, None, ("2nd", 10961, 0.537), 14, 0.002, seed=169)
    assert r["ring_hz"] == pytest.approx(10961 * math.sqrt(1 - 0.537 ** 2), rel=0.03)
    assert r["zeta"] == pytest.approx(0.537, abs=0.03)
    assert abs(r["tilt"]) < 0.3


@pytest.mark.parametrize("f, f_l, f0, zeta", [(50, 70, 100e3, 0.7), (50, 80, 200e3, 1.0),
                                              (100, 150, 200e3, 1.0), (1000, 3000, 200e3, 1.0)])
def test_dsp10_1_dsp9_2_fast_lf_decay_unchanged(f, f_l, f0, zeta):
    # a fast edge: the DSP9-2 refit from PLATEAU_TAU_FAST still runs
    r = _metrics(f, f_l, ("2nd", f0, zeta))
    os_true = 100 * math.exp(-math.pi * zeta / math.sqrt(1 - zeta * zeta)) if zeta < 1 else 0.0
    assert r["tilt"] == pytest.approx(min(_tilt_theory(f, f_l), sa.TILT_CAP), abs=0.3)
    assert r["overshoot"] == pytest.approx(os_true, abs=1.0)


def test_dsp10_1_f_l_7f_still_not_extrapolated():
    r = _metrics(1000, 7000, ("2nd", 200e3, 1.0))
    assert math.isnan(r["overshoot"]) and r["rise"] is None
    assert r["tilt"] == sa.TILT_CAP


def test_dsp10_1_slow_edge_speed():
    # the extra passes after a slow edge stay well inside the time of the slowest case
    r, y = _metrics(500, None, ("2nd", 3e3, 1.5), folded=True)
    ps = 1 / 500
    sa.square_metrics(y, ps)
    t = time.perf_counter()
    for _ in range(3):
        sa.square_metrics(y, ps)
    assert (time.perf_counter() - t) / 3 < 0.25


# --------------------------------------------------------------------------- contract C2
def _edge_level(f, f_l):
    """level right after the edge of a ±1 periodic square through a first-order high-pass"""
    tau = 1 / (2 * math.pi * f_l)
    return 2 / (1 + math.exp(-1 / (2 * f) / tau))


@pytest.mark.parametrize("f, f_l", [(40, 5), (40, 10), (40, 20), (100, 20), (1000, 300)])
def test_c2_jump_and_edge_pp_with_lf_tilt(f, f_l):
    # with LF tilt the late-plateau pp is below the step and the peak after the edges (40 Hz
    # with f_L 10 Hz: pp 0.78 of the step, the level after the edge 1.37 of the amplitude)
    # (the 2.7 µs edge itself costs up to 1.2 % of the ideal level at 1 kHz)
    r = _metrics(f, f_l, ("2nd", 200e3, 1.0), bits=14)
    assert r["jump"] == pytest.approx(2.0, rel=0.01)
    assert r["edge_pp"] == pytest.approx(2 * _edge_level(f, f_l), rel=0.015)
    assert r["pp"] < r["jump"] < r["edge_pp"]


@pytest.mark.parametrize("f, hf", [(1000, ("2nd", 100e3, 0.7)), (1000, ("2nd", 21e3, 0.05)),
                                   (1000, ("2nd", 8e3, 0.7)), (100, ("1st", 50e3))])
def test_c2_without_tilt_jump_and_edge_pp_are_pp(f, hf):
    r = _metrics(f, None, hf)
    assert r["jump"] == pytest.approx(r["pp"], rel=0.005)
    assert r["edge_pp"] == pytest.approx(r["pp"], rel=0.005)
    assert r["edge_pp"] >= r["pp"]


@pytest.mark.parametrize("f, hf", [(5000, ("2nd", 50e3, 0.3)), (5000, ("1st", 50e3)),
                                   (2000, ("2nd", 200e3, 1.0))])
def test_c2_above_tilt_max_f(f, hf):
    # the plateau is a median: jump is pp, edge_pp from the waveform after the overshoot and
    # ringing (DC coupled: pp as well), never below pp
    r, y = _metrics(f, None, hf, folded=True)
    assert r["tilt"] is None
    assert r["jump"] == r["pp"]
    assert r["pp"] <= r["edge_pp"] <= np.ptp(y)
    assert r["edge_pp"] == pytest.approx(r["pp"], rel=0.02)


def test_c2_ringing_into_the_next_edge_is_not_the_peak():
    # 10 kHz with a 60 kHz ζ 0.1 ring that lasts to the next edge: there is no plateau to
    # extrapolate, and the ringing is not the peak "without overshoot" - edge_pp is pp (it
    # held what was left of the ringing, and the square wave was driven below the Output
    # level: fix-verifier note on HIS10-1)
    r, y = _metrics(10000, None, ("2nd", 60e3, 0.1), folded=True)
    assert r["jump"] == r["pp"]
    assert r["edge_pp"] == r["pp"]


# the fix verifier's cases: the 10 kHz square, the classic stability test of a tube amplifier
# into a capacitive load. The plateau's highest level after RING_START_MAX of the half period
# held the ringing, and edge_pp read up to 1.5x the true peak (50 kHz ζ 0.2), 1.17x where the
# ring was too damped to be found (30 kHz ζ 0.5)
@pytest.mark.parametrize("f, hf", [
    (10000, ("2nd", 50e3, 0.2)), (10000, ("2nd", 50e3, 0.3)), (10000, ("2nd", 50e3, 0.5)),
    (10000, ("2nd", 30e3, 0.5)), (10000, ("2nd", 30e3, 0.7)), (10000, ("2nd", 30e3, 0.2)),
    (10000, ("2nd", 30e3, 0.1)), (10000, ("2nd", 100e3, 0.1)), (5000, ("2nd", 30e3, 0.2)),
    (5000, ("2nd", 40e3, 0.1)), (5000, ("2nd", 20e3, 0.7)), (5000, ("2nd", 30e3, 0.5)),
    (2000, ("2nd", 30e3, 0.1)), (2000, ("2nd", 8e3, 0.7)), (2000, ("2nd", 50e3, 0.2))])
@pytest.mark.parametrize("bits, noise", [(12, 0.0), (14, 0.005)])
def test_c2_ringing_above_tilt_max_f_is_not_the_peak(f, hf, bits, noise):
    # the plateau is 1 (no LF tilt); with ringing into the next edge its late median pp can
    # be below it (10 kHz into 30 kHz ζ 0.5: 0.96) or above (ζ 0.1: 1.2), edge_pp is not
    # above it, or it is pp
    r = _metrics(f, None, hf, bits, noise)
    assert r["tilt"] is None
    assert r["pp"] <= r["edge_pp"] <= max(r["pp"], 2 * 1.035)


@pytest.mark.parametrize("f, f_l, hf, lo_, hi_", [
    (2000, 100, ("2nd", 50e3, 0.3), 0.98, 1.01),    # tilt with a ring that has decayed
    (5000, 200, ("2nd", 50e3, 0.3), 0.98, 1.01),
    (2000, 200, ("2nd", 10e3, 0.7), 0.96, 1.01),    # tilt behind a slow edge
    (2000, 10, ("2nd", 100e3, 0.2), 0.99, 1.01)])
def test_c2_lf_tilt_above_tilt_max_f_still_extrapolated(f, f_l, hf, lo_, hi_):
    # the line extended back to the edge still holds a real LF tilt (2 kHz with f_L 200 Hz:
    # the late median is 0.80 of the level after the edge)
    r = _metrics(f, f_l, hf, 14)
    ideal = 2 * _edge_level(f, f_l)
    assert lo_ * ideal <= r["edge_pp"] <= hi_ * ideal


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("noise", [0.001, 0.002])
def test_c2_noise_of_a_small_capture_is_not_the_peak(seed, noise):
    # the gain capture at a small probe level: 3 kHz into 60 kHz ζ 0.2 at 5 mV with 1 … 2 mV
    # of noise read a peak of 1.09 … 1.22x, the maximum of the noise (fix-verifier note)
    fs = N * 3000 / 4
    x = 0.005 * sa.periodic_square(_response(None, ("2nd", 60e3, 0.2)), 3000, fs, N)
    x = x + np.random.default_rng(seed).normal(0, noise, N)
    q = 0.08 / 4096
    x = np.round(x / q) * q
    t0, p = sa.period_fit(sa.edges(x))
    r = sa.square_metrics(sa.fold(x, t0, p, sa.fold_bins(p)), p / fs)
    assert r["edge_pp"] / 2 == pytest.approx(0.005, rel=0.02)


def test_c2_above_tilt_max_f_with_lf_tilt_conservative():
    # 2 kHz with f_L 200 Hz (tilt 30 %): the late median is low, edge_pp is not
    for f_l in (20, 200):
        r, y = _metrics(2000, f_l, ("2nd", 200e3, 1.0), folded=True)
        assert r["jump"] == r["pp"]
        assert 0.98 * 2 * _edge_level(2000, f_l) <= r["edge_pp"] <= np.ptp(y)
    assert r["edge_pp"] > 1.2 * r["pp"]


def test_c2_fast_decay():
    # f_L 7 f: no level at the edge - jump is pp, edge_pp the waveform's peak to peak
    r, y = _metrics(1000, 7000, ("2nd", 200e3, 1.0), folded=True)
    assert r["jump"] == r["pp"]
    assert r["edge_pp"] == pytest.approx(np.ptp(y))
    assert r["edge_pp"] > r["pp"]


def test_c2_extrapolation_over_a_slow_edge_capped():
    # f_L 3 f behind an 8 kHz edge: the plateau extrapolated to the edge read a jump of 5.3
    # for 2 - neither value is above the waveform's own peak to peak
    r, y = _metrics(1000, 3000, ("2nd", 8e3, 0.7), folded=True)
    assert r["jump"] <= np.ptp(y) + 1e-12
    assert r["pp"] <= r["edge_pp"] <= np.ptp(y) + 1e-12


def test_c2_always_finite():
    rng = np.random.default_rng(10)
    for _ in range(25):
        f = float(np.exp(rng.uniform(np.log(20), np.log(20e3))))
        f_l = None if rng.random() < 0.3 else f * float(np.exp(rng.uniform(np.log(0.01),
                                                                            np.log(7))))
        f0 = float(np.exp(rng.uniform(np.log(max(8e3, 4 * f)), np.log(300e3))))
        hf = ("2nd", f0, float(rng.uniform(0.05, 1.5)))
        r = _metrics(f, f_l, hf, int(rng.choice([12, 14])), float(rng.choice([0, 0.005])),
                     seed=int(rng.integers(1000)))
        assert r is not None
        assert math.isfinite(r["jump"]) and math.isfinite(r["edge_pp"])
        assert r["edge_pp"] >= r["pp"]
