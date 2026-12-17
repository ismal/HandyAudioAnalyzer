"""Grid blocking at the output-tube grid (Overload recovery, CH1 at the grid): grid_block.py."""

import math

import numpy as np
import pytest

import grid_block as gb
import step_analysis as sa

REC_FA, REC_NBUF, REC_FS, N_REC = 50e6 / 96, 262144, 97656.25, 131072


def _record(f=1000.0, burst_ms=50, burst_in=1.0, quiet_rel=0.1, noise=0.02, hum=0.0,
            t_off=0.3, **sim):
    """A burst record and a quiet capture of the simulated grid, analysed as the tab does."""
    rng = np.random.default_rng(7)
    fs, n_pre = REC_FS, int(2.0 * REC_FS)

    def grid(level, buf, n):
        tt = t_off + (np.arange(n + n_pre) - n_pre) / fs
        u = level * buf[(tt * REC_FA).astype(np.int64) % REC_NBUF]
        y = gb.sim_grid(u, fs, **sim)[n_pre:]
        t = np.arange(n) / fs
        return (y + rng.normal(0, noise, n) + hum * np.sin(2 * np.pi * 50 * t)
                + 0.4 * hum * np.sin(2 * np.pi * 100 * t + 1))

    burst_s = burst_ms / 1000
    buf, f_t, _ = sa.burst_buffer(REC_NBUF, REC_FA, f, burst_s, quiet_rel)
    x = grid(burst_in, buf / np.max(np.abs(buf)), N_REC)
    qbuf, _ = sa.flat_buffer(REC_NBUF, REC_FA, f, 1.0)
    xq = grid(burst_in * quiet_rel, qbuf, 32768)
    bias, amp = gb.quiet_grid(*sa.envelope(xq, fs, f_t))
    t, a, d = sa.envelope(x, fs, f_t)
    tp, pos, neg = gb.peak_envelope(x, fs, f_t)
    span = REC_NBUF / REC_FA - burst_s - 0.025
    cur = None
    for e in sa.burst_ends(t, a):
        cur = gb.grid_curve(t, d, tp, pos, neg, e, burst_s, span)
        if cur is not None:
            break
    assert cur is not None
    return gb.grid_metrics(*cur, burst_s, sa.envelope_guard(f_t), bias, amp,
                           burst_in * quiet_rel, gain=20.0, load=8.0)


def test_blocking_shift_time_constant_clamp_and_onset():
    m = _record(tau=0.05, k=60.0, bias=-40.0)
    assert m["blocked"]
    assert m["bias"] == pytest.approx(-40.0, abs=0.1)
    assert m["tau"] == pytest.approx(0.05, rel=0.05)
    assert m["shift"] < -5.0 and m["burst_shift"] < -5.0
    assert 0.0 <= m["clamp"] < 1.0                     # grid conducts at the cathode (0 V)
    assert m["onset_gen"] == pytest.approx(40.0 / 60.0, rel=0.05)
    assert m["onset_w"] == pytest.approx((m["onset_gen"] * 20.0) ** 2 / 16.0)
    assert m["t_back"] is not None and 0.05 < m["t_back"] < 0.2


def test_long_time_constant_is_fitted_but_not_back_within_the_record():
    m = _record(tau=0.2)
    assert m["blocked"]
    assert m["tau"] == pytest.approx(0.2, rel=0.05)
    assert m["t_back"] is None                           # 10 % needs 0.46 s, the record 0.43 s


@pytest.mark.parametrize("burst_in", [0.5, 0.6])
def test_no_grid_current_below_the_clamp(burst_in):
    m = _record(burst_in=burst_in)            # 30 / 36 V pk on −40 V: peaks stay below 0 V
    assert not m["blocked"]
    assert m["tau"] is None and m["onset_gen"] is None and m["clamp"] is None
    assert m["pos_pk"] == pytest.approx(-40.0 + 60.0 * burst_in, abs=0.2)


def test_hum_on_the_grid_is_not_taken_for_a_shift():
    assert not _record(burst_in=0.6, hum=0.5)["blocked"]
    m = _record(hum=0.5)
    assert m["blocked"] and m["tau"] == pytest.approx(0.05, rel=0.1)


def test_cathode_bias_clamps_at_the_cathode_voltage():
    m = _record(bias=0.0, clamp=15.0)
    assert m["blocked"]
    assert m["clamp"] == pytest.approx(15.0, abs=1.0)
    assert m["onset_gen"] == pytest.approx(15.0 / 60.0, rel=0.08)


def test_low_tone_frequency():
    m = _record(f=100.0, burst_ms=100)
    assert m["blocked"] and m["tau"] == pytest.approx(0.05, rel=0.05)


def test_peak_envelope_of_a_sine():
    fs, f = 97656.25, 1000.0
    x = -3.0 + 2.0 * np.sin(2 * np.pi * f * np.arange(20000) / fs)
    t, pos, neg = gb.peak_envelope(x, fs, f)
    assert len(t) > 100
    assert np.allclose(pos, -1.0, atol=0.01) and np.allclose(neg, -5.0, atol=0.01)


def test_fit_recovery_exact_exponential():
    grid = np.arange(-0.07, 0.43, 5e-4)
    dc = -40.0 - 8.0 * np.exp(-np.clip(grid - 0.004, 0, None) / 0.07)
    A, B, tau, rms = gb.fit_recovery(grid, dc, 0.004)
    assert A == pytest.approx(-8.0, rel=1e-3) and B == pytest.approx(-40.0, abs=1e-3)
    assert tau == pytest.approx(0.07, rel=1e-3) and rms < 1e-3


def test_grid_problem():
    assert gb.grid_problem(-40.0, 3.0) is None
    assert gb.grid_problem(0.5, 3.0) is None                # cathode-biased stage
    assert "not a grid" in gb.grid_problem(350.0, 3.0)
    assert "not a grid" in gb.grid_problem(math.nan, 3.0)
    assert "at or below 0 V" in gb.grid_problem(30.0, 3.0)
    assert "Hardly any tone" in gb.grid_problem(-40.0, 0.01)
