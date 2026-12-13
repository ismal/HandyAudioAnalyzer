"""Tests for the oscilloscope readout (scope_tab.measure and its helpers): Vrms / mean
over whole periods, least-squares frequency with hysteresis (review B13)."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scope_tab as st  # noqa: E402

RNG8, BITS = 8.0, 12                       # the tab's defaults: ±8 V, 12 bit
PHASES = np.linspace(0, 2 * np.pi, 24, endpoint=False)


def capture(sig, span, n=10000, noise=2e-3, seed=0, rng=RNG8):
    """Like SimScope: record length / span, 2 mV rms noise, 12-bit quantisation."""
    fs = n / span
    t = np.arange(n) / fs
    x = sig(t) + np.random.default_rng(seed).normal(0, noise, n)
    q = 2 * rng / 2 ** BITS
    return np.clip(np.round(x / q) * q, -rng, rng), fs


def sine(f, a=1.0, ph=0.0, dc=0.0):
    return lambda t: dc + a * np.sin(2 * np.pi * f * t + ph)


# ---------------------------------------------------------------- Vrms / mean
@pytest.mark.parametrize("ph", PHASES)
def test_50hz_at_5ms_is_partial(ph):
    """A quarter of a 50 Hz period on screen: no whole period, so the readout
    marks Vrms / mean as partial and shows no frequency (was 0.14 … 0.41 V)."""
    x, fs = capture(sine(50, ph=ph), 5e-3)
    m = st.measure(x, fs, RNG8, BITS)
    assert m["partial"] and m["freq"] is None


@pytest.mark.parametrize("ph", PHASES)
def test_vrms_and_mean_over_whole_periods(ph):
    """2.5 periods of 50 Hz (50 ms span) with 0.5 V DC: Vrms and mean are taken
    over the two whole periods, so they don't depend on the phase."""
    x, fs = capture(sine(50, ph=ph, dc=0.5), 50e-3)
    m = st.measure(x, fs, RNG8, BITS)
    assert not m["partial"]
    assert m["vrms"] == pytest.approx(1 / math.sqrt(2), rel=3e-3)
    assert m["mean"] == pytest.approx(0.5, abs=5e-3)
    # frequency needs 2 whole periods (3 rising crossings), which 2.5 periods may lack
    assert m["freq"] is None or m["freq"] == pytest.approx(50, rel=2e-3)
    x, fs = capture(sine(50, ph=ph, dc=0.5), 70e-3)     # 3.5 periods
    m = st.measure(x, fs, RNG8, BITS)
    assert m["vrms"] == pytest.approx(1 / math.sqrt(2), rel=3e-3)
    assert m["freq"] == pytest.approx(50, rel=2e-3)


def test_whole_record_std_would_be_wrong():
    """The case the fix is for: over 2.5 periods the plain std is off by percent."""
    errs = []
    for ph in PHASES:
        x, fs = capture(sine(50, ph=ph), 50e-3)
        errs.append(abs(x.std() * math.sqrt(2) - 1))
    assert max(errs) > 0.01


def test_one_full_period_is_enough_for_vrms():
    x, fs = capture(sine(300, ph=-0.5), 5e-3)        # 1.5 periods, 2 rising crossings
    m = st.measure(x, fs, RNG8, BITS)
    assert not m["partial"]
    assert m["vrms"] == pytest.approx(1 / math.sqrt(2), rel=5e-3)
    assert m["freq"] is None                         # frequency needs 2 periods


def test_dc_and_noise_are_not_partial():
    x, fs = capture(lambda t: np.full(len(t), 1.234), 5e-3)
    m = st.measure(x, fs, RNG8, BITS)
    assert not m["partial"] and m["freq"] is None
    assert m["mean"] == pytest.approx(1.234, abs=3e-3)
    # pure noise on a small range: many irregular crossings, no frequency
    x, fs = capture(lambda t: np.zeros(len(t)), 5e-3, noise=20e-3, rng=0.2, seed=3)
    m = st.measure(x, fs, 0.2, BITS)
    assert not m["partial"] and m["freq"] is None
    assert m["vrms"] == pytest.approx(20e-3, rel=0.05)


def test_square_wave():
    x, fs = capture(lambda t: np.where(np.sin(2 * np.pi * 1e3 * t + 1) >= 0, 1.0, -1.0), 5e-3)
    m = st.measure(x, fs, RNG8, BITS)
    assert m["vrms"] == pytest.approx(1.0, rel=2e-3)
    assert m["freq"] == pytest.approx(1e3, rel=1e-3)


# ----------------------------------------------------------------- frequency
def test_ripple_does_not_pull_the_frequency():
    """1 kHz + 20 % 100 Hz ripple at 5 ms: was 983 … 1018 Hz (first / last crossing)."""
    fr = []
    for ph in PHASES:
        for phr in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            x, fs = capture(lambda t: np.sin(2 * np.pi * 1e3 * t + ph)
                            + 0.2 * np.sin(2 * np.pi * 100 * t + phr), 5e-3, seed=int(ph * 10))
            fr.append(st.measure(x, fs, RNG8, BITS)["freq"])
    assert None not in fr
    assert min(fr) > 995 and max(fr) < 1005


@pytest.mark.parametrize("seed", range(10))
def test_noise_adds_no_false_crossings(seed):
    """1 kHz, 1 V pk with 50 mV rms noise: one crossing per period each way, and
    the least-squares frequency is accurate."""
    x, fs = capture(sine(1e3, ph=seed), 5e-3, noise=50e-3, seed=seed)
    rising, falling = st.edge_crossings(x, 2 * RNG8 / 2 ** BITS)
    assert len(rising) in (4, 5) and len(falling) in (4, 5)
    assert np.all(np.diff(rising) > 1500)            # 2000 samples per period
    m = st.measure(x, fs, RNG8, BITS)
    assert m["freq"] == pytest.approx(1e3, rel=2e-3)
    assert m["vrms"] == pytest.approx(math.sqrt(0.5 + 0.05 ** 2), rel=1e-2)


def test_lsq_period_uses_all_crossings():
    """Jitter on the first / last crossing hardly moves the least-squares period."""
    tc = np.arange(11) * 100.0
    tc[0] += 5
    tc[-1] -= 5
    assert st._lsq_period(tc) == pytest.approx(100 - 10 * 0.5 * 10 / 110, rel=1e-9)
    assert abs(st._lsq_period(tc) - 100) < abs((tc[-1] - tc[0]) / 10 - 100)


def test_irregular_periods_give_no_frequency():
    tc = np.array([0.0, 100, 180, 300, 390])
    assert st.period_from_crossings(tc, None) is None


def test_helpers_edge_cases():
    assert st.whole_period_window(None) is None
    assert st.whole_period_window(np.array([10.2])) is None
    assert st.whole_period_window(np.array([10.4, 110.6, 210.5])) == (10, 210)
    assert st.edge_crossings(np.zeros(5), 1e-3) is None
    assert st.measure_frequency(np.zeros(100), 1e3, 1e-3) is None
    x, fs = capture(sine(1e3, ph=0.7), 5e-3)
    assert st.measure_frequency(x, fs, 2 * RNG8 / 2 ** BITS) == pytest.approx(1e3, rel=1e-3)
