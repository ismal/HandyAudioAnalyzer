"""Tests for the two-tone IMD analysis (run: python -m pytest -q tests diana/tests)."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import imd_analysis as ia  # noqa: E402

FA, NB, FS, N = 3.125e6, 262144, 97656.25, 131072


def test_plan_on_the_scope_grid():
    # the buffer's 11.92 Hz steps are a whole number of the scope's 0.745 Hz bins
    c1, c2, f1, f2 = ia.plan(60, 7000, FA, NB)
    assert (c1, c2) == (5, 587)
    assert f1 == pytest.approx(59.605, abs=1e-3) and f2 == pytest.approx(6997.6, abs=0.1)
    for f in (f1, f2):
        assert (f * N / FS) == pytest.approx(round(f * N / FS), abs=1e-9)


def test_buffer_peak_and_tone_amplitudes():
    c1, c2, *_ = ia.plan(60, 7000, FA, NB)
    x, a1, a2 = ia.two_tone_buffer(c1, c2, 4.0, NB)
    assert np.max(np.abs(x)) == pytest.approx(1.0)
    assert a1 / a2 == pytest.approx(4.0) and a1 + a2 == pytest.approx(1.0, rel=1e-3)


def capture(method, shift, nonlin, noise=0.0, rng=None):
    _, f1, f2, ratio = ia.METHODS[method]
    c1, c2, f1a, f2a = ia.plan(f1, f2, FA, NB)
    t = shift + np.arange(N) / FS
    r = ratio / (ratio + 1)
    x = r * np.cos(2 * np.pi * f1a * t) + (1 - r) * np.cos(2 * np.pi * f2a * t)
    y = x + nonlin[0] * x * x + nonlin[1] * x ** 3
    if noise:
        y = y + rng.normal(0, noise, N)
    return y, f1a, f2a


@pytest.mark.parametrize("method", ["smpte", "ccif"])
def test_known_nonlinearity(method):
    """x + k2·x² + k3·x³: compare with the textbook product amplitudes."""
    k2, k3 = 0.01, 0.02
    rng = np.random.default_rng(3)
    caps = []
    for i in range(4):                                  # random capture start times
        y, f1, f2 = capture(method, rng.uniform(0, 1), (k2, k3), 1e-4, rng)
        comps = ia.components(method, f1, f2)
        caps.append(ia.phasors(y, FS, [a * f1 + b * f2 for _, a, b in comps]))
    m, se = ia.average(ia.align(caps, comps))
    mags, ok = ia.magnitudes(m, se)
    res = ia.results(method, comps, mags, ok)
    if method == "smpte":
        a1, a2 = 0.8, 0.2
        v2 = a2 + k3 * (0.75 * a2 ** 3 + 1.5 * a1 * a1 * a2)
        d2 = 2 * k2 * a1 * a2 / v2                       # f2 ± f1: k2·a1·a2 each
        d3 = 2 * 0.75 * k3 * a1 * a1 * a2 / v2          # f2 ± 2f1: ¾·k3·a1²·a2 each
        assert res["d2"][0] == pytest.approx(d2, rel=0.01)
        assert res["d3"][0] == pytest.approx(d3, rel=0.01)
        assert res["total"][0] == pytest.approx(math.hypot(d2, d3), rel=0.02)
    else:
        a = 0.5
        v = a + k3 * 2.25 * a ** 3
        assert res["d2"][0] == pytest.approx(k2 * a * a / (2 * v), rel=0.01)
        assert res["d3"][0] == pytest.approx(2 * 0.75 * k3 * a ** 3 / (2 * v), rel=0.01)
        assert res["ccif_d2"][0] == pytest.approx(2 * res["d2"][0])
        assert all(ok[:5]) and not any(ok[5:])     # a cubic makes no 5th-order products


def test_clean_signal_gives_upper_limits():
    rng = np.random.default_rng(4)
    caps = []
    for i in range(6):
        y, f1, f2 = capture("smpte", rng.uniform(0, 1), (0, 0), 1e-3, rng)
        comps = ia.components("smpte", f1, f2)
        caps.append(ia.phasors(y, FS, [a * f1 + b * f2 for _, a, b in comps]))
    m, se = ia.average(ia.align(caps, comps))
    mags, ok = ia.magnitudes(m, se)
    res = ia.results("smpte", comps, mags, ok)
    assert not res["d2"][1] and res["d2"][0] < 1e-3


def test_reference_subtraction():
    """Generator products at the input pass through a linear amplifier: nothing remains."""
    rng = np.random.default_rng(5)
    g = 20 * np.exp(0.3j)
    cin, cout = [], []
    for i in range(4):
        y, f1, f2 = capture("smpte", rng.uniform(0, 1), (0.01, 0), 0, rng)
        comps = ia.components("smpte", f1, f2)
        p = ia.phasors(y, FS, [a * f1 + b * f2 for _, a, b in comps])
        cin.append(p)
        cout.append(p * g)                               # flat gain and phase
    mi, si = ia.average(ia.align(cin, comps))
    mo, so = ia.average(ia.align(cout, comps, cin))
    m, se = ia.subtract_input(comps, mo, so, mi, si)
    assert np.max(np.abs(m[2:])) < 1e-9 * abs(m[1])


# ---------------------------------------------------------------- multitone
def test_multitone_plan_and_buffer():
    counts = ia.multitone_plan(FA, NB)
    assert len(counts) == 27 and counts == sorted(set(counts))
    assert all(c % 2 == 1 for c in counts)              # even-order products never on a tone
    step = FA / NB
    assert counts[0] * step >= 20 and counts[-1] * step <= 20000
    x, amp, crest = ia.multitone_buffer(counts, NB)
    assert np.max(np.abs(x)) == pytest.approx(1.0)
    assert 2.5 < crest < 3.5                            # about 10 dB
    a = np.abs(np.fft.rfft(x)) * 2 / NB
    assert np.allclose(a[counts], amp)
    assert np.sum(a ** 2) == pytest.approx(len(counts) * amp ** 2)


def _mt_spectrum(k2, k3, noise, navg, seed=0):
    counts = ia.multitone_plan(FA, NB)
    x, amp, _ = ia.multitone_buffer(counts, NB)
    rng = np.random.default_rng(seed)
    w = ia.bh4(N)
    acc = np.zeros(N // 2 + 1)
    for _ in range(navg):
        idx = ((rng.uniform(0, NB / FA) + np.arange(N) / FS) * FA).astype(np.int64) % NB
        s = x[idx]
        y = s + k2 * s * s + k3 * s ** 3 + rng.normal(0, noise, N)
        acc += np.abs(np.fft.rfft(y * w) * 2 / w.sum()) ** 2
    return ia.multitone_results(acc / navg, FS, FA, NB, counts, navg, mains=50.0), x, counts, amp


def _direct_td(x, counts, amp, k2, k3, parity=None):
    """The products' power on the empty grid points, computed from the distortion alone."""
    idx = ((np.arange(N) / FS) * FA).astype(np.int64) % NB
    s = x[idx]
    d = np.fft.rfft(k2 * s * s + k3 * s ** 3) / N * 2
    f = np.fft.rfftfreq(N, 1 / FS)
    g = np.arange(len(d)) // 16
    on = (np.arange(len(d)) % 16 == 0) & ~np.isin(g, counts) & (f >= 20) & (f <= 20000)
    if parity is not None:
        on &= g % 2 == parity
    return math.sqrt(np.sum(np.abs(d[on]) ** 2) / 2 / (len(counts) * amp ** 2 / 2))


def test_multitone_even_and_odd_order():
    r, x, counts, amp = _mt_spectrum(0.01, 0.0, 50e-6, 4)
    td, ok = r["res"]["td"]
    assert ok and td == pytest.approx(_direct_td(x, counts, amp, 0.01, 0), rel=0.05)
    assert r["res"]["even"][1] and not r["res"]["odd"][1]
    r, x, counts, amp = _mt_spectrum(0.0, 0.01, 50e-6, 4, seed=1)
    assert r["res"]["odd"][1] and not r["res"]["even"][1]
    assert r["res"]["odd"][0] == pytest.approx(_direct_td(x, counts, amp, 0, 0.01, 1), rel=0.05)


def test_multitone_clean_signal_and_noise():
    r, x, counts, amp = _mt_spectrum(0.0, 0.0, 50e-6, 4, seed=2)
    assert not any(r["res"][k][1] for k in ("td", "even", "odd"))
    assert int(r["prod_sig"].sum()) == 0
    # white noise in 20 Hz - 20 kHz, re the tones' total rms
    expect = 50e-6 * math.sqrt((20000 - 20) / (FS / 2)) / math.sqrt(len(counts) * amp ** 2 / 2)
    assert r["res"]["noise"][0] == pytest.approx(expect, rel=0.05)


def test_sweep_levels():
    import imd_tab
    lv = imd_tab.sweep_levels(0.1, 10, 5)
    assert len(lv) == 11 and lv[0] == pytest.approx(0.1) and lv[-1] == pytest.approx(10)
    assert lv[5] == pytest.approx(1.0)
    assert imd_tab.sweep_levels(2, 2, 5) == [2]
    assert imd_tab.sweep_levels(10, 1, 3)[0] == pytest.approx(1)
