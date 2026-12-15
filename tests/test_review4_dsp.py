"""Fourth review: DSP and analysis findings DSP4-1 … DSP4-7 and FHI4-1 (multitone plan).

Synthetic arrays and the real analysis functions only: the HS3 is never opened.
Run: python -m pytest -q tests/test_review4_dsp.py
"""

import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bode_hs3 as bh  # noqa: E402
import hum_analysis as ha  # noqa: E402
import imd_analysis as ia  # noqa: E402
import thd_analysis as ta  # noqa: E402

FA, NB, FS, N = 3.125e6, 262144, 97656.25, 131072


# --------------------------------------------------------------------------- DSP4-1
def test_acquisition_rate_is_not_a_multiple_of_f0():
    """fs = 25·f0 made every alias of Hn land on H(25−n): a real 4 % H23 at 230 kHz read
    as H2 = THD = 4.000 %. The planned fs/f0 must be an integer + 1/2."""
    f0 = 10000.0
    bits, fs, ok = ta.choose_acquisition(f0, 10, 65536,
                                         {12: 1e6, 14: 3.125e6, 16: 195312.5})
    assert ok
    assert abs(fs / f0 - round(fs / f0)) == pytest.approx(0.5, abs=0.01)
    t = np.arange(65536) / fs
    x = np.sin(2 * np.pi * f0 * t) + 0.04 * np.sin(2 * np.pi * 23 * f0 * t)
    r = ta.analyze(x, fs, f0_hint=f0, n_harmonics=10)
    h2 = next(h for h in r.harmonics if h.order == 2)
    assert h2.pct < 1.0                     # before: 4.000 % (H23 folded onto H2)


# --------------------------------------------------------------------------- DSP4-2
class GridSimulated(bh.Simulated):
    """A simulator that, like the HS3, only sets sample_rate_max / 2^k."""
    rate_grid = True

    def acquire(self, fs, n):
        r = float(self.sample_rate_max)
        while r > fs:
            r /= 2
        return super().acquire(r, n)


def test_grid_instrument_never_fits_a_singular_rate():
    """16-bit 97.65625 kHz is fs_max/2: every grid rate is a multiple of fs/2, so the
    sine fit is singular. Before, clear_rate returned an off-grid rate, the driver rounded
    it to 97.65625 kHz and the singular fit was used silently (−12.13 dB / 0°)."""
    dev = GridSimulated(resolution=16)
    args = SimpleNamespace(amplitude=1.0, mode="transfer", mains=50.0,
                           record_length=10000, periods=20)
    assert bh.clear_rate(97656.25, 195312.5, 10000, 195312.5) is None
    assert bh.clear_rate(50000.0, 195312.5, 10000, 195312.5) == pytest.approx(195312.5)
    dev.set_frequency(97656.25)
    with pytest.raises(RuntimeError, match="multiple of half the sample rate"):
        bh.measure_point(dev, 97656.25, args,
                         [dev.set_range(0, 8), dev.set_range(1, 8)])
    # a frequency one grid rate can measure is still measured correctly
    dev.set_frequency(50000.0)
    r = bh.measure_point(dev, 50000.0, args, [dev.set_range(0, 8), dev.set_range(1, 8)])
    assert bh.nyquist_clear(50000.0, r["fs"], 10000) >= bh.NYQ_CLEAR
    h = dev.transfer_h(50000.0)
    assert r["gain_db"] == pytest.approx(20 * math.log10(abs(h)), abs=0.3)
    assert r["phase_deg"] == pytest.approx(math.degrees(np.angle(h)), abs=1.0)


# --------------------------------------------------------------------------- DSP4-3
def test_empty_thdn_band_is_refused():
    """A band inside the fundamental lobe (1 kHz, 998–1002 Hz) left no non-fundamental
    bin: THD+N 0.000 %, SNR inf dB, noise 0 V, ENOB inf bit."""
    n = 65536
    t = np.arange(n) / FS
    x = np.sin(2 * np.pi * 1000.0 * t) \
        + 1e-5 * np.random.default_rng(1).standard_normal(n)
    with pytest.raises(ValueError, match="no bin outside the fundamental"):
        ta.analyze(x, FS, f0_hint=1000.0, bandwidth=1002.0, f_low=998.0)


# --------------------------------------------------------------------------- DSP4-4
def test_one_average_calls_nothing_measured():
    """With one capture the standard error is 0, so |m| < 3·0 was never true: every
    product, even a pure-noise phasor, was flagged measured and the upper limits went."""
    comps = ia.components("smpte", 60.0, 7000.0)
    mean = np.array([4.0, 1.0] + [1e-6] * (len(comps) - 2))
    mags, ok = ia.magnitudes(mean, np.zeros(len(mean)), 1)
    assert not ok.any()
    res = ia.results("smpte", comps, mags, ok)
    assert not res["d2"][1] and not res["total"][1] and not res["arith"][1]
    v, se = ia.average([mean])               # the same zeros from average()
    mags1, ok1 = ia.magnitudes(v, se, 1)
    assert not ok1.any()
    # two captures still test against their scatter
    _, ok2 = ia.magnitudes(np.array([1.0, 1e-6]), np.array([1e-3, 1e-6]), 2)
    assert ok2.tolist() == [True, False]


# --------------------------------------------------------------------------- DSP4-5
def test_thd_upper_limit_does_not_double_count_the_clipped_lobes(monkeypatch):
    """The upper limit added thr_tot to the already clipped positive lobe sum, which is
    biased up by the negative lobes it discarded (Monte Carlo: 1.14×, max 1.38×). With
    a known threshold the reported power must be max(Σ(pn − e), 0) + thr_tot."""
    monkeypatch.setattr(ta, "median_rel_var", lambda *a, **k: 0.0)
    monkeypatch.setattr(ta, "pearson3_excess", lambda *a, **k: 2.0)   # thr_tot = 2·Σe
    rng = np.random.default_rng(39)
    caps = [ta.synth("sine", 997, 1.0, FS, 65536, noise_rms=1e-3, rng=rng)
            for _ in range(4)]
    r = ta.analyze(caps, FS, f0_hint=997, n_harmonics=10, f_low=20)
    assert r.thd_upper_limit
    e_tot = sum(h.noise_vrms ** 2 for h in r.harmonics if h.available)
    p_sum = sum(h.vrms_raw ** 2 - h.noise_vrms ** 2
                for h in r.harmonics if h.available)
    positive = sum(max(h.vrms_raw ** 2 - h.noise_vrms ** 2, 0.0)
                   for h in r.harmonics if h.available)
    reported = r.thd_ratio ** 2 * r.v1_rms ** 2
    assert positive > p_sum                       # the old hybrid really is bigger
    assert reported == pytest.approx(max(p_sum, 0.0) + 2 * e_tot, rel=1e-12)
    assert reported < positive + 2 * e_tot


# --------------------------------------------------------------------------- DSP4-6
def _multitone_spectrum(k2, k3, noise, navg, seed=0):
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
    return ia.multitone_results(acc / navg, FS, FA, NB, counts, navg, mains=50.0)


def test_multitone_tdn_keeps_the_upper_limit():
    """A clean, noise-only multitone gives TD as an upper limit. TD+N then dropped the
    flag and equalled the noise alone ('measured', with no '<')."""
    r = _multitone_spectrum(0.0, 0.0, 50e-6, 4, seed=2)
    td, td_ok = r["res"]["td"]
    tdn, tdn_ok = r["res"]["tdn"]
    noise = r["res"]["noise"][0]
    assert not td_ok and not tdn_ok
    assert tdn > noise                            # before: tdn == noise, measured


# --------------------------------------------------------------------------- DSP4-7
def test_median_to_mean_at_one_average_is_exact():
    """At one record the Gamma(1) mean / median is exactly ln 2; Wilson–Hilferty read
    1.3 % low (hum) and 0.9 % low (multitone)."""
    assert ha._median_correction(1) == pytest.approx(1.0 / math.log(2.0), rel=1e-12)
    assert ia.median_to_mean(1) == pytest.approx(math.log(2.0), rel=1e-12)
    # more averages: hum now uses the exact Gamma median too (review DSP6-5); the
    # multitone approximation keeps its series
    assert ha._median_correction(4) == pytest.approx(1 / ta.gamma_median(4), rel=1e-12)
    assert ha._median_correction(2) == pytest.approx(1 / ta.gamma_median(2), rel=1e-12)
    assert ia.median_to_mean(4) == pytest.approx(1 - 1 / 12 + 0.02 / 16)


# --------------------------------------------------------------------------- FHI4-1
def test_multitone_plan_is_3_sum_free():
    """The old log-spaced counts were only odd: 9 = 3·3, 11 = 2·3+5, 21 = 3·7 landed
    third-order products on tone bins, where they were taken for linear tones."""
    counts = ia.multitone_plan(FA, NB)
    assert len(counts) == 27
    assert counts == sorted(set(counts))
    assert all(c % 2 == 1 for c in counts)
    step = FA / NB
    assert counts[0] * step >= 20 and counts[-1] * step <= 20000
    tones = set(counts)
    for a in counts:
        assert 3 * a not in tones
        for b in counts:
            for c in counts:
                if c in (a, b):             # a+b−b = a and a+b−a = b are identities
                    continue
                assert a + b - c not in tones


def test_pure_cubic_distortion_is_measured_on_the_grid():
    """A pure cubic's products must be measured, not absorbed by the tone bins. The
    reference is the distortion power on every product grid point, computed from the
    cubic alone; the old plan's difference products landed on tones and were lost."""
    counts = ia.multitone_plan(FA, NB)
    x, amp, _ = ia.multitone_buffer(counts, NB)
    k3, noise = 0.01, 50e-6
    r = _multitone_spectrum(0.0, k3, noise, 4, seed=1)
    td, ok = r["res"]["td"]
    assert ok
    idx = ((np.arange(N) / FS) * FA).astype(np.int64) % NB
    d = np.fft.rfft(k3 * x[idx] ** 3) / N * 2
    f = np.fft.rfftfreq(N, 1.0 / FS)
    g = np.arange(len(d)) // 16
    on_grid = np.arange(len(d)) % 16 == 0
    band = (f >= 20) & (f <= 20000)
    product = on_grid & ~np.isin(g, counts) & band
    ref = math.sqrt(np.sum(np.abs(d[product]) ** 2) / 2
                    / (len(counts) * amp ** 2 / 2))
    assert td == pytest.approx(ref, rel=0.05)


def test_multitone_buffer_still_plays_equal_tones():
    counts = ia.multitone_plan(FA, NB)
    x, amp, crest = ia.multitone_buffer(counts, NB)
    assert np.max(np.abs(x)) == pytest.approx(1.0)
    assert 2.5 < crest < 3.5
    a = np.abs(np.fft.rfft(x)) * 2 / NB
    assert np.allclose(a[counts], amp)
    assert np.sum(a ** 2) == pytest.approx(len(counts) * amp ** 2)
