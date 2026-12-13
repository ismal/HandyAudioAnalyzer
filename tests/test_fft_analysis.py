"""FFT tab analysis (thd_analysis.py): review items B2, B3, B4, B15.

Synthetic signals with known harmonics, sidebands and noise; no Qt, no instrument.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import thd_analysis as ta  # noqa: E402

FS = 97656.25            # HS3 16 bit: 195.3125 kSa/s / 2
N = 65536


def caps(f0, n_avg=4, fs=FS, n=N, seed=0, **kw):
    rng = np.random.default_rng(seed)
    return [ta.synth("sine", f0, 1.0, fs, n, phase=rng.uniform(0, 2 * np.pi), rng=rng, **kw)
            for _ in range(n_avg)]


def db(r):
    return 20 * math.log10(r)


# ---------------------------------------------------------------- B2: record / bin width
def test_choose_record_keeps_bins_narrow():
    # 8 k record at 97.7 kSa/s: 11.9 Hz bins -> doubled to 64 k (1.49 Hz)
    n = ta.choose_record(FS, 8192, 131072)
    assert n == 65536 and FS / n <= ta.DF_TARGET
    # never shorter than asked for, never longer than the instrument allows
    assert ta.choose_record(1000.0, 65536, 131072) == 65536
    assert ta.choose_record(3.125e6 / 4, 8192, 131072) == 131072
    # at 781 kSa/s even 128 k points give 6 Hz bins: the BH7 lobe is then +/- 48 Hz (warn)
    assert ta.lobe_hz("bh7", 3.125e6 / 4 / 131072) > ta.LOBE_WARN_HZ
    assert ta.lobe_hz("bh7", FS / 65536) < 16


def am_sidebands(f0, fs, n, rel, fm=50.0, seed=0):
    """Sine with sidebands at f0 +/- fm, each `rel` of the carrier (amplitude)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    ph = rng.uniform(0, 2 * np.pi)
    w = 2 * np.pi * f0 * t + ph
    return (np.sin(w) + rel * np.sin(w + 2 * np.pi * fm * t)
            + rel * np.sin(w - 2 * np.pi * fm * t) + rng.normal(0, 1e-6, n))


def test_sidebands_seen_with_narrow_bins():
    # -40 dBc sidebands at +/- 50 Hz: THD+N should be about sqrt(2) % (both sidebands)
    rel = 0.01
    expect = 100 * math.sqrt(2) * rel
    n_short = 8192
    n_auto = ta.choose_record(FS, n_short, 131072)
    short = ta.analyze([am_sidebands(997, FS, n_short, rel, seed=s) for s in range(2)], FS,
                       f0_hint=997, f_low=20)
    auto = ta.analyze([am_sidebands(997, FS, n_auto, rel, seed=s) for s in range(2)], FS,
                      f0_hint=997, f_low=20)
    assert short.lobe_hz > ta.LOBE_WARN_HZ          # swallowed: the tab warns
    assert short.thdn_pct < 0.2 * expect
    assert auto.lobe_hz < ta.LOBE_WARN_HZ
    assert abs(auto.thdn_pct / expect - 1) < 0.02


# ---------------------------------------------------------------- B3: lobe at the band edge
def test_harmonic_at_band_edge_counts_whole():
    h = {k: 0.3 for k in range(2, 11)}
    for f0, top in ((2000.0, 10), (4000.0, 5), (5000.0, 4), (10000.0, 2)):
        r = ta.analyze(caps(f0, 2, harmonics_pct=h, noise_rms=1e-6), FS, f0_hint=f0,
                       bandwidth=20000, f_low=20)
        expect = 0.3 * math.sqrt(top - 1)
        assert max(r.harmonics_in_thd) == top
        assert abs(r.thd_pct / expect - 1) < 1e-3, (f0, r.thd_pct, expect)
        assert abs(r.thdn_pct / expect - 1) < 1e-3, (f0, r.thdn_pct, expect)


def test_harmonic_above_band_edge_counts_nowhere():
    # bandwidth just below H10 of 2 kHz: H10's lobe straddles the edge, but its centre
    # is above it, so it is neither in THD nor (partly) in THD+N
    h = {k: 0.3 for k in range(2, 11)}
    r = ta.analyze(caps(2000.0, 2, harmonics_pct=h, noise_rms=1e-6), FS, f0_hint=2000,
                   bandwidth=19995, f_low=20)
    expect = 0.3 * math.sqrt(8)                          # H2..H9
    assert r.harmonics_in_thd == list(range(2, 10))
    assert abs(r.thd_pct / expect - 1) < 1e-3
    assert abs(r.thdn_pct / expect - 1) < 1e-3
    h10 = [x for x in r.harmonics if x.order == 10][0]
    assert not h10.available and h10.note == "above bandwidth"


# ---------------------------------------------------------------- B4: window leakage
def test_bh7_reaches_theory_other_windows_flagged():
    noise = 30e-6
    snr_theory = db((1 / math.sqrt(2)) / (noise * math.sqrt((20000 - 20) / (FS / 2))))
    out = {}
    for win in ("bh7", "bh4", "hann"):
        out[win] = ta.analyze(caps(997, 4, noise_rms=noise, seed=3), FS, f0_hint=997,
                              window=win, bandwidth=20000, f_low=20)
    assert abs(out["bh7"].snr_db - snr_theory) < 0.5
    assert not out["bh7"].window_limited
    assert out["bh7"].window_leak_db < -150
    for win in ("bh4", "hann"):
        r = out[win]
        assert r.thdn_window_limited and r.snr_window_limited, win
        assert r.snr_db <= snr_theory + 0.5           # a lower limit for SNR
    assert out["hann"].window_leak_db > -70


def test_hann_fine_when_noise_dominates():
    # a noisy signal (SNR ~ 37 dB): Hann's leakage (~ -55 dB) does not matter
    noise = 10e-3
    r = ta.analyze(caps(997, 4, noise_rms=noise, seed=4), FS, f0_hint=997, window="hann",
                   bandwidth=20000, f_low=20)
    snr_theory = db((1 / math.sqrt(2)) / (noise * math.sqrt((20000 - 20) / (FS / 2))))
    assert not r.window_limited
    assert abs(r.snr_db - snr_theory) < 0.5


# ---------------------------------------------------------------- B15: noise correction
def lobe_noise_vrms(noise_rms, window="bh7", n=N):
    """Expected noise (V rms) in one harmonic lobe of white noise."""
    lobe_bins = 2 * (ta.lobe_halfwidth(window) + 1) + 1
    return math.sqrt(noise_rms ** 2 * 2 / n * lobe_bins)


def test_harmonic_near_noise_is_noise_corrected():
    noise = 100e-6
    e = lobe_noise_vrms(noise)                      # ~2.3 uV
    h3 = 1.5 * e                                    # harmonic 1.5x the lobe noise (rms)
    pct = 100 * h3 * math.sqrt(2)                   # synth: % of the 1 V peak fundamental
    errs_c, errs_raw = [], []
    for seed in range(8):
        r = ta.analyze(caps(997, 16, harmonics_pct={3: pct}, noise_rms=noise, seed=seed), FS,
                       f0_hint=997, n_harmonics=3, f_low=20)
        h = [x for x in r.harmonics if x.order == 3][0]
        assert not h.upper_limit
        errs_c.append(db(h.vrms / h3))
        errs_raw.append(db(h.vrms_raw / h3))
    assert abs(np.mean(errs_c)) < 0.6, errs_c       # unbiased (scatter ~0.6 dB each)
    assert np.mean(errs_raw) > 1.0, errs_raw          # uncorrected reads ~1.6 dB high


def test_harmonic_below_noise_is_an_upper_limit():
    noise = 100e-6
    e = lobe_noise_vrms(noise)
    h2 = e / 3                                      # ~ -10 dB below the lobe noise
    r = ta.analyze(caps(997, 4, harmonics_pct={2: 100 * h2 * math.sqrt(2)}, noise_rms=noise,
                        seed=7), FS, f0_hint=997, n_harmonics=2, f_low=20)
    h = r.harmonics[0]
    assert h.upper_limit and h.near_noise
    assert h.vrms >= h2                             # a true upper limit
    assert r.thd_upper_limit


def test_clean_harmonics_unchanged():
    # well above the noise: the correction is negligible and THD matches theory
    r = ta.analyze(caps(997, 4, harmonics_pct=[1, 0.5], noise_rms=50e-6), FS, f0_hint=997,
                   f_low=20)
    assert not r.thd_upper_limit
    assert abs(r.thd_pct - math.sqrt(1 + 0.25)) < 1e-3
    assert all(not h.upper_limit for h in r.harmonics[:2])


def test_harmonics_label_and_summary():
    r = ta.analyze(caps(5000.0, 2, harmonics_pct=[0.3] * 9, noise_rms=1e-6), FS,
                   f0_hint=5000, bandwidth=20000, f_low=20, n_harmonics=10)
    assert r.harmonics_label == "H2–H4 of H10"
    rows = {name: val for name, val, unit in r.summary()}
    assert rows["Harmonics in THD"] == "H2–H4 of H10"
    assert rows["Harmonics requested"] == 10
    r2 = ta.analyze(caps(997, 2, harmonics_pct=[1, 0.5]), FS, f0_hint=997, n_harmonics=5)
    assert r2.harmonics_label == "H2–H5"


def test_square_wave_still_matches_theory():
    # regression: ideal THD of a square wave over H2..H10 = 42.88 %
    rng = np.random.default_rng(0)
    x = [ta.synth("square", 997, 1.0, FS, N, phase=rng.uniform(0, 6), rng=rng) for _ in range(2)]
    r = ta.analyze(x, FS, f0_hint=997, n_harmonics=10)
    assert abs(r.thd_pct - 42.88) < 0.05
