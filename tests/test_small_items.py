"""Small items after F0/F5: FFT significance test at its design rate, Distortion coherent
frequency at K = 10 between 500 Hz and 2 kHz, short auto-range records at low frequencies."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import thd_analysis as ta                                            # noqa: E402
from diana import runner as R                                        # noqa: E402
from diana.scope import FakeScope as _FakeScope                      # noqa: E402


class FakeScope(_FakeScope):
    """No simulated capture time; records the length of every capture."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.lengths = []

    def start(self):
        self._pending = True
        self._t_ready = 0.0
        self.lengths.append(self.cur["N"])


def test_gamma_median_exact():
    assert abs(ta.gamma_median(1) - math.log(2)) < 1e-12
    rng = np.random.default_rng(3)
    for k in (2, 4, 16):
        m = np.median(rng.gamma(k, 1 / k, 400_000))
        assert abs(ta.gamma_median(k) - m) < 0.003


def test_lobe_quantile_matches_windowed_noise():
    """The 0.135 % point of a 17-bin lobe of Blackman-Harris noise, one record and four
    averaged: about 0.135 % of real lobes exceed it (a Gamma by moments let ~0.3 % through)."""
    rng = np.random.default_rng(4)
    n, bins, p = 8192, 17, 0.00135
    centres = np.arange(300, n // 2 - 300, 20)
    for n_avg, records in ((1, 200), (4, 400)):
        x = []
        for _ in range(records // n_avg):
            pb = ta.power_spectrum(rng.normal(0, 1, (n_avg, n)), "bh7")[0]
            dens = pb[100:-100].mean()
            x += [pb[c - 8:c + 9].sum() / (dens * bins) for c in centres]
        q = ta.lobe_quantile("bh7", n, bins, n_avg, 0.0, p)
        over = int(np.sum(np.array(x) > q))
        expect = p * len(x)                       # 26 (n_avg 1) and 13 (n_avg 4)
        assert expect / 2.5 < over < expect * 2.5, (n_avg, over, expect)


def test_false_harmonics_near_design_rate():
    """P_FALSE = 0.135 %: was 1.8 % (Gaussian test), then 0.33 % (Gamma by moments)."""
    rng = np.random.default_rng(11)
    fs, n = 97656.25, 8192
    t = np.arange(n) / fs
    flagged = total = 0
    for _ in range(500):
        x = np.sin(2 * np.pi * 997 * t + rng.uniform(0, 6.3)) + rng.normal(0, 1e-4, n)
        for h in ta.analyze(x, fs, 997, n_harmonics=10).harmonics:
            if h.available:
                total += 1
                flagged += not h.upper_limit
    assert flagged / total < 0.004            # 4500 lobes: expected 6, limit 18


def test_coherent_frequency_at_k10_mid_band():
    """K = 10 at 500 Hz ... 2 kHz fell back to path B: no odd M on the generator grid at the
    chosen rate. Now the rate may double (up to 4 x) to find one."""
    for f in (500, 1000, 2000):
        run = R.Runner(FakeScope(seed=1))
        run.progress = lambda m: None
        c = run.begin(R.AnaSettings(K=10, gen_freq=f, auto_range=False))
        assert c["M"] is not None and c["M"] % 2 == 1
        assert abs(c["gf"] / f - 1) < 0.005
        assert abs(c["M"] * c["fs"] / c["N"] - c["gf"]) < 1e-6 * f


def test_autorange_uses_short_records_at_low_frequency():
    """At 1 Hz a main record lasts 10.7 s and auto range took 2-4 of them."""
    for f in (1, 5, 1000):
        sco = FakeScope(seed=2)
        run = R.Runner(sco)
        run.progress = lambda m: None
        c = run.begin(R.AnaSettings(K=5, gen_freq=f, gen_amp=0.3))
        assert c["N"] == R.AnaSettings().N and c["ranges"][0] < 8
        assert sco.lengths                        # only auto-range captures so far
        for n in sco.lengths:
            if c["N"] / c["fs"] > 1.0:            # long main record: a short one
                assert n < c["N"] and n * f / c["fs"] >= 2.5
            else:
                assert n == c["N"]
