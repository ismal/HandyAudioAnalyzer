"""Review 2026-12, LOW 6-8 and cosmetic fixes: gain step near Nyquist, gain steps at a few Hz,
simulator frequency grid and coherent-frequency bound, clip / H1-failure messages, CSV."""
import math
import os

import numpy as np

from diana import config, engine as E, runner as R
from diana.scope import FakeScope as _FakeScope, HwSettings, coherent_candidates


class FakeScope(_FakeScope):
    """No simulated capture time; counts captures; optional forced clipping of CH2:
    clip(gen_freq, gen_amp) -> True clips that capture."""
    def __init__(self, *a, clip=None, **kw):
        super().__init__(*a, **kw)
        self.caps = 0
        self.clip = clip

    def start(self):
        self._pending = True
        self._t_ready = 0.0
        self.caps += 1

    def fetch(self, stop_flag=lambda: False):
        fr = super().fetch(stop_flag)
        if self.clip and self.cur["on"] and self.clip(self.cur["gf"], self.cur["amp"]):
            fr.codes[1][0] = fr.clip_hi
        return fr


def _begin(sc, **kw):
    run = R.Runner(sc)
    msgs = []
    run.progress = msgs.append
    run.begin(R.AnaSettings(reference=True, channel=1, **kw))
    return run, msgs


def _true_rel(sc, run):
    """Simulated G(k f0) / G(f0) at the frequencies the steps really played."""
    f0 = run.cur["gf"]
    g = np.array([sc.response(sc._grid(k * f0)) for k in range(1, len(run.gains) + 1)])
    return g / g[0]


# --------------------------------------------------------------------------- #
# LOW 6: top harmonic close to Nyquist
# --------------------------------------------------------------------------- #
def test_gain_step_near_nyquist():
    """Manual 48.8 kSa/s, 1016 Hz, K = 24: H24 lies 24 Hz below Nyquist, half a bin of the
    1024-point step record; its mirror image leaked into the estimate (57 % off with a 30 kHz
    low-pass device). The step record is now long enough to keep the tone actually played
    (on the generator's grid) 2 bins below Nyquist."""
    fs = 48828.125
    sc = FakeScope(device=dict(G=1.0, lp_hz=30e3), seed=6)
    run, _ = _begin(sc, auto_rate=False, fs=fs, gen_freq=1016.0, K=24, N=16384)
    f0 = run.cur["gf"]
    assert run.gain_info["K"] == 24 and run.gain_info["n_measured"] == 24
    f24 = sc._grid(24 * f0)
    N24 = R.Runner._step_N(f24, fs, 16384)
    assert N24 >= 4096 and E.kmax(E.TWO_PI * f24 / fs, N24) >= 1
    assert R.Runner._step_N(2 * f0, fs, 16384) == config.GAIN_STEP_MIN_N     # others unchanged
    err = np.abs(run.gains / _true_rel(sc, run) - 1)
    assert err[23] < 1e-3, err[-3:]
    print(f"\n[LOW 6] H24 of {f0:.1f} Hz at {fs:g} Sa/s: step N {N24}, gain error {err[23]:.1e}")


def test_gain_step_at_nyquist_is_not_measured():
    """A tone the main length can't keep 2 bins below Nyquist is left unmeasured (flat model)."""
    sc = FakeScope(device=dict(G=1.0), seed=6)
    run, _ = _begin(sc, auto_rate=False, fs=48828.125, gen_freq=1000.0, K=5, N=4096)
    cur = sc.configure(HwSettings(fs=48828.125, N=4096, gen_freq=24400.0, gen_amp=0.25,
                                  coherent=False))
    assert run._gain_step(cur, 0, 1) == (None, "nyquist")


# --------------------------------------------------------------------------- #
# LOW 7: gain steps at a few Hz
# --------------------------------------------------------------------------- #
def _step_caps(sc, **kw):
    run = R.Runner(sc)
    msgs = []
    run.progress = msgs.append
    s = R.AnaSettings(reference=True, channel=1, auto_range=False, **kw)
    run.s, run.hw = s, run.hw_settings(s)
    run.cur = sc.configure(run.hw)
    c0 = sc.caps
    run.measure_gains()
    return run, sc.caps - c0, msgs


def test_gain_steps_low_frequency_one_capture_each():
    """1 Hz, K = 5 (auto rate 1.5 kSa/s): every step record lasts 2.7-10.7 s; one capture per
    step when its two halves agree (was 2: 48 s of records, now 24 s)."""
    sc = FakeScope(device=dict(G=1.0, hp_hz=0.3), seed=7)
    run, caps, msgs = _step_caps(sc, gen_freq=1.0, K=5, N=16384)
    assert caps == 5, caps
    assert np.max(np.abs(run.gains - _true_rel(sc, run))) < 1e-3
    assert "s left" in msgs[0]
    # at 1 kHz the steps are short: still at least two captures each
    sc = FakeScope(device=dict(G=1.0, hp_hz=20.0), seed=7)
    run, caps, msgs = _step_caps(sc, gen_freq=1000.0, K=5, N=16384)
    assert caps == 5 * config.GAIN_STEP_CAPTURES and "s left" not in msgs[0]


class _Settling(FakeScope):
    """The first capture after each step has CH2 still settling (1 % amplitude ramp)."""
    def configure(self, s):
        self._fresh = True
        return super().configure(s)

    def fetch(self, stop_flag=lambda: False):
        fr = super().fetch(stop_flag)
        if self._fresh:
            self._fresh = False
            v = fr.volts[1] * (1 + 0.01 * np.linspace(1, 0, fr.N))
            fr.codes[1] = np.round(v / fr.lsb[1]).astype(np.int64)
            fr.volts[1] = fr.codes[1] * fr.lsb[1]
        return fr


def test_gain_steps_low_frequency_settling_takes_more_captures():
    sc = _Settling(device=dict(G=1.0, hp_hz=0.3), seed=8)
    run, caps, _ = _step_caps(sc, gen_freq=1.0, K=5, N=16384)
    assert caps >= 5 * 3, caps                  # disturbed first one + two that agree
    assert np.max(np.abs(run.gains - _true_rel(sc, run))) < 1e-3


# --------------------------------------------------------------------------- #
# LOW 8: simulator grid and coherent frequency bound
# --------------------------------------------------------------------------- #
def test_fake_grid_finer_below_1k():
    sc = FakeScope()
    assert abs(sc._grid(1000.0) - 1000.166) < 1e-3                   # as the HS3
    assert abs(sc._grid(100.0) - 100.0) < 0.05 and abs(sc._grid(1.0) - 1.0) < 1e-3
    assert abs(sc._grid(1.7) - 1.7) < 1e-3


def test_coherent_frequency_is_near_the_request():
    fs, N = 48828.125, 16384
    rng = np.random.default_rng(0)
    for f in np.concatenate([[1.0, 20.0, 997.0, 1060.7, 123.4], rng.uniform(15, 20e3, 200)]):
        cand = coherent_candidates(f, fs, N)
        x = f * N / fs
        assert all(abs(M - x) <= max(1.0, config.COHERENT_MAX_REL * x) for M in cand), f
        assert [abs(M - x) for M in cand] == sorted(abs(M - x) for M in cand)
        c = FakeScope().configure(HwSettings(fs=fs, N=N, gen_freq=f))
        assert abs(c["gf"] - f) <= max(fs / N, config.COHERENT_MAX_REL * f) + 1e-9, (f, c["gf"])
    assert coherent_candidates(1.0, fs, N) == []        # 0.34 periods: was M = 5 (14.9 Hz)
    c = FakeScope().configure(HwSettings(fs=fs, N=N, gen_freq=1.0))
    assert c["M"] is None and abs(c["gf"] - 1.0) < 1e-3
    c = FakeScope().configure(HwSettings(fs=fs, N=N, gen_freq=20.0))
    assert c["M"] == 7 and abs(c["gf"] - 20.0) < fs / N          # 20.86 Hz on the old grid


# --------------------------------------------------------------------------- #
# cosmetic: clip messages, H1 failure, CSV
# --------------------------------------------------------------------------- #
def _hints(run):
    return run._gain_hints(True)


def test_clip_messages():
    f = 250.0

    def always(gf, amp):                     # H3: clips at every step level
        return abs(gf - 3 * f) < 2 and amp < 1.0

    sc = FakeScope(device=dict(G=1.0), seed=9, clip=always)
    run, _ = _begin(sc, gen_freq=f, K=5, N=8192)
    gi = run.gain_info
    assert gi["clipped"] == 1 and gi["level_cut"] == 0 and gi["n_measured"] == 4
    h = " | ".join(_hints(run))
    assert "lower level" not in h and "even at a quarter" in h, h

    def full_level(gf, amp):                 # H3: clips only at the full step level
        return abs(gf - 3 * f) < 2 and 0.2 < amp < 1.0

    sc = FakeScope(device=dict(G=1.0), seed=9, clip=full_level)
    run, _ = _begin(sc, gen_freq=f, K=5, N=8192)
    gi = run.gain_info
    assert gi["clipped"] == 0 and gi["level_cut"] == 1 and gi["n_measured"] == 5
    h = " | ".join(_hints(run))
    assert "lower level" in h and "even at a quarter" not in h, h


def test_h1_failure_stops_the_gain_steps():
    f = 250.0
    sc = FakeScope(device=dict(G=1.0), seed=10,
                   clip=lambda gf, amp: abs(gf - f) < 2 and amp < 1.0)
    run, msgs = _begin(sc, gen_freq=f, K=9, N=8192)
    assert len(msgs) == 1 and "H1" in msgs[0]            # H2..H9 not stepped
    assert run.gains is None and not run.gain_info["ok"]
    assert "clipped" in run.gain_info["msg"] and "flat-gain" in run.gain_info["msg"]
    assert run.cur["gf"] and run.hw.gen_freq == f         # back on the main settings


def test_csv_reference_k1_noise_blank(tmp_path):
    sc = FakeScope(device=dict(G=1.0), seed=11)
    run, _ = _begin(sc, gen_freq=1000.0, K=5, N=4096)
    while run.acc.n < 4:
        sc.start()
        run.process(sc.fetch())
    p = os.path.join(tmp_path, "ref.csv")
    R.export_csv(run.results(), p)
    lines = open(p, encoding="utf-8").read().splitlines()
    i = next(j for j, ln in enumerate(lines) if ln.startswith("harmonic,"))
    assert lines[i].split(",")[3] == "noise_dB"
    row1, row2 = lines[i + 1].split(","), lines[i + 2].split(",")
    assert row1[0] == "1" and row1[3] == "", row1               # was -200.00
    assert row2[0] == "2" and row2[3] != "" and not math.isnan(float(row2[3]))
