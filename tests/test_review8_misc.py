"""Residual notes from the seventh-review verification pass:

- Distortion timing (AMP7-4 follow-up): a settings change arriving during the last
  configure in begin() is applied before the first capture, and a continuously changing
  GUI cannot hold begin() in an unbounded restart loop.
- waveform_clipped (HIS7-8 follow-up): detect the flat top of hard clipping (including a
  mild 5 % clip) without flagging smooth tanh compression.
- thd_analysis mains/sideband upper limits (DSP7-7 follow-up): an undetected line reports
  the detection threshold sqrt((q - 1) e), without double-counting a positive excess.

Synthetic signals and fake scopes only: nothing here opens the HS3.
"""
import math
import os
import sys
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                             # noqa: E402
import pytest                                                  # noqa: E402

import step_analysis as sa                                     # noqa: E402
import thd_analysis as ta                                      # noqa: E402


# --------------------------------------------------------------------------- helpers
def _quick_cls():
    """FakeScope without simulated capture time and with a configure log."""
    from diana.scope import FakeScope

    class Quick(FakeScope):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.log = []

        def configure(self, s):
            out = super().configure(s)
            self.log.append(s)
            return out

        def start(self):
            self._pending = True
            self._t_ready = 0.0

    return Quick


def _quick(**kw):
    return _quick_cls()(**kw)


# --------------------------------------------------------------------------- AMP7-4
def test_amp7_4_distortion_pending_during_final_configure_is_applied_before_first_capture():
    """Auto range off and no gain steps: a settings change during the final configure
    used to be taken only after the first capture (one record at the old amplitude)."""
    from diana import runner as R

    sc = _quick(seed=1)
    run = R.Runner(sc)
    s0 = R.AnaSettings(auto_range=False, gen_freq=1000.0, gen_amp=1.0, K=5, N=4096)
    s1 = replace(s0, gen_freq=2000.0, gen_amp=0.05)
    pending = {"s": None}

    def take():
        s = pending["s"]
        pending["s"] = None
        return s

    run.get_pending = take
    orig = sc.configure
    n = {"i": 0}

    def configure(hw):
        out = orig(hw)
        n["i"] += 1
        if n["i"] == 1:
            pending["s"] = s1
        return out

    sc.configure = configure
    cur = run.begin(s0)
    assert len(sc.log) >= 2
    assert sc.log[0].gen_amp == pytest.approx(1.0)
    assert all(c.gen_amp <= 0.05 + 1e-9 for c in sc.log[1:]), [c.gen_amp for c in sc.log]
    assert run.s == s1
    assert run.hw.gen_amp == pytest.approx(0.05) and run.hw.gen_freq == pytest.approx(2000.0)
    assert cur["key"] == run.hw.key()
    # the very first capture is taken with the new settings
    sc.start()
    fr = sc.fetch()
    assert fr.key == run.cur["key"] and fr.key != sc.log[0].key()


def test_amp7_4_distortion_worker_first_capture_uses_pending_change():
    """End to end through DianaWorker: the first fetched frame is at the new amplitude."""
    from diana import distortion_tab as dt
    from diana import runner as R

    made, holder = [], {}

    class Rec(_quick_cls()):
        def configure(self, s):
            out = super().configure(s)
            holder["n"] = holder.get("n", 0) + 1
            if holder["n"] == 1:
                holder["worker"].set_settings(replace(s0, gen_amp=0.05))
            return out

        def fetch(self, stop_flag=lambda: False):
            self.fetched.append(dict(self.cur))
            return super().fetch(stop_flag)

    def make_scope(device=None, **kw):
        sc = Rec(device=device, seed=1)
        sc.fetched = []
        made.append(sc)
        return sc

    orig_fake = dt.FakeScope
    dt.FakeScope = make_scope
    try:
        s0 = R.AnaSettings(auto_range=False, gen_freq=1000.0, gen_amp=1.0, K=3,
                           N=4096, captures=1)
        worker = dt.DianaWorker(s0, True)
        holder["worker"] = worker
        updates, fails = [], []
        worker.update.connect(updates.append)
        worker.failed.connect(fails.append)
        worker.run()
    finally:
        dt.FakeScope = orig_fake
    assert not fails, fails
    assert len(made) == 1
    sc = made[0]
    assert sc.log[0].gen_amp == pytest.approx(1.0)
    assert all(c.gen_amp <= 0.05 + 1e-9 for c in sc.log[1:])
    assert sc.fetched and all(f["amp"] <= 0.05 + 1e-9 for f in sc.fetched)
    assert updates and updates[-1]["settings"].gen_amp == pytest.approx(0.05)


def test_begin_restart_loop_is_bounded_when_settings_never_settle():
    """get_pending returning a new setting on every call must not hang begin()."""
    from diana import runner as R

    sc = _quick(seed=1)
    run = R.Runner(sc)
    s0 = R.AnaSettings(auto_range=False, N=4096)
    calls = {"n": 0}

    def take():
        calls["n"] += 1
        return replace(s0, band=float(calls["n"]))

    run.get_pending = take
    run.begin(s0)
    assert 0 < calls["n"] <= R.MAX_SETUP_RESTARTS
    assert run._poll_enabled                       # restored for the next begin()


# --------------------------------------------------------------------------- HIS7-8
def test_his7_8_waveform_clipped_hard_plateaus_vs_smooth_compression():
    fs, n = 10e6, 131072
    t = np.arange(n) / fs + 0.37
    rng = np.random.default_rng(1)
    sin = np.sin(2 * np.pi * 500.0 * t)
    noise = lambda: rng.normal(0, 0.3e-3, n)
    clean = 5 * sin + noise()
    assert sa.waveform_clipped(clean) is False
    harm = clean + 0.1 * np.sin(4 * np.pi * 500.0 * t) + 0.06 * np.sin(6 * np.pi * 500.0 * t)
    assert sa.waveform_clipped(harm) is False

    # hard clipping at several levels, including a mild 5 % clip and with noise/12-bit
    # quantisation; no crest/kurtosis threshold flags the mild cases
    for c in (0.99, 0.97, 0.95, 0.9, 0.8, 0.6, 0.4):
        y = 5 * np.clip(sin, -c, c) / c
        assert sa.waveform_clipped(y) is True, c
        assert sa.waveform_clipped(y + noise()) is True, c

    # smooth compression is rounded, not flat-topped: drives 1.2, 1.5 and 2.0 stay usable
    for d in (1.2, 1.5, 2.0, 2.5, 3.0):
        y = 5 * np.tanh(d * sin) / np.tanh(d)
        assert sa.waveform_clipped(y) is False, d
        assert sa.waveform_clipped(y + noise()) is False, d

    # square wave (with a small high-frequency oscillation) is square-like
    sq = 5 * np.sign(sin) + 3e-4 * np.sin(2 * np.pi * 1e6 * t)
    assert sa.waveform_clipped(sq) is True

    # gated oscillation bursts riding on the tone's peaks do not look clipped, and
    # neither does a gated tone burst
    bursts = 5 * sin + 0.5 * np.sin(2 * np.pi * 1e6 * t) * (sin > 0.6)
    assert sa.waveform_clipped(bursts) is False
    gated = 5 * sin * (np.sin(2 * np.pi * 50.0 * t) > 0)
    assert sa.waveform_clipped(gated) is False

    # works on the list of records the step worker builds, and gives the clipped verdict
    recs = [(5 * np.clip(sin, -0.95, 0.95) / 0.95 + noise()).astype(np.float32)
            for _ in range(3)]
    assert sa.waveform_clipped(recs) is True
    assert sa.oscillation(recs, fs, 500.0, clipped=sa.waveform_clipped(recs))[
        "verdict"] == "clipped"

    # at the highest tone frequency the driven check uses (10 kHz at 10 MSa/s), light
    # smoothing still leaves a 5 % clipped top flat and tanh(2) smooth
    t10 = np.arange(n) / fs + 0.11
    s10 = np.sin(2 * np.pi * 10000.0 * t10)
    assert sa.waveform_clipped(5 * s10 + noise()) is False
    assert sa.waveform_clipped(5 * np.clip(s10, -0.95, 0.95) / 0.95 + noise()) is True
    assert sa.waveform_clipped(5 * np.tanh(2 * s10) / np.tanh(2) + noise()) is False


# --------------------------------------------------------------------------- DSP7-7
def test_dsp7_7_mains_upper_limit_is_the_threshold_not_excess_plus_threshold():
    """An undetected mains/sideband line reports sqrt((q - 1) e): a positive measured
    excess below the threshold no longer raises it (was sqrt(max(pc, 0) + thr))."""
    nb, L = 4096, 8
    quiet = np.ones(nb, bool)
    fund = np.zeros(nb, bool)
    spur = np.zeros(nb, bool)

    def line_at(k5_delta):
        pbin = np.ones(nb)
        c = 250                                  # 5 x 50 Hz
        pbin[c - L:c + L + 1] += k5_delta / (2 * L + 1)
        found, fm, lines = ta._mains_lines(
            pbin, 1.0, L, 1000.0, 1200.0, fund, spur, quiet,
            0.1, 0, 1.0, 1.0, 50.0, 8, 1, 2.0, 1)
        assert not found and math.isnan(fm)
        return {ln.k: ln for ln in lines if ln.kind == "hum" and ln.available}[5]

    # e = 17 bins of unit noise; the detection threshold excess is 14.63, so 2 and 14
    # are positive excesses below it. Both must give the same upper limit.
    zero, small, below = line_at(0), line_at(2), line_at(14)
    assert zero.upper_limit and small.upper_limit and below.upper_limit
    assert small.vrms == pytest.approx(zero.vrms, rel=1e-12)
    assert below.vrms == pytest.approx(zero.vrms, rel=1e-12)
    # the old hybrid would have raised both: sqrt(2 + thr) and sqrt(14 + thr)
    assert small.vrms ** 2 == pytest.approx(zero.vrms ** 2, rel=1e-12)
    assert below.vrms ** 2 < 14.0 + zero.vrms ** 2
    # just above the threshold the value is the measured excess sqrt(pc), continuous
    above = line_at(16)
    assert not above.upper_limit and above.vrms ** 2 == pytest.approx(16.0, rel=1e-9)
