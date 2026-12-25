"""Twenty-first review: Square & stability, XY transfer, overload recovery and headroom
(SQ21-1 … SQ21-8, OD21-2).

SQ21-1  the level asked for is met with output tubes biased cold (a crossover notch): the gain
        is read again on the way up; an amplifier that clips gets no more drive for it.
SQ21-2  a gain step at low frequencies is no tilt or overshoot, and the level is the peak.
SQ21-4  overload recovery at +12 and +20 dB works: the bursts begin at +6 dB.
SQ21-5  harmonics of the tone that do not fall off like distortion are mentioned.
SQ21-6  hum at the grid is no grid current.
SQ21-7  the list of square-wave frequencies has 90 Hz instead of 100 Hz.
OD21-2  dynamic headroom: a limit lowered during a record belongs to the next one.

Simulated devices only, no HS3. "Guard" cases passed before the change too.
"""
import math
import os
import re
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication                            # noqa: E402

import grid_block as gb                                               # noqa: E402
import headroom                                                       # noqa: E402
import step_analysis as sa                                            # noqa: E402
import step_tab                                                       # noqa: E402
import xy_tab                                                         # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(step_tab.time, "sleep", lambda s: None)


def _cfg(**k):
    d = dict(run=1, mode=0, freq=1000.0, osc_freq=1000.0, rec_freq=1000.0, level=2.0, power=1.0,
             burst_ms=50, overdrive=6, averages=1, repeat=False, load_note="8", channels=[0],
             load=8.0, max_power=15.0, gen_limit=12.0, simulate=True, grid=False,
             probes=(1.0, 1.0), motorboat=False)
    d.update(k)
    return SimpleNamespace(**d)


def _run(worker):
    res, fail, st = [], [], []
    worker.result.connect(res.append)
    worker.failed.connect(fail.append)
    worker.status.connect(st.append)
    worker.run()
    return res, fail, st


class _Cold(step_tab.SimStep):
    """Gain 20, clipping at TOP; within ±1 V of zero the gain is 1 − K of that."""
    K, TOP = 0.5, 40.0

    def _channel(self, ch, fs, n, t0):
        t = t0 + np.arange(n) / fs
        if self.kind == "Square":
            x = np.where((t * self.f) % 1 < 0.5, 1.0, -1.0)
        elif self.kind == "Sine":
            x = np.sin(2 * np.pi * self.f * t)
        elif self.kind == "arb":
            x = self.buf[(t * self.fa).astype(np.int64) % len(self.buf)]
        else:
            return np.zeros(n)
        v = 20 * self.amp * x
        v = v - self.K * np.tanh(v)
        y = self.TOP * np.tanh(v / self.TOP)
        type(self).last = float(np.max(np.abs(y)))
        type(self).most = max(getattr(type(self), "most", 0.0), type(self).last)
        return y


# --------------------------------------------------------------------------- #
# SQ21-1
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("k", [0.0, 0.5, 0.7])
def test_sq21_1_the_level_is_met_with_a_crossover_notch(monkeypatch, mode, k):
    """4 V pk asked for: 5.7 … 11 V before (k 0 is the guard)."""
    monkeypatch.setattr(_Cold, "K", k)
    monkeypatch.setattr(_Cold, "most", 0.0, raising=False)
    monkeypatch.setattr(step_tab, "SimStep", _Cold)
    res, fail, _ = _run(step_tab.StepWorker(_cfg(mode=mode, level=4.0)))
    assert res and not fail, fail
    assert _Cold.last == pytest.approx(4.0, rel=0.05)
    assert _Cold.most < 4.0 * 1.15                    # nor on the way


@pytest.mark.parametrize("power, limit", [(1.0, 15.0), (4.0, 15.0), (1.0, 1.0)])
def test_sq21_1_the_xy_power_is_met(monkeypatch, power, limit):
    """1 W asked for gave 2 … 3 W, also with Max. output power at 1 W."""
    class Sim(xy_tab.SimXY):
        XY = [dict(gain=20.0, k=0.5, w=1.0, vpos=40.0, vneg=40.0, tau=8e-6)] * 2
    monkeypatch.setattr(xy_tab, "SimXY", Sim)
    res, fail, _ = _run(xy_tab.XYWorker(_cfg(mode=1, power=power, max_power=limit,
                                             channels=[0, 1])))
    assert res and not fail, fail
    y = res[0]["chans"][1]["t"]["y"]
    assert np.mean((y - np.mean(y)) ** 2) / 8 == pytest.approx(power, rel=0.08)


def test_sq21_1_a_clipping_amplifier_gets_no_more_drive():
    """The gain falls with the level: the largest one counts."""
    w = step_tab.StepWorker(_cfg())
    drives = []
    w._set_amp = lambda dev, a: drives.append(a)
    w._settle = lambda *a: None
    gain = w._climb(None, 20.0, 0.05, 0, lambda: 10.0,
                    lambda: (min(20 * drives[-1], 5.0), drives[-1]))
    assert gain == 20.0 and max(drives) == pytest.approx(0.5)
    # the generator limit holds on the way, too
    w.cfg.gen_limit = 0.2
    drives.clear()
    w._climb(None, 20.0, 0.05, 0, lambda: 10.0, lambda: (20 * drives[-1], drives[-1]))
    assert max(drives) == pytest.approx(0.2)


# --------------------------------------------------------------------------- #
# SQ21-2
# --------------------------------------------------------------------------- #
def _shelf(f, fa, g, n=20000):
    """A ±1 square wave through a shelf, 1 at high frequencies and g below about fa, and an
    output transformer's 3 Hz and 30 kHz."""
    t = np.arange(n) / n
    y = np.where(((t - 0.1) % 1) < 0.5, 1.0, -1.0)
    s = 2j * np.pi * np.fft.rfftfreq(n, 1 / (n * f))
    w = 2 * np.pi * fa
    return np.fft.irfft(np.fft.rfft(y) * (s + g * w) / (s + w)
                        * s / (s + 6 * np.pi) / (1 + s / (2 * np.pi * 30e3)), n)


@pytest.mark.parametrize("f, fa, g", [(40.0, 250.0, 0.4), (40.0, 160.0, 0.6), (100.0, 400.0, 0.5)])
def test_sq21_2_a_gain_step_at_lf(f, fa, g):
    """The level read down to half the peak, with a tilt or an overshoot of nonsense."""
    y = _shelf(f, fa, g) + np.random.default_rng(1).normal(0, 1e-4, 20000)
    m = sa.square_metrics(y, 1 / f)
    assert m["slow"] and m["tilt"] is None and math.isnan(m["overshoot"]) and m["rise"] is None
    assert m["edge_pp"] == pytest.approx(np.ptp(y), rel=0.03)


def test_sq21_2_guard_an_ordinary_tilt_is_measured():
    n = 20000
    t = (np.arange(n) / n - 0.1) % 1
    x = 2 * np.pi * 5.0 / 40.0                         # f_L 5 Hz at 40 Hz
    a = 2 / (1 + math.exp(-x / 2))
    y = np.where(t < 0.5, a * np.exp(-x * t), -a * np.exp(-x * (t - 0.5)))
    m = sa.square_metrics(y, 1 / 40.0)
    assert not m.get("slow") and m["tilt"] == pytest.approx(
        100 * a * (1 - math.exp(-x / 2)) / 2, abs=1.0)


def test_sq21_7_the_list_has_no_hum_frequency():
    tab = step_tab.StepTab()
    items = [tab.freq.itemText(i) for i in range(tab.freq.count())]
    assert "90" in items and "100" not in items


# --------------------------------------------------------------------------- #
# SQ21-4
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("od", [6, 12, 20])
def test_sq21_4_overdrive_with_an_amplifier_that_clips(monkeypatch, od):
    """+12 and +20 dB were always refused, by the power of the unclipped output."""
    monkeypatch.setattr(_Cold, "K", 0.0)
    monkeypatch.setattr(_Cold, "TOP", 11.0)
    monkeypatch.setattr(step_tab, "SimStep", _Cold)
    res, fail, st = _run(step_tab.StepWorker(_cfg(mode=2, max_power=7.5, overdrive=od,
                                                  averages=2)))
    assert res and not fail, fail
    assert res[-1]["overdrive"] == pytest.approx(od, abs=0.1)
    assert any("+6 dB first" in s for s in st) == (od > 6)


def test_sq21_4_an_amplifier_that_does_not_clip_stops_at_6_db(monkeypatch):
    monkeypatch.setattr(_Cold, "K", 0.0)
    monkeypatch.setattr(_Cold, "most", 0.0, raising=False)
    monkeypatch.setattr(_Cold, "TOP", 1e4)
    monkeypatch.setattr(step_tab, "SimStep", _Cold)
    res, fail, _ = _run(step_tab.StepWorker(_cfg(mode=2, max_power=7.5, overdrive=20)))
    assert not res and "power limit" in fail[0]
    assert _Cold.most ** 2 / 16 < 7.5 * 4 * 1.1


# --------------------------------------------------------------------------- #
# SQ21-5, SQ21-6
# --------------------------------------------------------------------------- #
def _osc(burst, n=65536, fs=6.25e6, f0=1000.0):
    g = np.random.default_rng(2)
    t = np.arange(n) / fs
    x = 4 * np.sin(2 * np.pi * f0 * t) + 0.02 * np.sin(2 * np.pi * 3 * f0 * t)
    ph = (t * f0) % 1
    x += burst * np.sin(2 * np.pi * 60 * f0 * ph / f0) * np.exp(-((ph - 0.25) / 0.05) ** 2)
    return x + g.normal(0, 1e-3, n), fs


def test_sq21_5_harmonics_left_out_are_mentioned():
    """A burst at the same point of every cycle is all harmonics of the tone: "none"."""
    x, fs = _osc(0.1)
    o = sa.oscillation(x, fs, 1000.0)
    assert o["locked"] and o["verdict"] != "ok"
    assert 40e3 < o["locked"]["f"] < 80e3
    x, fs = _osc(0.0)
    o = sa.oscillation(x, fs, 1000.0)
    assert o["verdict"] == "ok" and not o["locked"]


def test_sq21_6_hum_is_no_grid_current():
    """No grid current at all; hum of 50 mV or 0.3 V pk gave some, of up to −180 V, in 1 of 40
    records (the first six here)."""
    hits, fs, fa, nb = 0, step_tab.REC_FS, step_tab.REC_FA, step_tab.REC_NBUF
    for i, hum in ((4, 0.05), (52, 0.05), (4, 0.3), (23, 0.3), (140, 0.3), (144, 0.3),
                   *((k, 0.3) for k in range(5, 17))):
        g = np.random.default_rng([51, i])
        f, burst = float(g.choice([400.0, 1000.0, 2000.0])), float(g.choice([0.02, 0.05, 0.1]))
        f_hum = float(g.choice([50.0, 100.0]))
        buf, f_t, _ = sa.burst_buffer(nb, fa, f, burst, 0.05)
        t = g.uniform(0, 1) + np.arange(step_tab.N_REC) / fs
        x = (-40 + 20 * buf[(t * fa).astype(np.int64) % nb]
             + hum * np.sin(2 * np.pi * f_hum * t + g.uniform(0, 6.28))
             + g.normal(0, 0.02, len(t)))
        te, a, d = sa.envelope(x, fs, f_t)
        tp, pos, neg = gb.peak_envelope(x, fs, f_t)
        for e in sa.burst_ends(te, a):
            c = gb.grid_curve(te, d, tp, pos, neg, e, burst, nb / fa - burst - 0.025)
            if c is not None:
                hits += bool(gb.grid_metrics(*c[:4], burst, sa.envelope_guard(f), -40.0, 1.0,
                                             0.05, gain=20.0, load=8.0)["blocked"])
                break
    assert hits == 0


# --------------------------------------------------------------------------- #
# OD21-2
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("what, at", [("gen", 5), ("gen", 14), ("pow", 10), ("pow", 17)])
def test_od21_2_a_limit_lowered_during_a_headroom_record(monkeypatch, what, at):
    """The record got the new, lower drive (a gain of 30 … 60 for 20), or ended the run with
    'above the power limit'."""
    seen = [0]

    class Sim(headroom.SimHeadroom):
        def acquire(self, fs, n):
            out = super().acquire(fs, n)
            seen[0] += 1
            if seen[0] == at:
                w.set_limits(**({"gen_limit": self.amp * 0.5} if what == "gen"
                                else {"max_power": 1.0}))
            return out
    monkeypatch.setattr(headroom, "SimHeadroom", Sim)
    w = headroom.HeadroomWorker(SimpleNamespace(
        run=1, mode=1, f=1000.0, channels=[0, 1], thr=3.0, lengths=False, load=8.0,
        max_power=15.0, gen_limit=12.0, simulate=True, probes=(1.0, 1.0)))
    res, fail, _ = _run(w)
    assert res and not fail, fail
    gains = [p["ch"][0]["v1"] / p["vin"] for s in res[-1]["stages"] for p in s["points"]]
    assert max(gains) < 21.5


def test_sh21_3_warnings_are_not_in_the_colour_of_ch2():
    here = os.path.dirname(os.path.abspath(step_tab.__file__))
    for name in ("balance_tab", "headroom", "step_tab", "tap_test", "xy_tab"):
        with open(os.path.join(here, name + ".py"), encoding="utf-8") as fh:
            assert not re.search(r"color:\s*#d62728", fh.read()), name
