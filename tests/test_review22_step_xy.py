"""Twenty-second review: Square & stability and XY transfer (SQ22-1 … SQ22-8).

SQ22-1  what ringing takes from the power is known before the climb and at each of its steps.
SQ22-2  "Repeat until Stop": the HS3 ranges follow the output from round to round.
SQ22-4  ringing clipped by the amplifier is named, and spoils level and tilt less.
SQ22-5  a limit lowered during the climb is not driven over once more.
SQ22-6  the harmonic's advice: only with a verdict, above 1 kHz, and one piece of it.
SQ22-8  the label at the edge of the oscillation plot is not cut.

Simulated devices only, no HS3. "Guard" cases passed before the change too.
"""
import html
import math
import re

import numpy as np
import pyqtgraph as pg
import pytest

from test_fix21_step_xy import _cfg, _run, app, quick                 # noqa: F401
import step_analysis as sa                                            # noqa: E402
import step_tab                                                       # noqa: E402
import xy_tab                                                         # noqa: E402
from test_fix20_step_xy import _ringing                               # noqa: E402


def _ch(**k):
    return [dict(dict(gain=20.0, vmax=1e6, f_l=1.0, f0=45e3, zeta=0.6, block=0.6, tau=0.08,
                      osc=0.0), **k)] * 2


# ----------------------------------------------------------------------- SQ22-1
@pytest.mark.parametrize("f, f0, z", [(1e4, 20e3, 0.03), (1e4, 30e3, 0.05), (2e4, 45e3, 0.04),
                                      (1e3, 45e3, 0.2)])
def test_sq22_1_the_climb_stays_below_the_power_limit(monkeypatch, f, f0, z):
    """The last step of the climb drove the level itself with the power of the plateau: up to
    5 times Max. output power into a ringing amplifier."""
    p = []

    class Sim(step_tab.SimStep):
        CH = _ch(f0=f0, zeta=z)

        def acquire(self, fs, n):
            r = super().acquire(fs, n)
            p.append(float(np.std(r[1])) ** 2 / 8)
            return r
    monkeypatch.setattr(step_tab, "SimStep", Sim)
    res, fail, _ = _run(step_tab.StepWorker(_cfg(freq=f, level=math.sqrt(80), max_power=10.0)))
    assert not fail and res
    assert max(p) <= 11.0, max(p)


# ----------------------------------------------------------------------- SQ22-2
@pytest.mark.parametrize("level", [2.0, 3.0])
def test_sq22_2_the_range_follows_a_growing_overshoot(monkeypatch, level):
    """A compensation capacitor taken out in round 3: an overshoot of 68 % read 17 % and 'no
    ringing' in every later round."""
    class Sim(step_tab.SimStep):
        CH = _ch()
    monkeypatch.setattr(step_tab, "SimStep", Sim)
    out = []
    w = step_tab.StepWorker(_cfg(level=level, repeat=True))

    def on(r):
        d = r["chans"][0]
        out.append((d["clip"], d["metrics"]["overshoot"], d["metrics"]["zeta"]))
        if r["round"] == 2:
            Sim.CH = _ch(zeta=0.12)
        if r["round"] >= 5:
            w.stop()
    w.result.connect(on)
    _, fail, _ = _run(w)
    assert not fail
    true = 100 * math.exp(-math.pi * 0.12 / math.sqrt(1 - 0.12 ** 2))
    for clip, over, zeta in out[3:]:
        assert not clip and over == pytest.approx(true, abs=5)
        assert zeta == pytest.approx(0.12, abs=0.03)


def test_sq22_2_xy_too(monkeypatch):
    class Sim(xy_tab.SimXY):
        up = 1.0

        @classmethod
        def amplifier(cls, x, ch):
            return cls.up * super().amplifier(x, ch)
    monkeypatch.setattr(xy_tab, "SimXY", Sim)
    clips = []
    c = _cfg(mode=1, channels=[0, 1], repeat=True, power=0.5)
    w = xy_tab.XYWorker(c)

    def on(r):
        clips.append(any(d["clip"] for d in r["chans"].values()))
        if len(clips) == 2:
            Sim.up = 2.4                               # (a feedback resistor changed)
        if len(clips) >= 6:
            w.stop()
    w.result.connect(on)
    _, fail, _ = _run(w)
    assert not fail, fail
    assert not any(clips[3:]), clips


# ----------------------------------------------------------------------- SQ22-4
def test_sq22_4_clipped_ringing_is_named():
    m = sa.square_metrics(_ringing(20e3, 0.05, 1.3, "hard", 1e3), 1e-3)
    assert m.get("clip_ring") == pytest.approx(20e3, rel=0.15)
    assert abs(m["tilt"]) < 3 and m["edge_pp"] == pytest.approx(2.0, rel=0.06)


@pytest.mark.parametrize("z", [0.05, 0.2, 0.6])
def test_sq22_4_guard_a_free_ring_is_not(z):
    m = sa.square_metrics(_ringing(20e3, z, 50.0, "hard", 1e3), 1e-3)
    assert not m.get("clip_ring")
    assert m["edge_pp"] == pytest.approx(2.0, rel=0.03)


def test_sq22_4_the_result_says_it(monkeypatch):
    class Sim(step_tab.SimStep):
        CH = _ch(f0=20e3, zeta=0.05, vmax=3.0)
    monkeypatch.setattr(step_tab, "SimStep", Sim)
    res, fail, _ = _run(step_tab.StepWorker(_cfg(level=2.4)))
    assert not fail
    t = step_tab.StepTab()
    t.mode.setCurrentIndex(0)
    t.result = res[-1]
    t._redraw()
    assert "clipped by the amplifier" in _text(t)


def _text(t):
    return re.sub(r"\s+", " ", re.sub("<[^>]+>", " ", html.unescape(t.summary.text())))


# ----------------------------------------------------------------------- SQ22-5
@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("limit", [0.02, 0.05])
def test_sq22_5_a_limit_lowered_in_the_climb(monkeypatch, n, limit):
    """Lowered to or below the drive of the step before: the old target was written once more,
    17 times the new limit."""
    sets, calls = [], [0]

    class Sim(step_tab.SimStep):
        CH = _ch(vmax=12.0, zeta=0.5)

        def set_amplitude(self, a):
            sets.append((calls[0], a))
            return super().set_amplitude(a)
    monkeypatch.setattr(step_tab, "SimStep", Sim)
    w = step_tab.StepWorker(_cfg(level=10.0))
    settle = w._settle

    def lowered(s, dev=None):
        calls[0] += 1
        if calls[0] == n:
            w.set_gen_limit(limit)
        return settle(s, dev)
    w._settle = lowered
    _run(w)
    after = [a for k, a in sets if k >= n]
    assert after and max(after) <= limit * 1.001


# ----------------------------------------------------------------------- SQ22-6
def _osc_text(**k):
    res, fail, _ = _run(step_tab.StepWorker(_cfg(mode=1, channels=[0, 1], level=5.0, **k)))
    assert not fail
    t = step_tab.StepTab()
    t.mode.setCurrentIndex(1)
    t.result = res[-1]
    t._redraw()
    return _text(t)


def test_sq22_6_no_advice_to_repeat_what_was_just_done():
    """At the default 1 kHz a real oscillation read '… repeat at 1 kHz', a clean channel too."""
    text = _osc_text()
    assert "oscillation" in text and "repeat at 1 kHz" not in text


@pytest.mark.parametrize("locked, verdict, f, advice", [
    (False, "oscillation", 5e3, "1 kHz"), (True, "oscillation", 5e3, "200 Hz"),
    (False, "none", 5e3, None), (False, "note", 1e3, None)])
def test_sq22_6_one_piece_of_advice(locked, verdict, f, advice):
    res, _, _ = _run(step_tab.StepWorker(_cfg(mode=1, channels=[1], level=5.0)))
    r = res[-1]
    r["f"] = f
    o = r["chans"][1]["driven"]
    r["chans"][1]["idle"].update(verdict="none", locked=None, line_harm=None)
    o.update(verdict=verdict, locked=dict(rms=0.01, f=1.2e6) if locked else None, line_harm=250)
    t = step_tab.StepTab()
    t.mode.setCurrentIndex(1)
    t.result = r
    t._redraw()
    text = _text(t)
    said = re.findall(r"[Rr]epeat (?:at|with a) (\d+ k?Hz)", text)
    assert said == ([advice] if advice else []), text


# ----------------------------------------------------------------------- SQ22-8
def test_sq22_8_the_label_begins_at_the_axis():
    t = step_tab.StepTab()
    plot = pg.PlotWidget()
    before = set(map(id, plot.getPlotItem().items))
    t._hline(plot, -40.0, "oscillation")
    line = next(i for i in plot.getPlotItem().items if id(i) not in before)
    assert [tuple(a) for a in line.label.anchors] == [(0, 0), (0, 1)]
