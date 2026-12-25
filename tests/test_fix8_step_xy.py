"""Eighth review (2026-12) fixes for Square & stability and XY transfer:

HIS8-1  The gain is divided by the amplitude actually driven during the probe capture (a
        limit raised meanwhile no longer gives a too-low gain and an overdriven output);
        the probe capture is redone if the drive changed during it; Square and XY stop
        when a captured output is above Max. output power
HIS8-4  Start clears the old plots / summary / key (a failed or stopped run does not
        leave the previous result on screen)
HIS8-5  A theme (palette) change keeps the user's zoom on the Square and XY plots
HIS8-6  Square / Oscillation: a generator-limited level is named in the final status

Simulation only: nothing here opens the HS3, writes settings or files.
"""
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                             # noqa: E402
import pytest                                                  # noqa: E402
from PySide6.QtCore import QEvent                              # noqa: E402
from PySide6.QtWidgets import QApplication                     # noqa: E402

import step_tab as st                                          # noqa: E402
import xy_tab                                                  # noqa: E402

GAIN_CH0 = st.SimStep.CH[0]["gain"]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _sq_cfg(**kw):
    c = dict(run=1, mode=0, simulate=True, gen_limit=12.0, level=2.0, channels=[0],
             freq=1000.0, averages=2, repeat=False, load=8.0, max_power=15.0, load_note="8")
    c.update(kw)
    return SimpleNamespace(**c)


def _osc_cfg(**kw):
    c = dict(run=1, mode=1, simulate=True, gen_limit=12.0, level=2.0, channels=[0],
             osc_freq=1000.0, freq=1000.0, averages=1, repeat=False, load=8.0,
             max_power=15.0, load_note="8")
    c.update(kw)
    return SimpleNamespace(**c)


def _rec_cfg(**kw):
    c = dict(run=1, mode=2, simulate=True, gen_limit=12.0, channels=[0], level=2.0,
             burst_ms=50, rec_freq=1000.0, max_power=15.0, load=8.0, overdrive=6,
             averages=1, load_note="8")
    c.update(kw)
    return SimpleNamespace(**c)


def _xy_cfg(**kw):
    c = dict(run=1, mode=1, freq=1000.0, power=0.25, averages=2, repeat=False,
             channels=[0, 1], load=8.0, max_power=0.5, gen_limit=12.0, simulate=True)
    c.update(kw)
    return SimpleNamespace(**c)


def _worker(cls, devcls, cfg):
    w = cls(cfg)
    dev = devcls(cfg)
    dev.should_stop = lambda: False
    res = []
    w.result.connect(res.append)
    if cls is xy_tab.XYWorker:
        w._p_actual, w._dead = None, []
    return w, dev, res


def _on_first_capture(w, action, after=False):
    """Run action(w) at the first (probe) capture, before or after its acquisition."""
    orig = w._capture
    n = {"i": 0}

    def cap(*a, **k):
        n["i"] += 1
        if n["i"] == 1 and not after:
            action(w)
        out = orig(*a, **k)
        if n["i"] == 1 and after:
            action(w)
        return out
    w._capture = cap
    return n


# --------------------------------------------------------------------------- HIS8-1
def test_his8_1_square_limit_raised_during_probe_capture_keeps_level():
    """The reviewer's reproduction: limit 20 mV at Start, raised to 1 V during the probe
    capture. The gain used to be divided by 50 mV (re-read) and 4.7 V pk was driven."""
    w, dev, res = _worker(st.StepWorker, st.SimStep, _sq_cfg(gen_limit=0.02))
    _on_first_capture(w, lambda w_: w_.set_gen_limit(1.0))
    w._square(dev)
    r = res[-1]
    assert r["gain"] == pytest.approx(GAIN_CH0, rel=0.05)
    assert r["chans"][0]["metrics"]["pp"] / 2 == pytest.approx(2.0, rel=0.05)


def test_his8_1_square_limit_lowered_after_probe_capture_uses_driven_amplitude():
    """Lowered after the acquisition (adopted only after it): the record was taken at
    50 mV, so the gain is v / 50 mV, not v / the new limit (a 1.7x too high gain)."""
    w, dev, res = _worker(st.StepWorker, st.SimStep, _sq_cfg())
    _on_first_capture(w, lambda w_: w_.set_gen_limit(0.03), after=True)
    w._square(dev)
    assert res[-1]["gain"] == pytest.approx(GAIN_CH0, rel=0.05)


def test_his8_1_probe_capture_redone_when_drive_changed_during_it():
    """A limit lowered between the probe capture's autorange acquisitions changes the
    drive inside it: the probe capture is taken again, the gain stays right."""
    w, dev, res = _worker(st.StepWorker, st.SimStep, _sq_cfg())
    orig_acq = dev.acquire
    n = {"i": 0}

    def acquire(fs, n_):
        n["i"] += 1
        if n["i"] == 1:
            w.set_gen_limit(0.03)
        return orig_acq(fs, n_)
    dev.acquire = acquire
    calls, before_level = [], []
    orig_cap = w._capture
    w._capture = lambda *a, **k: (calls.append(w._driven), orig_cap(*a, **k))[1]
    w.level.connect(lambda a, g: before_level.append(len(calls)))
    w._square(dev)
    # two probe captures (50 mV, then again at 30 mV) before the level is set
    assert before_level[0] == 2
    assert calls[0] == pytest.approx(0.05) and calls[1] == pytest.approx(0.03)
    assert res[-1]["gain"] == pytest.approx(GAIN_CH0, rel=0.05)


def test_his8_1_oscillation_gain_uses_driven_amplitude():
    w, dev, res = _worker(st.StepWorker, st.SimStep, _osc_cfg(gen_limit=0.02))
    gains = []
    w.level.connect(lambda a, g: gains.append(g))
    _on_first_capture(w, lambda w_: w_.set_gen_limit(1.0))
    w._oscillation(dev)
    assert gains and gains[0] == pytest.approx(GAIN_CH0, rel=0.05)


def test_his8_1_recovery_gain_uses_driven_amplitude():
    w, dev, res = _worker(st.StepWorker, st.SimStep, _rec_cfg(gen_limit=0.02))
    seen = []
    orig = w._check_gain
    w._check_gain = lambda amps, probe=None: seen.append(orig(amps, probe)) or seen[-1]
    _on_first_capture(w, lambda w_: w_.set_gen_limit(1.0))
    w._recovery_levels = lambda *a: (_ for _ in ()).throw(st.Aborted())
    with pytest.raises(st.Aborted):
        w._recovery(dev)
    assert seen and seen[0] == pytest.approx(GAIN_CH0, rel=0.05)


def test_his8_1_xy_limit_raised_during_probe_capture_keeps_power():
    w, dev, res = _worker(xy_tab.XYWorker, xy_tab.SimXY, _xy_cfg(gen_limit=0.02))
    _on_first_capture(w, lambda w_: w_.set_gen_limit(1.0))
    w._measure(dev)
    r = res[-1]
    # unfixed: 1.62 W delivered for 0.25 W (the crossover kink of the simulated CH1
    # reads its small-signal gain a little low: allow 20 %; CH2 flattens its positive
    # peak, so judge by the negative one)
    for ch, d in r["chans"].items():
        assert d["m"]["peak_neg"] ** 2 / 16 == pytest.approx(0.25, rel=0.2)
    assert r["gain"] == pytest.approx(xy_tab.SimXY.XY[0]["gain"], rel=0.1)


def test_his8_1_square_output_above_max_power_stops():
    """A wrong gain (here halved) drives 4 V pk = 2 W into 8 ohm against a 1 W limit."""
    w, dev, res = _worker(st.StepWorker, st.SimStep, _sq_cfg(max_power=1.0))
    orig = w._check_gain
    w._check_gain = lambda amps, probe=None: orig(amps, probe) / 2
    w._climb = lambda dev, gain, *a, **k: gain          # (which reads it again: SQ21-1)
    with pytest.raises(RuntimeError, match="above the power limit"):
        w._square(dev)
    assert not res


def test_his8_1_square_at_the_power_limit_does_not_stop():
    """Level right at the limit (V pk² / R = Max. output power): no false stop from
    overshoot or noise (the plateau is judged)."""
    w, dev, res = _worker(st.StepWorker, st.SimStep, _sq_cfg(max_power=0.5, level=2.0))
    w._square(dev)
    assert res


def test_his8_1_square_level_clamped_to_max_power_in_worker():
    """Max. output power adopted before its clamped level: the worker clamps anyway."""
    w, dev, res = _worker(st.StepWorker, st.SimStep, _sq_cfg(level=4.0, max_power=0.5))
    w._square(dev)
    assert res[-1]["chans"][0]["metrics"]["pp"] / 2 == pytest.approx(2.0, rel=0.05)


def test_his8_1_xy_output_above_max_power_stops():
    w, dev, res = _worker(xy_tab.XYWorker, xy_tab.SimXY, _xy_cfg(mode=0, channels=[1]))
    orig = w._check_gain
    w._check_gain = lambda amps, probe=None: orig(amps, probe) / 2
    w._climb = lambda dev, gain, *a, **k: gain          # (which reads it again: SQ21-1)
    with pytest.raises(RuntimeError, match="above the power limit"):
        w._measure(dev)
    assert not res


def test_his8_1_xy_at_max_power_does_not_stop():
    w, dev, res = _worker(xy_tab.XYWorker, xy_tab.SimXY,
                          _xy_cfg(mode=0, channels=[1], power=0.5, max_power=0.5))
    w._measure(dev)
    assert res


# --------------------------------------------------------------------------- HIS8-6
@pytest.mark.parametrize("cfg", [_sq_cfg(gen_limit=0.05, averages=1),
                                 _osc_cfg(gen_limit=0.05)])
def test_his8_6_generator_limited_level_in_final_status(app, cfg):
    w = st.StepWorker(cfg)
    statuses = []
    w.status.connect(statuses.append)
    w.run()
    assert statuses[-1].startswith("Done · ⚠ generator limit")
    assert "instead of 2 V pk" in statuses[-1]


def test_his8_6_unlimited_level_plain_done(app):
    w = st.StepWorker(_sq_cfg(averages=1))
    statuses = []
    w.status.connect(statuses.append)
    w.run()
    assert statuses[-1] == "Done"


# --------------------------------------------------------------------------- HIS8-4/5
class _IdleWorker:
    """Stands in for the worker thread: started, never produces anything."""
    def __init__(self, cfg):
        for name in ("result", "level", "progress", "status", "failed", "finished"):
            setattr(self, name, _Sig())

    def start(self):
        pass

    def isRunning(self):
        return False


class _Sig:
    def connect(self, *_):
        pass


def _square_result():
    w, dev, res = _worker(st.StepWorker, st.SimStep, _sq_cfg(averages=1))
    w._square(dev)
    return res[-1]


def _xy_result():
    w, dev, res = _worker(xy_tab.XYWorker, xy_tab.SimXY, _xy_cfg(averages=1))
    w._measure(dev)
    return res[-1]


def test_his8_4_step_start_clears_old_result_display(app, monkeypatch):
    tab = st.StepTab()
    tab.simulate.setChecked(True)
    tab._on_result(_square_result())
    assert tab.items and tab.summary.text()
    monkeypatch.setattr(st, "StepWorker", _IdleWorker)
    tab.start()
    assert tab.items == [] and tab.summary.text() == ""
    assert "CH1" not in tab.key.text()
    tab.close()


def test_his8_4_xy_start_clears_old_result_display(app, monkeypatch):
    tab = xy_tab.XYTab()
    tab.simulate.setChecked(True)
    tab._on_result(_xy_result())
    assert tab.items and tab.summary.text()
    monkeypatch.setattr(xy_tab, "XYWorker", _IdleWorker)
    tab.start()
    assert tab.items == [] and tab.summary.text() == "" and tab.key.text().strip() == ""
    tab.close()


def _zoomed_survives_palette_change(tab, plot):
    vb = plot.getViewBox()
    x0, x1 = vb.viewRange()[0]
    y0, y1 = vb.viewRange()[1]
    want_x = (x0 + 0.3 * (x1 - x0), x0 + 0.6 * (x1 - x0))
    want_y = (y0 + 0.2 * (y1 - y0), y0 + 0.5 * (y1 - y0))
    vb.setRange(xRange=want_x, yRange=want_y, padding=0)
    QApplication.sendEvent(tab, QEvent(QEvent.PaletteChange))
    got_x, got_y = vb.viewRange()
    assert np.allclose(got_x, want_x, rtol=1e-6, atol=1e-12)
    assert np.allclose(got_y, want_y, rtol=1e-6, atol=1e-12)


def test_his8_5_step_palette_change_keeps_zoom(app):
    tab = st.StepTab()
    tab._on_result(_square_result())
    n_items = len(tab.items)
    for p in tab.plots[0]:
        _zoomed_survives_palette_change(tab, p)
    assert len(tab.items) == n_items                 # redrawn, not duplicated
    tab.close()


def test_his8_5_xy_palette_change_keeps_zoom(app):
    tab = xy_tab.XYTab()
    tab._on_result(_xy_result())
    for p in (tab.top, tab.bot):
        _zoomed_survives_palette_change(tab, p)
    tab.close()
