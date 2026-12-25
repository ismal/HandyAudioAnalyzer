"""Twenty-second review: the main window, sequence, oscilloscope, FFT and distortion tabs
(SH22-1 … SH22-5, SQ22-3, DS22-1 … DS22-3).

SH22-1  the amplitude the sequence puts back does not go into a running measurement.
SH22-2  a generator that could not be switched off is told on every tab (SQ22-3 as well).
SH22-3  the window fits a small laptop screen; scroll bars do not cover the fields.
SH22-4  Single and Run keep the voltage zoom.
SH22-5  a channel ticked again on a stopped oscilloscope shows its capture again.
DS22-1  "< 0.01 %" in a rich text ate the rest of its line.
DS22-2  IMD sweep: a power limit lowered and raised again measured one power many times.
DS22-3  distortion analyzer: nothing usable after a changed setting: the old result is stale.

Simulated devices only, no HS3. "Guard" cases passed before the change too.
"""
import math
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QRect
from PySide6.QtGui import QTextDocument
from PySide6.QtWidgets import QLabel, QScrollArea

from test_fix19_shell import (                                    # noqa: F401
    _mp, _sequence, _tick, app, dialogs, until, win)
import bode_hs3                                                       # noqa: E402
import freq_tab                                                       # noqa: E402
import hs3_common                                                     # noqa: E402
import imd_tab                                                        # noqa: E402
import sequence_tab as st                                             # noqa: E402
import tiepie_gui                                                     # noqa: E402
from test_fix22_external import _WTab                                 # noqa: E402


def _visible(text):
    d = QTextDocument()
    d.setHtml(text)
    return d.toPlainText().replace("\xa0", " ")


# ----------------------------------------------------------------------- SH22-1
def test_sh22_1_settings_go_back_after_the_measurement(app, tmp_path):
    """Bode step at 1 W, stopped and started again by hand: the tab's own 1 V pk was put back
    into the running sweep, 25 W with a limit of 5 W."""
    bode, put = _WTab("Done"), []
    s = _sequence([st.STEPS[1], st.STEPS[2]], tmp_path, bode=bode, freq=_WTab())
    s._restore = [(SimpleNamespace(setValue=lambda v: put.append(bode.running)), 1.0)]
    try:
        s._next()
        bode.running = False
        bode.start()                                     # by hand
        _tick(s)
        until(app, lambda: put, 0.6)
        assert put == [], "put back while the tab measures"
        bode.running = False
        assert until(app, lambda: put, 3.0)
        assert put == [False]
    finally:
        s._poll.stop()
        s.deleteLater()


def test_sh22_1_a_running_sweep_only_goes_down():
    w = tiepie_gui.SweepWorker.__new__(tiepie_gui.SweepWorker)
    w.cfg = SimpleNamespace(amplitude=0.2)
    for asked, got in ((1.0, 0.2), (0.1, 0.1)):
        tiepie_gui.SweepWorker.set_amplitude(w, asked)
        assert w._new_amp == got


# ----------------------------------------------------------------------- SH22-2, SQ22-3
class _Gen:
    """A USB fault: every write fails, the output stays on."""
    is_running, amplitude, offset, has_amplitude, has_offset = True, 1.0, 0.0, True, True
    ok = False

    @property
    def output_enable(self):
        return self.is_running

    @output_enable.setter
    def output_enable(self, v):
        self.stop()

    def stop(self):
        if not self.ok:
            raise RuntimeError("USB")
        self.is_running = False


def _close(gen):
    dev = bode_hs3.HS3.__new__(bode_hs3.HS3)
    dev.gen, dev.scp = gen, None
    return bode_hs3.HS3.close(dev)


def test_sh22_2_a_generator_left_on_is_told_everywhere(app, win, monkeypatch):
    """The Bode sweep ended with 'Done', the window said 'Ready' and Stop all 'nothing was
    running', with the generator driving the amplifier."""
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    try:
        assert _close(_Gen()) is False
        win.show()
        label = lambda: [w for w in win.statusBar().findChildren(QLabel)        # noqa: E731
                         if "generator may still be on" in w.text() and w.isVisible()]
        assert until(app, label, 3.0), "nothing says so"
        assert "Ready" not in win.state_label.text()
        win.stop_all()
        assert "may still be on" in win.statusBar().currentMessage()
    finally:
        good = _Gen()
        good.ok = True
        _close(good)
    assert until(app, lambda: "Ready" in win.state_label.text(), 3.0)
    assert not label()
    win.hide()


def test_sh22_2_no_wiring_with_the_generator_on(app, tmp_path, monkeypatch):
    monkeypatch.setattr(st, "generator_stuck", lambda: True, raising=False)
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    _close(_Gen())
    asked = []
    steps = [st.STEPS[1], next(q for q in st.STEPS if q[2] != st.STEPS[1][2])]
    bode, other = _WTab("Done"), _WTab("Done")
    s = _sequence(steps, tmp_path, **{steps[0][3]: bode, steps[1][3]: other})
    s._ask_wiring = lambda *a: asked.append(1) or "continue"
    try:
        s._next()
        bode.running = False
        bode.finished()
        for _ in range(3):
            if s._poll.isActive():
                _tick(s)
        assert until(app, lambda: not s._active or asked, 5.0)
        assert not asked and other.started == 0
    finally:
        s._poll.stop()
        s.deleteLater()
        good = _Gen()
        good.ok = True
        _close(good)


# ----------------------------------------------------------------------- SH22-3
def test_sh22_3_the_window_fits_a_small_screen(app, win):
    """Full HD at 125 % leaves 784 px and 150 % 640 px; the window asked for 773."""
    win.show()
    app.processEvents()
    assert win.minimumSizeHint().height() <= 600 and win.minimumSizeHint().width() <= 1366
    size = win.size()
    try:
        fake = SimpleNamespace(resize=lambda w, h: got.append((w, h)), width=lambda: 1520,
                               height=lambda: 860, screen=lambda: SimpleNamespace(
                                   availableGeometry=lambda: QRect(0, 0, 1536, 824)))
        got = []
        tiepie_gui.fit_to_screen(fake)
        assert got == [(1520, 776)]
    finally:
        win.resize(size)
        win.hide()


@pytest.mark.parametrize("name", ["power", "thd", "freq", "xy", "diana"])
def test_sh22_3_the_scroll_bar_covers_no_field(app, win, name):
    t = getattr(win, name, None) or next(
        w for w in win._measuring_tabs() if type(w).__name__ == "DistortionTab")
    win.show()
    size = win.size()
    win.resize(1520, 560)
    win.tabs.setCurrentWidget(t)
    try:
        for _ in range(5):
            app.processEvents()
        left = min((a for a in t.findChildren(QScrollArea) if a.isVisible()),
                   key=lambda a: a.mapTo(win, a.rect().topLeft()).x())
        assert left.verticalScrollBar().isVisible() or name == "xy"        # (a short column)
        need = left.widget().minimumSizeHint().width()
        assert left.viewport().width() >= min(need, 360 - left.verticalScrollBar().width())
    finally:
        win.resize(size)
        win.hide()


# ----------------------------------------------------------------------- SH22-4, SH22-5
def _single(app, s):
    s.start_acquisition(single=True)
    assert until(app, lambda: s.last_frame is not None and not s.is_running(), 10.0)
    for _ in range(3):
        app.processEvents()


def test_sh22_4_5_oscilloscope(app, win):
    s = win.scope
    s.simulate.setChecked(True)
    s.last_frame = None
    _single(app, s)
    n = lambda i: 0 if s.curves[i].getData()[0] is None else len(s.curves[i].getData()[0])  # noqa: E731
    s.ch_en[1].setChecked(True)
    _single(app, s)
    assert s.curves[1].isVisible() and n(1) > 0
    s.ch_en[1].setChecked(False)
    assert not (s.curves[1].isVisible() and n(1) > 0)
    s.ch_en[1].setChecked(True)
    assert s.curves[1].isVisible() and n(1) > 0, "the capture is gone"
    s.vb1.setYRange(-0.5, 0.5, padding=0)
    s.vb2.setYRange(-0.05, 0.05, padding=0)
    _single(app, s)
    assert s.vb1.viewRange()[1] == pytest.approx([-0.5, 0.5], abs=1e-6)
    assert s.vb2.viewRange()[1] == pytest.approx([-0.05, 0.05], abs=1e-6)


# ----------------------------------------------------------------------- DS22-1
def test_ds22_1_limits_are_read_whole(app):
    """'highest: < 0.012 % at 20 Hz': shown as 'highest: ', the rest of the line gone."""
    t = freq_tab.FreqTab()
    nan = float("nan")

    def pt(f, p, thd, lim):
        return dict(freq=f, vin=0.01, v1=[0.63, nan], power=[p, nan], thd=[thd, nan],
                    thdn=[0.02, nan], h=[{2: nan, 3: nan}, {}], clip=[False, False], chs=[0],
                    thd_limit=[lim, False], n_avail=[9, 0], f_high=[20e3, nan], target=0.05,
                    gen_limited=False, load=8.0)
    t.cfg = SimpleNamespace(mode=0, bandwidth=20e3, power=0.05, channels=[0], load=8.0,
                            level=1.0, max_power=15.0, mains=50.0, h_max=10, repeat=False)
    t.mode_of_points = 0
    t.points = [pt(100.0, 0.05, 0.01, True), pt(1000.0, 0.05, 0.012, True),
                pt(5000.0, 0.05, 0.011, True)]
    t._redraw()
    seen = _visible(t.summary.text())
    assert "0.012 %" in seen and "< 0.012 %" in seen
    assert "highest: < 0.012 % at" in seen
    vb = t.plot.getPlotItem().vb
    from PySide6.QtCore import QPointF
    t.resize(1200, 800)
    t.show()
    app.processEvents()
    t._on_mouse(vb.mapViewToScene(QPointF(math.log10(1000.0), vb.viewRange()[1][0] + 0.1)))
    assert "THD < 0.012 %" in " ".join(_visible(t.key.text()).split())
    t.hide()




# ----------------------------------------------------------------------- DS22-2
@pytest.mark.parametrize("again", [15.0, None])
def test_ds22_2_a_limit_lowered_and_raised_again(app, monkeypatch, again):
    monkeypatch.setattr(imd_tab.time, "sleep", lambda s: None)
    c = SimpleNamespace(run=1, method="smpte", reference=False, power=6.4, sweep=True,
                        levels=[0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4], repeat=False, averages=1,
                        load=8.0, max_power=15.0, gen_limit=12.0, simulate=True, mains=50.0)
    w, pts, said = imd_tab.ImdWorker(c), [], []

    def on(r):
        p = r["point"]
        pts.append(p["target_w"] if "target_w" in p else p["vpk"])
        if len(pts) == 2:
            w.set_limits(max_power=0.8)
        if len(pts) == 3 and again:
            w.set_limits(max_power=again)
    w.result.connect(on)
    w.status.connect(said.append)
    w.failed.connect(said.append)
    w.run()
    assert len({round(p, 6) for p in pts}) == len(pts), pts
    assert "power limit" in said[-1]
    assert ("start again" in said[-1]) == bool(again), said[-1]


# ----------------------------------------------------------------------- DS22-3
def test_ds22_3_the_old_result_is_stale(app, win):
    t = next(w for w in win._measuring_tabs() if type(w).__name__ == "DistortionTab")
    t.simulate.setChecked(True)
    t.start()
    try:
        assert until(app, lambda: t.latest is not None and t.save_btn.isEnabled(), 20.0)
        t.range.setCurrentIndex(1)                       # 0.2 V: every capture clips
        assert until(app, lambda: "no usable capture yet" in t.status.text(), 20.0)
        assert until(app, lambda: t._stale and not t.save_btn.isEnabled(), 3.0)
        t.range.setCurrentIndex(4)
        assert until(app, lambda: not t._stale and t.save_btn.isEnabled(), 20.0)
    finally:
        t.stop_measurement()
        until(app, lambda: not t.is_running(), 10.0)
