"""Ninth review, Bode tab and main window: a worker that never stops no longer ends the
program unasked (SH9-2), the calibration label describes the shown sweep apart from the
next one after a probe change (BOD9-2), the hover readout skips NaN points (BOD9-3), and
a limit pushed just before the generator starts is started at (BOD9-7).
Simulation and fakes only; the HS3 is never opened, no dialog is shown, settings and
QSettings live in a temporary folder."""
import math
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                     # noqa: E402
from PySide6.QtCore import QPointF, QSettings                     # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox           # noqa: E402

import bode_cal                                                   # noqa: E402
import bode_hs3                                                   # noqa: E402
import settings_store                                             # noqa: E402
import tiepie_gui                                                 # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module", autouse=True)
def _redirect(tmp_path_factory):
    """Documents and QSettings in a temporary folder; no message box ever shown."""
    tmp = tmp_path_factory.mktemp("fix9bode")
    mp = pytest.MonkeyPatch()
    mp.setattr(settings_store, "_documents", lambda: str(tmp))
    mp.setattr(tiepie_gui, "QSettings",
               lambda *a, **k: QSettings(str(tmp / "q.ini"), QSettings.IniFormat))
    for name in ("warning", "critical", "information"):
        mp.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
    mp.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    yield tmp
    mp.undo()


def pump(app, seconds, until):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return until()


# --------------------------------------------------------------------------- SH9-2
@pytest.fixture(scope="module")
def win(app):
    w = tiepie_gui.MainWindow()
    w._offer_save = lambda a: True
    yield w
    w.stop_all()


def _hang(monkeypatch, tab):
    """`tab` has a worker that never stops (a hung driver call)."""
    monkeypatch.setattr(tab, "is_running", lambda: True)
    monkeypatch.setattr(tab, "shutdown", lambda: None)      # returns, worker still running


def _questions(monkeypatch, answer):
    asked = []

    def question(*a, **k):
        asked.append(a)
        return answer
    monkeypatch.setattr(tiepie_gui.QMessageBox, "question", staticmethod(question))
    return asked


def test_sh9_2_hung_worker_after_the_deadline_asks_and_keeps_the_window(app, win,
                                                                       monkeypatch):
    _hang(monkeypatch, win.bode)
    asked = _questions(monkeypatch, QMessageBox.No)
    win.show()
    win._close_deadline = time.monotonic() + 0.3        # as set by the first close
    assert win.close() is False                          # waiting: "stopping measurements…"
    assert not win.isEnabled() and "stopping" in win.windowTitle()
    assert pump(app, 5, lambda: asked)                   # deadline passed: asked, not quit
    pump(app, 0.3, lambda: False)
    assert len(asked) == 1
    parent, title, text, buttons, default = asked[0]
    assert "still stopping" in text and "Bode plot" in text
    assert default == QMessageBox.No                     # default: keep the program open
    assert win.isVisible() and win.isEnabled()
    assert "stopping" not in win.windowTitle()
    assert win._close_deadline is None                   # a later close starts over


def test_sh9_2_quit_anyway_closes(app, win, monkeypatch):
    _hang(monkeypatch, win.bode)
    asked = _questions(monkeypatch, QMessageBox.Yes)
    win.show()
    win._close_deadline = time.monotonic() - 1
    assert win.close() is True
    assert len(asked) == 1


def test_sh9_2_nothing_running_closes_without_asking(app, win, monkeypatch):
    asked = _questions(monkeypatch, QMessageBox.No)
    win.show()
    win._close_deadline = None
    assert win.close() is True
    assert asked == []


# --------------------------------------------------------------------------- BOD9-2
def _cal_points():
    return [dict(freq_hz=f, gain_db=0.1, phase_deg=1.0, range_ch1=2.0, range_ch2=2.0)
            for f in (10.0, 100.0, 1e3, 1e4)]


def _raw(freqs, **kw):
    return [dict(dict(freq_hz=f, gain_db=0.1, phase_deg=1.0, range_ch1=2.0, range_ch2=2.0,
                      vin_pk=1.0, vout_pk=1.0, captures=1, clip_ch1=False, clip_ch2=False,
                      mode="transfer"), **kw) for f in freqs]


@pytest.fixture
def bode(app):
    tab = tiepie_gui.BodeTab()
    tab.simulate.setChecked(False)
    tab.mode.setCurrentText(tiepie_gui.MODE_TRANSFER)
    tab.cal.clear()
    yield tab
    tab.worker = None
    tab.close()


def test_bod9_2_label_describes_the_shown_sweep_after_a_probe_change(bode, monkeypatch):
    tab = bode
    tab.cal["transfer"] = bode_cal.Calibration("transfer", _cal_points(), 1.0, 12,
                                               probes=(1.0, 1.0))
    tab.apply_cal.setChecked(True)
    tab._cfg = SimpleNamespace(simulate=False, mode="transfer")
    tab._sweep_probes = (1.0, 1.0)                       # the sweep's snapshot
    tab.raw_results[:] = _raw((10.0, 100.0, 1e3))
    monkeypatch.setattr(tiepie_gui, "probe_factors", lambda: (10.0, 1.0))   # changed since
    tab._calibration_context_changed()
    assert all(r["calibrated"] for r in tab.results)      # shown sweep: corrected
    text = tab.cal_label.text()
    assert "so it is not applied" not in text
    assert "shown sweep (probes ×1 / ×1) is corrected" in text
    assert "next sweep will not be corrected" in text and "×10 / ×1" in text


def test_bod9_2_label_without_a_shown_sweep_keeps_the_old_note(bode, monkeypatch):
    tab = bode
    tab.cal["transfer"] = bode_cal.Calibration("transfer", _cal_points(), 1.0, 12,
                                               probes=(1.0, 1.0))
    monkeypatch.setattr(tiepie_gui, "probe_factors", lambda: (10.0, 1.0))
    tab._update_cal_label()
    text = tab.cal_label.text()
    assert "current probes are ×10 / ×1" in text and "not applied" in text
    assert "shown sweep" not in text


def test_bod9_2_shown_sweep_with_other_probes_is_still_reported_uncorrected(bode,
                                                                           monkeypatch):
    tab = bode
    tab.cal["transfer"] = bode_cal.Calibration("transfer", _cal_points(), 1.0, 12,
                                               probes=(1.0, 1.0))
    tab.apply_cal.setChecked(True)
    tab._cfg = SimpleNamespace(simulate=False, mode="transfer")
    tab._sweep_probes = (10.0, 1.0)                      # measured with other probes
    tab.raw_results[:] = _raw((10.0, 100.0))
    monkeypatch.setattr(tiepie_gui, "probe_factors", lambda: (10.0, 1.0))
    tab._calibration_context_changed()
    assert not any(r["calibrated"] for r in tab.results)
    text = tab.cal_label.text()
    assert "not applied" in text and "measured with other probes" in text
    assert "shown sweep (probes" not in text


# --------------------------------------------------------------------------- BOD9-3
def _hover(app, tab, f):
    tab.resize(1200, 800)
    tab.show()
    app.processEvents()
    tab.gain_plot.setXRange(1, 4, padding=0)
    app.processEvents()
    vb = tab.gain_plot.getPlotItem().vb
    pos = vb.mapViewToScene(QPointF(math.log10(f), 0.0))
    tab._on_mouse(tab.gain_plot, pos)
    return tab.cursor_info.text()


def test_bod9_3_hover_skips_a_dead_ch1_point(app, bode):
    tab = bode
    tab.simulate.setChecked(True)
    tab._cfg = SimpleNamespace(simulate=True, mode="transfer")
    nan = float("nan")
    tab.raw_results[:] = (_raw((100.0,)) + _raw((200.0,), gain_db=nan, phase_deg=nan,
                                                 dead_ch1=True) + _raw((1e3,)))
    tab._derive()
    tab._draw_results()
    text = _hover(app, tab, 200.0)
    assert "nan" not in text.lower()
    assert "100 Hz" in text and "+0.100 dB" in text      # the nearest point the plot shows
    # only invalid points: no readout at all
    tab.raw_results[:] = _raw((200.0,), gain_db=nan, phase_deg=nan, dead_ch1=True)
    tab._derive()
    tab._draw_results()
    assert "nan" not in _hover(app, tab, 200.0).lower()


@pytest.mark.parametrize("view", [tiepie_gui.VIEW_ABS, tiepie_gui.VIEW_NORM,
                                  tiepie_gui.VIEW_DIFF])
def test_bod9_3_hover_skips_a_trigger_failed_stereo_point(app, bode, view):
    tab = bode
    tab.simulate.setChecked(True)
    tab.mode.setCurrentText(tiepie_gui.MODE_STEREO)
    tab._cfg = SimpleNamespace(simulate=True, mode="stereo")
    nan = float("nan")
    ok = dict(gain2_db=-0.2, phase2_deg=2.0, vout2_pk=1.0, mode="stereo")
    tab.raw_results[:] = (_raw((100.0,), **ok)
                          + _raw((200.0,), gain_db=nan, phase_deg=nan, gain2_db=nan,
                                 phase2_deg=nan, vout2_pk=nan, mode="stereo",
                                 trigger_failed=True)
                          + _raw((1e3,), **ok))
    tab._derive()
    tab._draw_results()
    tab._apply_mode()
    tab.view.setCurrentIndex(view)
    assert tab.view.currentIndex() == view
    text = _hover(app, tab, 200.0)
    assert "nan" not in text.lower()
    assert "100 Hz" in text


# --------------------------------------------------------------------------- BOD9-7
def test_bod9_7_limit_pushed_just_before_the_start_is_started_at(app, monkeypatch):
    state = {}

    class Dev(bode_hs3.Simulated):
        def set_generator_trigger(self, on):
            super().set_generator_trigger(on)
            state["armed"] = True                # setup done: the start comes next

        def start_generator(self, f, amplitude):
            state.setdefault("start_amp", amplitude)
            return super().start_generator(f, amplitude)

    class Worker(tiepie_gui.SweepWorker):
        # the Amplifier tab lowers the limit right after the setup, while the worker is
        # between its last setup step and the generator start (its Stop check)
        @property
        def _stop(self):
            if state.get("armed") and not state.get("pushed"):
                state["pushed"] = True
                self.set_amplitude(0.3)
            return self._stop_flag

        @_stop.setter
        def _stop(self, v):
            self._stop_flag = v

    monkeypatch.setattr(tiepie_gui.bode_hs3, "Simulated", Dev)
    cfg = SimpleNamespace(freqs=[1e3], fstart=1e3, fstop=1e3, amplitude=1.0,
                          resolution=12, simulate=True, mode="transfer", mains=50.0,
                          record_length=10000, periods=20, settle=0.0, settle_periods=0,
                          probes=(1.0, 1.0))
    w = Worker(cfg)
    failed, pts = [], []
    w.failed.connect(failed.append)
    w.point.connect(pts.append)
    w.run()
    assert not failed, failed
    assert state.get("pushed") and pts
    assert state["start_amp"] == pytest.approx(0.3)      # not 1.0 for the first moments
    assert cfg.amplitude == pytest.approx(0.3)
    assert not w._amp_changed                            # one amplitude for every point
