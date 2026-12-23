"""Eighteenth review, layout: the Bode tab's Last point row keeps its warnings in a narrow
window and ends in "…" where it is cut (UI18-1), a new sweep clears its tooltip as well
(UI18-2), it follows the calibration shown in the plots (UI18-3); the key of the Square &
stability tab is as far below the plots as the XY transfer tab's (UI18-5). Simulation only; the
HS3 is never opened, settings and QSettings live in a temporary folder, no dialog is shown."""
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                     # noqa: E402
from PySide6.QtCore import QPoint, QSettings, Qt                  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox           # noqa: E402

import bode_cal                                                   # noqa: E402
import settings_store                                             # noqa: E402
import tiepie_gui                                                 # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _redirect(monkeypatch, tmp_path):
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    monkeypatch.setattr(tiepie_gui, "QSettings",
                        lambda *a, **k: QSettings(str(tmp_path / "q.ini"), QSettings.IniFormat))
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.Yes))


@pytest.fixture
def win(app):
    w = tiepie_gui.MainWindow()
    w._offer_save = lambda *a: True
    yield w
    w.close()
    w.deleteLater()
    pump(app, 0.05)


def pump(app, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)


def _point(f=125e3, **kw):
    p = dict(freq_hz=f, gain_db=-20.044, phase_deg=-120.28, vin_pk=10.0, vout_pk=79.1234,
             fs=1e6, range_ch1=80.0, range_ch2=80.0, captures=16, clip_ch1=False,
             clip_ch2=False, aliased=False)
    p.update(kw)
    return p


def _stereo(f=125e3, **kw):
    return _point(f, gain2_db=-20.123, phase2_deg=-121.45, vout2_pk=78.1234, **kw)


def _shown(label):
    """The part of the label's text that its width leaves room for."""
    return label.fontMetrics().elidedText(label.text(), Qt.ElideRight,
                                          label.contentsRect().width())


@pytest.mark.parametrize("width", [1378, 1520])
@pytest.mark.parametrize("bad, warning", [
    (dict(clip_ch1=True, clip_ch2=True), "⚠ clipped: CH1 CH2"),
    (dict(trigger_timeouts=3), "⚠ trigger timeouts skipped"),
])
def test_ui18_1_the_warning_is_never_cut_off(app, win, width, bad, warning):
    tab = win.bode
    win.tabs.setCurrentWidget(tab)
    win.resize(width, 860)
    win.show()
    pump(app, 0.2)
    tab._cfg = SimpleNamespace(simulate=True, mode="stereo")
    tab._on_point(_stereo(**bad))
    pump(app, 0.05)
    shown = _shown(tab.readout)
    assert warning in shown, shown
    if shown != tab.readout.text():
        assert shown.endswith("…")
    assert warning in tab.readout.toolTip() and "cal not applied" in tab.readout.toolTip()


def test_ui18_1_a_cut_row_is_drawn_with_an_ellipsis(app):
    """What is painted is the elided text: the same pixels as a label that holds it."""
    from plot_cursors import ElidedLabel, info_label
    full = "Last point:   " + "    ".join(["gain\u00a0-20.044\u00a0dB"] * 12)
    a, b = info_label(1, size=11, cls=ElidedLabel), info_label(1, size=11)
    for lb in (a, b):
        lb.setTextFormat(Qt.PlainText)
        lb.setWordWrap(False)
        lb.setFixedWidth(400)
        lb.ensurePolished()
    a.setText(full)
    b.setText(_shown(a))
    assert b.text().endswith("…") and a.text() == full
    assert a.grab().toImage() == b.grab().toImage()


def test_ui18_2_a_new_sweep_clears_the_rows_tooltip(app, win, monkeypatch):
    tab = win.bode
    tab._cfg = SimpleNamespace(simulate=True, mode="transfer")
    tab._on_point(_point())
    assert tab.readout.text() and tab.readout.toolTip()
    monkeypatch.setattr(tiepie_gui.SweepWorker, "start", lambda self: None)
    tab.simulate.setChecked(True)
    tab.start_sweep()
    assert tab.readout.text() == "" and tab.readout.toolTip() == ""
    tab._set_running(False)
    tab.worker = None


def test_ui18_3_the_row_follows_the_calibration_shown(app, win):
    tab = win.bode
    tab.simulate.setChecked(True)
    tab.mode.setCurrentText(tiepie_gui.MODE_STEREO)
    tab._cfg = SimpleNamespace(simulate=True, mode="stereo")
    tab.raw_results.clear()
    tab._on_point(_stereo(1e5))

    def row():
        return tab.readout.text().replace("\u00a0", " ")

    def agrees(cal):
        r = tab.results[-1]
        assert bool(r["calibrated"]) is cal
        assert f"CH1 {r['gain_db']:+.3f} dB  {r['phase_deg']:+.2f}°" in row()
        assert row().endswith("cal applied" if cal else "cal not applied")
        assert tab.readout.toolTip() == row()

    agrees(False)
    loop = [_point(f, gain_db=-0.2, phase_deg=-5.76, gain2_db=-0.2, phase2_deg=-5.76,
                   vout_pk=1.0, vout2_pk=1.0) for f in (1e3, 1e4, 1e5)]
    tab.cal[tab._cal_key("stereo", True)] = bode_cal.Calibration(
        "stereo", loop, 1.0, 12, simulated=True, probes=(1.0, 1.0))
    tab.apply_cal.setChecked(True)
    tab._calibration_context_changed()          # as after storing one
    agrees(True)
    tab.apply_cal.setChecked(False)
    agrees(False)
    tab.apply_cal.setChecked(True)
    agrees(True)
    tab.clear_calibration()
    agrees(False)


def test_ui18_5_square_key_sits_as_far_below_the_plots_as_on_xy(app, win):
    win.resize(1520, 860)
    win.show()

    def gap(tab, plots):
        win.tabs.setCurrentWidget(tab)
        pump(app, 0.2)
        return tab.key.mapTo(tab, QPoint(0, 0)).y() - (
            plots.mapTo(tab, QPoint(0, 0)).y() + plots.height())

    assert gap(win.step, win.step.pages) == gap(win.xy, win.xy.bot) >= 4
