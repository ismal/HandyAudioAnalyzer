"""Eleventh review, main window and Oscilloscope: a remembered settings file that is gone at
start-up is named in the status bar, as an unreadable one is (SH11-1); the scope's cursor
readout grows with a narrow window instead of cutting off 1/Δt, and the channel table is as
wide as ×10 / ×100 probe values need (SH11-2).
Simulation and fakes only; the HS3 is never opened, no dialog is shown, settings and
QSettings live in a temporary folder."""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                     # noqa: E402
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt         # noqa: E402
from PySide6.QtTest import QTest                                  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox   # noqa: E402

import scope_tab                                                  # noqa: E402
import settings_store                                             # noqa: E402
import tiepie_gui                                                 # noqa: E402

DIALOGS = []


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module", autouse=True)
def _redirect(tmp_path_factory):
    """Documents and QSettings in a temporary folder; no message box ever shown."""
    tmp = tmp_path_factory.mktemp("fix11shell")
    mp = pytest.MonkeyPatch()
    mp.setattr(settings_store, "_documents", lambda: str(tmp))
    mp.setattr(tiepie_gui, "QSettings",
               lambda *a, **k: QSettings(str(tmp / "q.ini"), QSettings.IniFormat))

    def record(*a, **k):
        DIALOGS.append(a)
        return QMessageBox.Ok
    for name in ("warning", "critical", "information"):
        mp.setattr(QMessageBox, name, staticmethod(record))
    mp.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Ok))
    yield tmp
    mp.undo()


def pump(app, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)


@pytest.fixture
def win(app):
    w = tiepie_gui.MainWindow()
    w._offer_save = lambda *a: True
    DIALOGS.clear()
    yield w
    w.stop_all()
    w.close()
    w.deleteLater()
    app.processEvents()


# ------------------------------------------------------------------ SH11-1
def test_sh11_1_missing_settings_file_at_start_is_named_in_the_status_bar(app, win,
                                                                          tmp_path):
    # remembered from the last session, then renamed, deleted or moved to OneDrive
    win.qsettings.setValue("settings_file", str(tmp_path / "amp_EL84.xml"))
    win.statusBar().clearMessage()
    win.restore_last_settings()
    msg = win.statusBar().currentMessage()
    assert "amp_EL84.xml" in msg and "not found" in msg, msg
    assert "defaults are used" in msg and "generator limit" in msg
    assert "default settings" in win.windowTitle()
    assert not DIALOGS                                # no dialog at start-up


def test_sh11_1_missing_file_warning_is_cleared_by_a_good_load(app, win, tmp_path):
    good = str(tmp_path / "good.xml")
    assert win._write(good)
    win.qsettings.setValue("settings_file", str(tmp_path / "gone.xml"))
    win.restore_last_settings()
    assert "not found" in win.statusBar().currentMessage()
    assert win.load_settings_file(good)
    assert "not found" not in win.statusBar().currentMessage()


def test_sh11_1_no_remembered_file_gives_no_message(app, win):
    win.qsettings.remove("settings_file")
    win.statusBar().clearMessage()
    win.restore_last_settings()
    assert win.statusBar().currentMessage() == ""


# ------------------------------------------------------------------ SH11-2
def _place_all_cursors(app, t):
    t.vb1.setYRange(-8, 8, padding=0)
    t.vb2.setYRange(-4, 4, padding=0)
    pump(app, 0.1)

    def vpt(vb, y, xf=0.5):
        sp = vb.mapViewToScene(QPointF(0, y))
        r = t.vb1.sceneBoundingRect()
        vp = t.plot.mapFromScene(QPointF(r.left() + r.width() * xf, sp.y()))
        return QPoint(vp.x(), vp.y())

    def click(p):
        QTest.mouseClick(t.plot.viewport(), Qt.LeftButton, Qt.NoModifier, p)
    t.ycur_btns[0].setChecked(True)
    click(vpt(t.vb1, 4.0))
    click(vpt(t.vb1, -2.3))
    t.ycur_btns[1].setChecked(True)
    click(vpt(t.vb2, 1.5))
    click(vpt(t.vb2, -3.1))
    for b in t.cset.buttons:
        if not b.isChecked():
            b.setChecked(True)
            click(vpt(t.vb1, 0.3, 0.3))
            click(vpt(t.vb1, 0.3, 0.71))
            pump(app, 0.05)
    pump(app, 0.2)


def test_sh11_2_cursor_readout_is_never_cut_off_in_a_narrow_window(app, win):
    win.show()
    t = win.scope
    win.tabs.setCurrentWidget(t)
    pump(app, 0.3)
    _place_all_cursors(app, t)
    ci = t.cursor_info
    assert "1/Δt" in ci.text()
    for w in (1100, 1280, 1340, 1400, 1520, 1800):
        win.resize(w, 860)
        pump(app, 0.2)
        assert ci.heightForWidth(ci.width()) <= ci.height(), (w, ci.width(), ci.height())


def test_sh11_2_placing_a_pair_does_not_move_the_plot(app, win):
    win.show()
    t = win.scope
    win.tabs.setCurrentWidget(t)
    win.resize(1300, 860)
    pump(app, 0.3)
    before = t.plot.height()
    _place_all_cursors(app, t)
    pump(app, 0.2)
    assert t.plot.height() == before


def _needed_width(t, m):
    lb = QLabel()
    lb.setTextFormat(t.meas.textFormat())
    lb.setStyleSheet(t.meas.styleSheet())
    lb.setText(t._meas_table(m, m))
    return lb.sizeHint().width()


@pytest.mark.parametrize("k", [1.0, 10.0, 100.0])
def test_sh11_2_channel_table_is_wide_enough_for_the_probe_factor(app, k):
    t = scope_tab.ScopeTab()
    t.set_probe_factors((k, k))
    worst = dict(vpp=159.9 * k, vrms=56.56 * k, mean=-79.9 * k, freq=None, over=True,
                 partial=True)
    assert _needed_width(t, worst) <= t.meas.width(), (k, t.meas.width())
    t.deleteLater()


def test_sh11_2_probe_change_keeps_the_shown_values(app):
    t = scope_tab.ScopeTab()
    m = dict(vpp=1.0, vrms=0.35, mean=0.0, freq=1000.0, over=False, partial=False)
    t.meas.setText(t._meas_table(m, False))
    shown = t.meas.text()
    t.set_probe_factors((10.0, 1.0))
    assert t.meas.text() == shown
    t.deleteLater()
