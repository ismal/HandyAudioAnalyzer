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
    pump(app, 0.1)
    click(vpt(t.vb1, 4.0))
    click(vpt(t.vb1, -2.3))
    t.ycur_btns[1].setChecked(True)
    pump(app, 0.1)
    click(vpt(t.vb2, 1.5))
    click(vpt(t.vb2, -3.1))
    for b in t.cset.buttons:
        if not b.isChecked():
            b.setChecked(True)
            pump(app, 0.1)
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
    assert not ci.wordWrap()
    for w in (1100, 1280, 1340, 1400, 1520, 1800):
        win.resize(w, 860)
        pump(app, 0.2)
        need = ci.sizeHint()
        assert need.width() <= ci.width() and need.height() <= ci.height(), (w, need, ci.size())


@pytest.mark.parametrize("w", [1100, 1400, 1500, 1800])
def test_cursor_buttons_and_pairs_never_move_the_plot(app, win, w):
    """Clicking a cursor button took up to 45 px from the plot in windows narrower than about
    1540 px (room for a wrapped readout) and gave them back when it was switched off."""
    win.show()
    t = win.scope
    win.tabs.setCurrentWidget(t)
    win.resize(w, 860)
    pump(app, 0.3)
    before = t.plot.geometry()
    for on in (True, False):
        for b in t.cset.buttons:
            b.setChecked(on)
            pump(app, 0.05)
            assert t.plot.geometry() == before, (b.text(), on)
    _place_all_cursors(app, t)
    assert all(c.state == 2 for c in t.cursors)
    assert t.plot.geometry() == before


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


def test_sh11_2_wide_window_keeps_the_readout_at_its_base_height(app, win):
    """The readout is as high as the channel table beside it at every width, with a cursor on
    or not: no empty band between the table and the status bar."""
    win.show()
    t = win.scope
    win.tabs.setCurrentWidget(t)
    for w in (1300, 1700, 1920):
        win.resize(w, 900)
        pump(app, 0.3)
        for on in (True, False):
            t.ycur_btns[0].setChecked(on)
            pump(app, 0.1)
            assert t.cursor_info.height() == t.meas.sizeHint().height(), (w, on)


@pytest.mark.parametrize("k", [1.0, 10.0, 1000.0])
def test_cursor_readout_form_follows_the_width(app, k):
    """The widest values fit in the form chosen at every width down to the readout's minimum,
    in rows as high as the channel table's; a wide window shows everything at 13 px, and
    '(click to fix)' is the first thing to go."""
    t = scope_tab.ScopeTab()
    t.set_probe_factors((k, k))
    widest = t._widest_cursor_lines(k)
    seen = []
    for w in range(t.cursor_info.minimumWidth(), 760, 7):
        t._fit_cursor_form(w)
        rows = [t._cursor_row(s, t._cursor_form, h)
                for s, h in zip(widest, t._cursor_hint + t._cursor_hint[1:])]
        assert t._cursor_width(rows) <= w, (w, t._cursor_form)
        assert t._cursor_probe.sizeHint().height() == t.cursor_info.height(), (w, t._cursor_form)
        assert ("1/Δt" in rows[0]) and all("Y1" in r and "ΔV" in r for r in rows[1:])
        seen.append((scope_tab.READOUT_FORMS.index(t._cursor_form), t._cursor_hint))
    assert [i for i, _ in seen] == sorted((i for i, _ in seen), reverse=True)
    assert seen[-1] == (0, (True, True)) and (0, (False, False)) in seen
    t.deleteLater()


def _cell_chars(t, m, k=1.0):
    import re
    row = re.findall(r"<tr>(.*?)</tr>", t._meas_table(m, m, k))[1]
    return [len(re.sub("&nbsp;", " ", re.sub("<[^>]+>", "", c)))
            for c in re.findall(r"<td[^>]*>(.*?)</td>", row)]


@pytest.mark.parametrize("k", [1.0, 10.0])
def test_channel_table_columns_keep_their_width(app, k):
    """999.99 Hz → 1 kHz, 9.99 → 10.01 V, a '*' for too few periods, no values: every column
    keeps its width (in a monospaced font), so the columns never jump."""
    t = scope_tab.ScopeTab()
    base = dict(vpp=2.0273, vrms=0.7053, mean=0.0096, freq=999.99, over=False,
                partial=False)
    cases = [base, dict(base, freq=1000.0), dict(base, vpp=12.5 * k, mean=-9.99 * k),
             dict(base, freq=None, partial=True), dict(base, freq=1.234e6)]
    widths = {tuple(_cell_chars(t, m, k)[:5]) for m in cases}
    assert len(widths) == 1, widths
    t.deleteLater()


def test_cursor_readout_rows_follow_the_channel_table(app):
    """The time pair on the header row, each channel's pair on its own row: as many rows as
    the channel table, so no empty row under it."""
    t = scope_tab.ScopeTab()
    html = t._cursor_table(["X", "CH1", "CH2"])
    assert html.count("<tr>") == 3 and "<th>" not in html
    assert html.index("X") < html.index("CH1") < html.index("CH2")
    assert t._widest_cursor_lines()[0].startswith("<b>X</b>")
    t.deleteLater()
