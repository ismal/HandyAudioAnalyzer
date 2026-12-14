"""Bode tab cursors: CH1 / CH2 Y-cursors in the gain and the phase plot, the X-cursor
through both plots (shared frequency axis), as on the Oscilloscope tab."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                        # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt                       # noqa: E402
from PySide6.QtTest import QTest                                     # noqa: E402
from PySide6.QtWidgets import QApplication                           # noqa: E402

import plot_cursors                                                  # noqa: E402
import tiepie_gui                                                    # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def tab(app):
    t = tiepie_gui.BodeTab()
    t.resize(1200, 800)
    t.show()
    for _ in range(5):
        app.processEvents()
    for p in t._plots:
        p.getPlotItem().vb.setXRange(1, 5, padding=0)      # 10 Hz … 100 kHz
    t.gain_plot.getPlotItem().vb.setYRange(-20, 10, padding=0)
    t.phase_plot.getPlotItem().vb.setYRange(-180, 180, padding=0)
    app.processEvents()
    yield t
    t.close()


def _pt(plot, x, y):
    """Widget point of plot at view (x = log10 f, y) of its main view box."""
    sp = plot.getPlotItem().vb.mapViewToScene(QPointF(x, y))
    vp = plot.mapFromScene(sp)
    return QPoint(vp.x(), vp.y())


def _click(plot, pos):
    QTest.mouseClick(plot.viewport(), Qt.LeftButton, Qt.NoModifier, pos)
    QApplication.processEvents()


def _place(app, plot, a, b):
    _click(plot, a)
    QTest.mouseMove(plot.viewport(), b)
    app.processEvents()
    _click(plot, b)


def test_y_cursor_in_gain_and_phase_plot(app, tab):
    tab.ycur_btns[0].setChecked(True)
    g, ph = tab.gain_plot, tab.phase_plot
    _place(app, g, _pt(g, 2.5, -3), _pt(g, 2.5, 6))
    c = tab.ycursors[0][0]
    assert c.state == 2
    y1, y2 = c.values()
    assert y1 == pytest.approx(-3, abs=0.3) and y2 == pytest.approx(6, abs=0.3)
    assert tab.ycursors[0][1].state == 0                 # the phase pair is apart
    _place(app, ph, _pt(ph, 2.5, -90), _pt(ph, 2.5, 45))
    p1, p2 = tab.ycursors[0][1].values()
    assert p1 == pytest.approx(-90, abs=3) and p2 == pytest.approx(45, abs=3)
    text = tab.cursor_info.text()
    assert "dB" in text and "°" in text
    tab.ycur_btns[0].setChecked(False)
    assert tab.ycursors[0][0].state == 0 and tab.ycursors[0][1].state == 0


def test_x_cursor_runs_through_both_plots(app, tab):
    tab.xcur_btn.setChecked(True)
    g, ph = tab.gain_plot, tab.phase_plot
    _place(app, ph, _pt(ph, 2.0, 0), _pt(ph, 3.0, 0))      # 100 Hz and 1 kHz
    a, b = tab.xcursors[0], tab.xcursors[1]
    assert a.state == b.state == 2
    assert a.values() == pytest.approx(b.values())
    f1, f2 = (10 ** v for v in a.values())
    assert f1 == pytest.approx(100, rel=0.03) and f2 == pytest.approx(1000, rel=0.03)
    assert "f2/f1" in tab.cursor_info.text()
    assert tab.cursor_info.text().count("f2/f1") == 1      # one readout for the pair
    a.lines[1].setValue(3.30103)                          # dragging in one plot moves both
    assert b.lines[1].value() == pytest.approx(3.30103)
    assert a.lines[0].angle == 90


def test_ch2_cursor_on_its_own_axis_in_stereo(app, tab):
    assert not tab.ycur_btns[1].isEnabled()               # transfer mode: no CH2 trace
    tab.mode.setCurrentText(tiepie_gui.MODE_STEREO)
    app.processEvents()
    assert tab.ycur_btns[1].isEnabled()
    tab.ycur_btns[1].setChecked(True)
    g = tab.gain_plot
    _place(app, g, _pt(g, 2.0, 0), _pt(g, 2.0, 5))
    c = tab.ycursors[1][0]
    assert c.state == 2 and c.vb is tab.vb2[g]            # CH2's axis, its own scale
    tab.view.setCurrentIndex(tiepie_gui.VIEW_NORM)        # CH2 on the main axes now
    app.processEvents()
    assert c.state == 0 and tab.ycur_btns[1].isChecked()
    _place(app, g, _pt(g, 2.0, 0), _pt(g, 2.0, 5))
    assert c.vb is g.getPlotItem().vb
    tab.mode.setCurrentText(tiepie_gui.MODE_TRANSFER)
    app.processEvents()
    assert not tab.ycur_btns[1].isChecked() and c.state == 0


def test_fmt_ratio():
    assert plot_cursors.fmt_ratio(2.0) == "×2 (+1.00 oct)"
    assert plot_cursors.fmt_ratio(0.5) == "×0.5 (-1.00 oct)"


def test_readout_colours_follow_a_theme_switch(app, tab):
    import theme
    theme.apply("dark")
    try:
        tab.ycur_btns[0].setChecked(True)
        tab.ycursors[0][0].begin(-3.0)
        assert "#f2c94c" in tab.cursor_info.text()          # CH1 in the dark theme
        theme.apply("light")
        assert "#1f77b4" in tab.cursor_info.text()
    finally:
        theme.apply("light")


def test_stereo_sweep_above_nyquist_is_refused_at_start(app, tab, monkeypatch):
    """Review BODE-R1: stereo at 16 bit above 97.7 kHz cannot measure the phase; the start
    says so instead of the sweep failing on the way."""
    from PySide6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: shown.append(a[2]))
    tab.simulate.setChecked(True)
    tab.mode.setCurrentText(tiepie_gui.MODE_STEREO)
    tab.resolution.setCurrentText("16")
    tab.fstart.setText("1k")
    tab.fstop.setText("200k")
    tab.start_sweep()
    assert shown and "half the sample rate" in shown[0] and tab.worker is None
    cfg = tab._read_settings()
    cfg.mode = "transfer"
    assert "aliasing" in tab._nyquist_note(cfg)
    cfg.fstop = 50e3
    assert tab._nyquist_note(cfg) == ""


def test_cursor_values_win_over_the_nearest_point_hover(app, tab):
    """Review BOD5-1: the nearest-point hover shares the cursor line. While a cursor has
    values they stay on the line with the mouse over the plot (placing one keeps it there),
    and clearing the cursors gives the line back to the hover, never leaving old values -
    also when the last mouse move was inside the plot (leaving it quickly to click a
    button sends no move outside it)."""
    import re
    tab.results = [dict(freq_hz=f, gain_db=-1.0, phase_deg=-10.0)
                   for f in (10, 100, 1000, 10000, 100000)]
    g = tab.gain_plot
    text = lambda: re.sub("<[^>]+>", "", tab.cursor_info.text()).replace("&nbsp;", " ")

    def hover(pt):                     # what a mouse move over the plot sends
        g.scene().sigMouseMoved.emit(g.mapToScene(pt))
        app.processEvents()

    a, b = _pt(g, 2.5, -3), _pt(g, 2.5, 6)
    hover(a)
    assert text().startswith("Nearest point")            # no cursor: the hover has the line
    tab.ycur_btns[0].setChecked(True)
    hover(a)
    assert text().startswith("Nearest point")            # armed, nothing placed yet
    _click(g, a)
    hover(b)
    assert "CH1 Y1" in text() and "click to fix" in text()   # placing: the values show
    _click(g, b)
    hover(b)
    assert "CH1 Y1" in text() and "Nearest point" not in text()
    hover(QPoint(-50, -50))                              # the mouse leaves the plot
    assert "CH1 Y1" in text()

    hover(b)                                             # last move inside the plot, then
    tab.ycur_btns[0].setChecked(False)                   # the button is clicked off
    app.processEvents()
    assert "CH1" not in text() and text().startswith("Nearest point")

    tab.ycur_btns[0].setChecked(True)                    # cleared by a view change
    _place(app, g, a, b)
    hover(b)
    assert "CH1 Y1" in text()
    tab.view.setCurrentIndex(1)
    app.processEvents()
    assert "CH1" not in text()
