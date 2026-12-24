"""Fifth review (2026-12), finding UI5-1: the one-line fixed-height cursor readouts of the
Bode and Square & stability tabs clipped the combined readout (several lines of cursors)
onto a second line. Bode has two lines reserved now, still of fixed height so the plots do
not move while a cursor is placed; Square & stability shows them on the key's line, smaller
or shorter where they would not fit. Simulation only; the HS3 is never opened."""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                     # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt                    # noqa: E402
from PySide6.QtTest import QTest                                  # noqa: E402
from PySide6.QtWidgets import QApplication                        # noqa: E402

import step_tab as st                                             # noqa: E402
import tiepie_gui                                                 # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _pt(plot, x, y):
    vp = plot.mapFromScene(plot.getPlotItem().vb.mapViewToScene(QPointF(x, y)))
    return QPoint(vp.x(), vp.y())


def _place(app, plot, a, b):
    vp = plot.viewport()
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, a)
    app.processEvents()
    QTest.mouseMove(vp, b)
    app.processEvents()
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, b)
    app.processEvents()


def _fits(label):
    """(text it needs at its width, height it has): the label must not clip its text."""
    return label.heightForWidth(label.width()), label.height()


def test_ui5_1_bode_two_lines_reserved(app):
    from PySide6.QtGui import QFont
    app.setFont(QFont("Segoe UI", 9))
    t = tiepie_gui.BodeTab()
    t.resize(1400, 800)
    t.show()
    for _ in range(5):
        app.processEvents()
    for p in t._plots:
        p.getPlotItem().vb.setXRange(1, 5, padding=0)
    t.gain_plot.getPlotItem().vb.setYRange(-20, 10, padding=0)
    t.phase_plot.getPlotItem().vb.setYRange(-180, 180, padding=0)
    t.mode.setCurrentText(tiepie_gui.MODE_STEREO)
    app.processEvents()
    g, ph = t.gain_plot, t.phase_plot
    t.ycur_btns[0].setChecked(True)
    _place(app, g, _pt(g, 2.5, -3), _pt(g, 2.5, 6))
    _place(app, ph, _pt(ph, 2.5, -90), _pt(ph, 2.5, 45))
    t.ycur_btns[1].setChecked(True)
    _place(app, g, _pt(g, 2.5, -3), _pt(g, 2.5, 6))      # CH2 on its own axis
    v2 = t.vb2[g]
    (_, _), (h0, h1) = v2.viewRange()
    a = v2.mapViewToScene(QPointF(2.5, h0 + .3 * (h1 - h0)))
    b = v2.mapViewToScene(QPointF(2.5, h0 + .7 * (h1 - h0)))
    _place(app, g, g.mapFromScene(a), g.mapFromScene(b))
    t.xcur_btn.setChecked(True)
    _place(app, ph, _pt(ph, 2.5, 0), _pt(ph, 3.7, 0))
    text = t.cursor_info.text()
    assert "CH1" in text and "CH2" in text and "f2/f1" in text     # all kinds on the line
    needed, have = _fits(t.cursor_info)
    assert needed > 22, "the combined readout should need a second line here"
    assert have >= needed, f"readout clipped: needs {needed} px, has {have} px"
    assert t.cursor_info.minimumHeight() == t.cursor_info.maximumHeight() == have
    t.close()


def test_ui5_1_step_readout_is_not_clipped(app):
    t = st.StepTab()
    t.resize(1300, 900)
    t.show()
    t.simulate.setChecked(True)
    t.averages.setValue(1)
    app.processEvents()
    t.start()
    t0 = time.time()
    while t.is_running() and time.time() - t0 < 90:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert t.result is not None
    top, bot = t.plots[0]
    top.getPlotItem().vb.setRange(xRange=(-1e-4, 9e-4), yRange=(-4, 4), padding=0)
    bot.getPlotItem().vb.setRange(xRange=(-1e-5, 5e-5), yRange=(-20, 140), padding=0)
    app.processEvents()
    t.ycur_btns[0].setChecked(True)
    _place(app, top, _pt(top, 4e-4, 2), _pt(top, 4e-4, -2))
    t.ycur_btns[1].setChecked(True)
    _place(app, top, _pt(top, 3e-4, 1), _pt(top, 3e-4, -1))
    t.xcur_btn.setChecked(True)
    vp = bot.viewport()
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, _pt(bot, 0.0, 50))
    app.processEvents()
    # while the X pair is placed, and with it placed: all three on one line, none cut off
    for x in (None, 2e-5):
        if x is not None:
            QTest.mouseMove(vp, _pt(bot, x, 50))
            app.processEvents()
            QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, _pt(bot, x, 50))
            app.processEvents()
        info = t.cursor_info
        assert all(s in info.text() for s in ("CH1", "CH2", "ΔV", "Δt")), info.text()
        assert "click to fix" in info.text() or "Y1" in info.toolTip()   # the rest: the tooltip
        need = info.sizeHint()
        assert need.width() <= info.width() <= t.key_row.width(), (need, info.size())
        assert need.height() <= info.height() == t.key_row.height(), (need, info.size())
    assert "1/Δt" in info.text()
    t.stop()
    t.close()
