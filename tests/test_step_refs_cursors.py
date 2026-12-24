"""Square & stability tab: two reference slots (each a whole result, shown on the plots of
its own mode) and the CH1 / CH2 Y-cursors and X-cursor on any of its plots."""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                        # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt                       # noqa: E402
from PySide6.QtTest import QTest                                     # noqa: E402
from PySide6.QtWidgets import QApplication                           # noqa: E402

import step_tab as st                                                # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def tab(app):
    t = st.StepTab()
    t.resize(1300, 900)
    t.show()
    t.simulate.setChecked(True)
    t.averages.setValue(1)
    app.processEvents()
    yield t
    t.stop()
    t.close()


def _run(app, tab):
    tab.start()
    t0 = time.time()
    while tab.is_running() and time.time() - t0 < 90:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert tab.result is not None


def _dashed(plot):
    return [it for it in plot.getPlotItem().items
            if hasattr(it, "opts") and it.opts.get("pen") is not None
            and pg_style(it) == Qt.DashLine]


def pg_style(item):
    import pyqtgraph as pg
    return pg.mkPen(item.opts["pen"]).style()


def test_two_reference_slots(app, tab):
    assert not tab.ref_slots[0].store_btn.isEnabled()          # nothing measured yet
    _run(app, tab)
    tab.ref_slots[0].store_btn.click()
    assert tab.ref_slots[0].data and "Square" in tab.ref_slots[0].show_box.text()
    tab.level.setValue(tab.level.value() / 2)
    _run(app, tab)
    tab.ref_slots[1].store_btn.click()
    _run(app, tab)
    top, bot = tab.plots[0]
    n_ch = len(tab.result["chans"])
    assert len(_dashed(top)) == 2 * n_ch                       # both references, every channel
    assert "Ref 1" in tab.key.text() and "Ref 2" in tab.key.text()
    tab.ref_slots[0].show_box.setChecked(False)
    assert len(_dashed(top)) == n_ch
    tab.mode.setCurrentIndex(2)                                # another mode: not shown there
    app.processEvents()
    assert not _dashed(tab.plots[2][0])
    assert not tab.ref_slots[0].store_btn.isEnabled()
    tab.mode.setCurrentIndex(0)
    tab.ref_slots[1].clear()
    assert not _dashed(top)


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


def test_cursors_in_both_square_plots(app, tab):
    _run(app, tab)
    top, bot = tab.plots[0]
    top.getPlotItem().vb.setRange(xRange=(-1e-4, 9e-4), yRange=(-4, 4), padding=0)
    bot.getPlotItem().vb.setRange(xRange=(-1e-5, 5e-5), yRange=(-20, 140), padding=0)
    app.processEvents()
    tab.ycur_btns[0].setChecked(True)
    _place(app, top, _pt(top, 4e-4, 2), _pt(top, 4e-4, -2))
    a, b = tab.ycursors[0][0].values()
    assert a == pytest.approx(2, abs=0.1) and b == pytest.approx(-2, abs=0.1)
    _place(app, bot, _pt(bot, 2e-5, 100), _pt(bot, 2e-5, 0))
    a, b = tab.ycursors[0][1].values()                         # the step plot, in %
    assert a == pytest.approx(100, abs=2) and b == pytest.approx(0, abs=2)
    assert "%" in tab.cursor_info.text() and " V" in tab.cursor_info.text()
    h = tab.key_row.height(), top.height(), bot.height()
    tab.xcur_btn.setChecked(True)
    _place(app, bot, _pt(bot, 0.0, 50), _pt(bot, 2e-5, 50))
    t1, t2 = tab.xcursors[1].values()
    assert t2 - t1 == pytest.approx(2e-5, rel=0.05)
    assert "1/Δt" in tab.cursor_info.text()
    app.processEvents()
    assert (tab.key_row.height(), top.height(), bot.height()) == h      # they did not move
    tab.mode.setCurrentIndex(1)                                # other plots: the pairs go
    app.processEvents()
    assert all(c.state == 0 for c in tab.cset.all_cursors())
    assert tab.ycur_btns[0].isChecked()


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("width", [1310, 1700])
def test_cursors_never_move_the_plots(app, tab, mode, width):
    """Switching a cursor on took a line (24 px) from the plots and gave it back when it was
    switched off: the values now stand beside the key, in a row of a fixed height, and both
    are readable with six pairs placed (the key without its explanations, those in the
    tooltip)."""
    tab.mode.setCurrentIndex(mode)
    tab.resize(width, 900)
    _run(app, tab)
    tab.ref_slots[0].store_btn.click()
    _run(app, tab)                             # a second result: the reference is shown
    plots, row = tab.plots[mode], tab.key_row

    def geometry():
        app.processEvents()
        app.processEvents()
        return [p.geometry() for p in plots] + [row.geometry()]

    def check():
        assert geometry() == before
        key, info = tab.key, tab.cursor_info
        if any(c.state for c in tab.cset.all_cursors()):
            assert info.isVisible() and info.sizeHint().width() <= info.width() <= row.width()
            assert info.sizeHint().height() <= row.height()
            assert key.geometry().right() < info.geometry().left()
            assert "CH1" in key.text()
        assert key.heightForWidth(key.width()) <= row.height()

    before, whole = geometry(), tab.key.text()
    assert "Ref 1" in whole and "Bottom" in whole and not tab.key.toolTip()
    placed = 0
    for b, xf, (y1, y2) in zip(tab.cset.buttons, (0.2, 0.35, 0.5), ((.3, .7), (.2, .8), (.5, .5))):
        b.setChecked(True)
        check()
        for p in plots:
            r = p.getPlotItem().vb.sceneBoundingRect()
            pts = [p.mapFromScene(QPointF(r.left() + r.width() * x, r.top() + r.height() * y))
                   for x, y in ((xf, y1), (xf if y1 != y2 else 0.7, y2))]
            pts = [QPoint(int(q.x()), int(q.y())) for q in pts]
            QTest.mouseClick(p.viewport(), Qt.LeftButton, Qt.NoModifier, pts[0])
            check()
            QTest.mouseMove(p.viewport(), pts[1])
            check()
            QTest.mouseClick(p.viewport(), Qt.LeftButton, Qt.NoModifier, pts[1])
            check()
            placed += 1
            assert sum(c.state == 2 for c in tab.cset.all_cursors()) == placed
            assert tab.cursor_info.text().count("<b") >= 2 * placed      # name and difference
    assert "Bottom" not in tab.key.text() and "Bottom" in tab.key.toolTip()
    for b in tab.cset.buttons:
        b.setChecked(False)
    check()
    assert tab.key.text() == whole and not tab.key.toolTip()
    assert not tab.cursor_info.isVisible()


def test_drag_draws_cursors_instead_of_panning(app, tab):
    _run(app, tab)
    top = tab.plots[0][0]
    vb = top.getPlotItem().vb
    vb.setRange(xRange=(-1e-4, 9e-4), yRange=(-4, 4), padding=0)
    app.processEvents()
    before = vb.viewRange()
    tab.ycur_btns[1].setChecked(True)
    vp = top.viewport()
    a, b = _pt(top, 3e-4, 1.0), _pt(top, 3e-4, -1.0)
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, a)
    for k in range(1, 11):
        QTest.mouseMove(vp, QPoint(a.x(), a.y() + (b.y() - a.y()) * k // 10))
        app.processEvents()
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, b)
    app.processEvents()
    c = tab.ycursors[1][0]
    assert c.state == 2
    assert [v for r in vb.viewRange() for v in r] == pytest.approx([v for r in before for v in r])
