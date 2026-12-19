"""Oscilloscope Y-cursors: click, move, click places two lines on a channel's axis and
shows the levels and their difference; one pair per channel, removed with the button."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                        # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt                       # noqa: E402
from PySide6.QtTest import QTest                                     # noqa: E402
from PySide6.QtWidgets import QApplication                           # noqa: E402

import plot_cursors                                                   # noqa: E402
import scope_tab                                                     # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def tab(app):
    t = scope_tab.ScopeTab()
    t.resize(1100, 700)
    t.show()
    for _ in range(5):
        app.processEvents()
    t.vb1.setYRange(-8, 8, padding=0)
    t.vb2.setYRange(-4, 4, padding=0)                  # CH2 on another scale
    app.processEvents()
    yield t
    t.close()


def _view_pt(t, vb, y):
    """Widget point in the middle of the plot at level y of view box vb."""
    sp = vb.mapViewToScene(QPointF(0, y))
    x = t.vb1.sceneBoundingRect().center().x()
    vp = t.plot.mapFromScene(QPointF(x, sp.y()))
    return QPoint(vp.x(), vp.y())


def _click(t, p):
    QTest.mouseClick(t.plot.viewport(), Qt.LeftButton, Qt.NoModifier, p)


def test_click_move_click_on_ch1(app, tab):
    tab.ycur_btns[0].setChecked(True)
    app.processEvents()                # the readout's room is reserved when a cursor is on
    _click(tab, _view_pt(tab, tab.vb1, 4.0))
    QTest.mouseMove(tab.plot.viewport(), _view_pt(tab, tab.vb1, -2.0))
    app.processEvents()
    cur = tab.ycursors[0]
    assert cur.state == 1                               # second line follows the mouse
    assert cur.values()[1] == pytest.approx(-2.0, abs=0.1)
    _click(tab, _view_pt(tab, tab.vb1, -2.0))
    assert cur.state == 2
    y1, y2 = cur.values()
    assert y1 == pytest.approx(4.0, abs=0.1) and y2 == pytest.approx(-2.0, abs=0.1)
    assert "ΔV" in tab.cursor_info.text() and "CH1" in tab.cursor_info.text()
    QTest.mouseMove(tab.plot.viewport(), _view_pt(tab, tab.vb1, 6.0))
    app.processEvents()
    assert cur.values()[1] == pytest.approx(-2.0, abs=0.1)   # fixed: no longer follows


def test_ch2_uses_its_own_axis_and_both_pairs_stay(app, tab):
    tab.ycur_btns[0].setChecked(True)
    app.processEvents()
    _click(tab, _view_pt(tab, tab.vb1, 4.0))
    _click(tab, _view_pt(tab, tab.vb1, 2.0))
    tab.ycur_btns[1].setChecked(True)                   # now clicks place CH2's pair
    _click(tab, _view_pt(tab, tab.vb2, 1.5))   # 1.0 would be on CH1's 2 V line: a drag
    _click(tab, _view_pt(tab, tab.vb2, -3.0))
    assert tab.ycursors[0].state == 2 and tab.ycursors[1].state == 2
    y1, y2 = tab.ycursors[1].values()                   # in CH2's ±4 V scale, not CH1's
    assert y1 == pytest.approx(1.5, abs=0.06) and y2 == pytest.approx(-3.0, abs=0.06)
    assert tab.ycursors[1].lines[0].getViewBox() is tab.vb2
    tab.ycur_btns[0].setChecked(False)                  # removes CH1's lines only
    assert tab.ycursors[0].state == 0 and tab.ycursors[1].state == 2
    assert tab.ycursors[0].lines[0].scene() is None
    assert "CH1" not in tab.cursor_info.text() and "CH2" in tab.cursor_info.text()


def test_drag_places_a_pair(app, tab):
    tab.ycur_btns[0].setChecked(True)

    class Drag:
        def __init__(self, start, now, first, last):
            self.s, self.n, self.f, self.l = start, now, first, last

        def isStart(self):
            return self.f

        def isFinish(self):
            return self.l

        def buttonDownScenePos(self):
            return self.s

        def scenePos(self):
            return self.n

    sc = lambda y: tab.vb1.mapViewToScene(QPointF(0, y))
    assert tab._cursor_drag(Drag(sc(3), sc(3), True, False))
    assert tab._cursor_drag(Drag(sc(3), sc(-1), False, False))
    assert tab.ycursors[0].state == 1
    assert tab._cursor_drag(Drag(sc(3), sc(-1.5), False, True))
    y1, y2 = tab.ycursors[0].values()
    assert tab.ycursors[0].state == 2
    assert y1 == pytest.approx(3) and y2 == pytest.approx(-1.5)


def test_no_cursor_without_button(app, tab):
    _click(tab, _view_pt(tab, tab.vb1, 4.0))
    assert all(c.state == 0 for c in tab.ycursors)
    assert tab._cursor_drag(None) is False              # the plot pans as before


def test_fmt_volt():
    assert plot_cursors.fmt_volt(0.5) == "+500.0 mV"
    assert plot_cursors.fmt_volt(-2.25) == "-2.250 V"
    assert plot_cursors.fmt_volt(1.5, signed=False) == "1.500 V"


def test_arrow_joins_the_lines_with_the_delta(app, tab):
    tab.ycur_btns[1].setChecked(True)
    _click(tab, _view_pt(tab, tab.vb2, 2.5))
    _click(tab, _view_pt(tab, tab.vb2, -1.5))
    cur = tab.ycursors[1]
    y1, y2 = cur.values()
    xs, ys = cur.arrow.getData()
    assert list(ys) == [max(y1, y2), min(y1, y2)] and xs[0] == xs[1]
    (x0, x1), _ = tab.vb2.viewRange()
    assert xs[0] == pytest.approx(x0 + 0.86 * (x1 - x0))          # CH2 near the right edge
    assert "ΔV" in cur.delta.toPlainText()
    assert cur.lines[0].pen.style() == Qt.DotLine
    tab.ycur_btns[1].setChecked(False)
    assert cur.arrow.scene() is None and cur.delta.scene() is None


def test_dragged_line_keeps_the_channel_colour_in_dark_theme(app):
    import theme
    theme.apply("dark")
    try:
        t = scope_tab.ScopeTab()
        ln = t.ycursors[0].lines[0]
        want = theme.map_color(scope_tab.CH_COLORS[0])
        assert ln.hoverPen.color().name() == want.lower()          # not the light-theme blue
        theme.apply("light")                       # switched while no pair is placed
        t.ycursors[0].begin(1.0)
        assert ln.hoverPen.color().name() == scope_tab.CH_COLORS[0]
        assert ln.pen.color().name() == scope_tab.CH_COLORS[0]
    finally:
        theme.apply("light")


def _view_x(t, x):
    sp = t.vb1.mapViewToScene(QPointF(x, 0))
    vp = t.plot.mapFromScene(QPointF(sp.x(), t.vb1.sceneBoundingRect().center().y()))
    return QPoint(vp.x(), vp.y())


def test_x_cursor_time_difference_and_frequency(app, tab):
    (x0, x1), _ = tab.vb1.viewRange()
    a, b = x0 + 0.3 * (x1 - x0), x0 + 0.7 * (x1 - x0)
    tab.xcur_btn.setChecked(True)
    assert tab._armed == 2
    _click(tab, _view_x(tab, a))                        # at mid height: on the trigger line,
    QTest.mouseMove(tab.plot.viewport(), _view_x(tab, b))   # which must not block it
    app.processEvents()
    assert tab.xcursor.state == 1
    _click(tab, _view_x(tab, b))
    t1, t2 = tab.xcursor.values()
    px = (x1 - x0) / tab.vb1.width()                    # one pixel in seconds
    assert t1 == pytest.approx(a, abs=2 * px) and t2 == pytest.approx(b, abs=2 * px)
    assert tab.xcursor.lines[0].angle == 90
    text = tab.cursor_info.text()
    assert "Δt" in text and "1/Δt" in text
    xs, ys = tab.xcursor.arrow.getData()
    assert ys[0] == ys[1] and list(xs) == [min(t1, t2), max(t1, t2)]
    tab.xcur_btn.setChecked(False)
    assert tab.xcursor.state == 0 and tab._armed is None


def test_x_cursor_is_white_in_dark_theme(app):
    import theme
    theme.apply("dark")
    try:
        t = scope_tab.ScopeTab()
        t.xcursor.begin(0.0)
        assert t.xcursor.lines[0].pen.color().name() == "#ffffff"
        assert t.xcursor.lines[0].hoverPen.color().name() == "#ffffff"
    finally:
        theme.apply("light")


def test_last_switched_on_cursor_is_armed(app, tab):
    tab.ycur_btns[0].setChecked(True)
    tab.xcur_btn.setChecked(True)
    tab.ycur_btns[1].setChecked(True)
    assert tab._armed == 1
    tab.ycur_btns[1].setChecked(False)
    assert tab._armed == 2                              # back to the X-cursor
    tab.xcur_btn.setChecked(False)
    assert tab._armed == 0


def test_fmt_dt():
    assert plot_cursors.fmt_dt(0) == "0 s"
    assert plot_cursors.fmt_dt(2.5e-3) == "2.5 ms"
