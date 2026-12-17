"""Vertical axis titles sit next to their tick labels, and plots have a left margin."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pyqtgraph as pg                                               # noqa: E402
from PySide6.QtWidgets import QApplication                           # noqa: E402

import theme                                                         # noqa: E402


def _plot(width):
    app = QApplication.instance() or QApplication([])
    theme.install()
    w = pg.PlotWidget()
    w.resize(600, 400)
    pi = w.getPlotItem()
    pi.setLabel("left", "Level (dBV)")
    pi.showAxis("right")
    pi.setLabel("right", "Phase (°)")
    for side in ("left", "right"):
        pi.getAxis(side).setWidth(width)       # fixed, as the tabs do to line plots up
    pi.plot([1, 2, 3], [-120, -60, -40])
    w.show()
    for _ in range(5):
        app.processEvents()
        w.grab()                                # paints: tick text sizes are known
    return w, pi


def test_title_next_to_tick_labels():
    w, pi = _plot(90)                           # far wider than the tick labels need
    for side in ("left", "right"):
        ax = pi.getAxis(side)
        lab, wd = ax.label, ax.size().width()
        x, h = lab.pos().x(), lab.boundingRect().height()
        reach = max(0, ax.style["tickLength"]) + ax.style["tickTextOffset"][0] + ax.textWidth
        gap = (wd - reach) - (x + h) if side == "left" else x - reach
        assert abs(gap - theme.Y_LABEL_GAP) <= 1, (side, gap)
    w.close()


def test_title_never_beyond_the_axis():
    w, pi = _plot(30)                           # narrower than title + tick labels
    ax = pi.getAxis("left")
    assert ax.label.pos().x() >= 0
    w.close()


def test_left_margin():
    w, pi = _plot(60)
    assert pi.layout.getContentsMargins()[0] >= theme.PLOT_LEFT_MARGIN
    w.close()


def _pump(n=8, *widgets):
    app = QApplication.instance()
    for _ in range(n):
        app.processEvents()
        for w in widgets:
            w.grab()


def test_right_margin():
    w, pi = _plot(60)
    assert pi.layout.getContentsMargins()[2] >= theme.PLOT_RIGHT_MARGIN
    w.close()


def test_fixed_width_axis_shrinks_to_its_labels():
    """A 90 px axis with short labels: as wide as its tick labels and title need, plus
    AXIS_SPARE, so the title is AXIS_SPARE from the axis' outer edge (it sat ~30 px in)."""
    w, pi = _plot(90)
    _pump(8, w)
    for side in ("left", "right"):
        ax = pi.getAxis(side)
        need = theme._axis_need(ax)
        assert ax.size().width() == round(need + theme.AXIS_SPARE) < 90, side
        x, h = ax.label.pos().x(), ax.label.boundingRect().height()
        edge = x if side == "left" else ax.size().width() - (x + h)
        assert abs(edge - theme.AXIS_SPARE) <= 1, (side, edge)
    w.close()


def test_fixed_width_is_an_upper_bound():
    w, pi = _plot(30)                           # narrower than title + tick labels
    _pump(8, w)
    assert pi.getAxis("left").size().width() == 30
    w.close()


def test_stacked_plots_in_one_panel_line_up():
    """Two plots in one panel, one with wider tick labels: both get the wider width, so
    their axes line up; it follows the labels both ways."""
    from PySide6.QtWidgets import QVBoxLayout, QWidget
    app = QApplication.instance() or QApplication([])
    theme.install()
    panel = QWidget()
    lay = QVBoxLayout(panel)
    plots = []
    for ys in ([0.1, 0.5, 0.9], [-1800, -900, 0]):
        p = pg.PlotWidget()
        p.getPlotItem().setLabel("left", "Value")
        p.getAxis("left").setWidth(90)
        p.plot([1, 2, 3], ys)
        lay.addWidget(p)
        plots.append(p)
    panel.resize(600, 600)
    panel.show()
    _pump(10, *plots)
    axes = [p.getAxis("left") for p in plots]
    wide = round(max(theme._axis_need(a) for a in axes) + theme.AXIS_SPARE)
    assert [a.size().width() for a in axes] == [wide, wide] and wide < 90
    vb = [p.getPlotItem().getViewBox().mapToScene(0, 0).x() for p in plots]
    assert vb[0] == vb[1]
    plots[1].getPlotItem().clear()                # short labels again: both narrower
    plots[1].plot([1, 2, 3], [0.1, 0.5, 0.9])
    plots[1].getPlotItem().enableAutoRange()
    _pump(10, *plots)
    assert [a.size().width() for a in axes][0] == axes[1].size().width() < wide
    panel.close()
