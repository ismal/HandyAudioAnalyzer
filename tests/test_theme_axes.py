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
