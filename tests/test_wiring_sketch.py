"""The drawn wiring sketches of the Amplifier tab (gain test) and the Output impedance tab
(injection, two loads): in their tabs, sized to fit, switching with the method, and drawn
in the theme's text and accent colours in both themes. Qt offscreen; no HS3."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                         # noqa: E402
from PySide6.QtGui import QPalette                                    # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel                    # noqa: E402

import amp_tab                                                        # noqa: E402
import impedance_tab                                                  # noqa: E402
import theme                                                          # noqa: E402
import wiring_sketch as ws                                            # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _theme_sandbox(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    monkeypatch.setattr(theme, "QSettings",
                        lambda *a, **k: QSettings(str(tmp_path / "q.ini"), QSettings.IniFormat))
    yield
    theme.apply("light")


def _colours(w):
    img = w.grab().toImage()
    return {img.pixelColor(x, y).rgb() & 0xFFFFFF
            for x in range(0, img.width(), 1) for y in range(0, img.height(), 2)}


def _near(cols, c, tol=40):
    r, g, b = c.red(), c.green(), c.blue()
    return any(abs(((v >> 16) & 255) - r) + abs(((v >> 8) & 255) - g) + abs((v & 255) - b)
               <= tol for v in cols)


@pytest.mark.parametrize("make", [ws.GainSketch, ws.ZoutSketch,
                                  lambda: (lambda s: (s.set_two_loads(True), s)[1])(
                                      ws.ZoutSketch())])
@pytest.mark.parametrize("name", ["light", "dark"])
def test_sketches_draw_in_theme_colours(app, make, name):
    theme.apply(name)
    w = make()
    w.resize(w.sizeHint())
    pal = w.palette()
    cols = _colours(w)
    assert _near(cols, pal.color(QPalette.WindowText))       # the amplifier's parts
    assert _near(cols, pal.color(QPalette.Link))             # the HS3's connections
    assert w.accessibleDescription() and w.toolTip() == w.accessibleDescription()


def test_amp_tab_uses_the_drawn_sketch(app):
    t = amp_tab.AmpTab()
    try:
        assert isinstance(t.sketch, ws.GainSketch)
        assert t.sketch.sizeHint().width() <= 340
        # no box-drawing text left
        assert not any("<pre" in lb.text() for lb in t.findChildren(QLabel))
    finally:
        t.close()


def test_zout_sketch_follows_the_method(app):
    t = impedance_tab.ZoutTab()
    try:
        assert isinstance(t.sketch, ws.ZoutSketch)
        assert t.sketch.sizeHint().width() <= 260               # the 300-px panel
        assert not t.sketch.two_loads and "through Rs" in t.sketch.toolTip()
        h_inject = t.sketch.sizeHint().height()
        t.method.setCurrentIndex(impedance_tab.TWO_LOADS)
        assert t.sketch.two_loads and "R1 (then R2)" in t.sketch.toolTip()
        assert t.sketch.sizeHint().height() < h_inject
        t.method.setCurrentIndex(0)
        assert not t.sketch.two_loads
        assert t.sketch.sizeHint().height() == h_inject
        assert not any("<pre" in lb.text() for lb in t.findChildren(QLabel))
    finally:
        t.close()
