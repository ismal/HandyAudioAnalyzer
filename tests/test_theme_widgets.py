"""Progress-bar text in two colours, the dark theme's selected tab orange and bold."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtGui import QColor                                     # noqa: E402
from PySide6.QtWidgets import QApplication, QProgressBar             # noqa: E402

import theme                                                         # noqa: E402


def _bar(value, th):
    app = QApplication.instance() or QApplication([])
    theme.apply(th)
    b = QProgressBar()
    b.setRange(0, 100)
    b.setValue(value)
    b.setFixedSize(200, 24)
    b.show()
    app.processEvents()
    return b, b.grab().toImage()


def _has(img, colour, x0, x1, tol=60):
    """A pixel near `colour` in columns x0..x1 (the text strokes)."""
    c = QColor(colour)
    for x in range(x0, x1):
        for y in range(4, img.height() - 4):
            p = img.pixelColor(x, y)
            if abs(p.red() - c.red()) + abs(p.green() - c.green()) + abs(p.blue() - c.blue()) < tol:
                return True
    return False


def test_dark_theme_full_bar_has_dark_text():
    b, img = _bar(100, "dark")
    try:
        assert _has(img, theme.DARK["highlight_text"], 80, 120)     # dark text on the chunk
        assert not _has(img, theme.DARK["text"], 80, 120, tol=40)  # no light text there
    finally:
        theme.apply("light")


def test_dark_theme_empty_bar_has_light_text():
    b, img = _bar(0, "dark")
    try:
        assert _has(img, theme.DARK["text"], 80, 120)
    finally:
        theme.apply("light")


def test_selected_tab_orange_bold_only_in_dark():
    QApplication.instance() or QApplication([])
    dark, light = theme._app_css(theme.DARK), theme._app_css(theme.LIGHT)
    sel = lambda css: css[css.index("QTabBar::tab:selected"):].split("}")[0]
    assert "#F5A623" in sel(dark) and "font-weight:bold" in sel(dark)
    assert "#F5A623" not in sel(light) and "bold" not in sel(light)


def test_dark_tab_titles_brighter_than_muted_not_white():
    QApplication.instance() or QApplication([])
    tab = lambda t: theme._app_css(t).split("QTabBar::tab {")[1].split("}")[0]
    grey = lambda c: theme.QColor(c).lightness()
    dark = theme.DARK
    assert f"color:{dark['tab']};" in tab(dark)
    assert grey(dark["muted"]) + 20 < grey(dark["tab"]) < grey(dark["text"]) - 20
    assert f"color:{theme.LIGHT['muted']};" in tab(theme.LIGHT)          # unchanged
