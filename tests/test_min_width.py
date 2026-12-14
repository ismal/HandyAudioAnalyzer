"""The main window can be made narrow: reference-slot labels shorten with "…" instead of
setting the window's minimum width, also after a long reference name is stored."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# The offscreen platform has no fonts of its own on Windows: without the Windows font
# folder Segoe UI metrics are missing and the window measures 1914 px instead of 1390 px
# (review TEST5-1). Set before any QApplication exists.
if sys.platform == "win32" and os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                        # noqa: E402
from PySide6.QtGui import QFont                                      # noqa: E402
from PySide6.QtWidgets import QApplication                           # noqa: E402

from ref_slot import ChannelRefSlot, ElidedCheckBox                  # noqa: E402

MAX_MIN_WIDTH = 1420          # was 1622 (the Bode tab's four slots and the cursor buttons)


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    a.setFont(QFont("Segoe UI", 9))
    return a


def test_window_minimum_width(app, tmp_path, monkeypatch):
    import tiepie_gui
    w = tiepie_gui.MainWindow()
    try:
        w.show()
        app.processEvents()
        assert w.minimumSizeHint().width() <= MAX_MIN_WIDTH
        step = w.step                                   # a long stored name: no wider
        before = step.minimumSizeHint().width()
        step.ref_slots[0].data = {"name": "Square 1 kHz, 8 Ω ∥ 2.2 µF, half level · 13:42:57"}
        step.ref_slots[0]._refresh()
        app.processEvents()
        assert step.minimumSizeHint().width() <= before
    finally:
        w.close()


def test_elided_label_keeps_its_text(app):
    b = ElidedCheckBox("Ref 1 · Square 1 kHz, 8 Ω ∥ 2.2 µF · 13:42:57")
    b.setToolTip("stored at half level")
    b.resize(90, 20)
    b.show()
    app.processEvents()
    assert b.text().startswith("Ref 1 · Square")              # the whole name for the code
    from PySide6.QtWidgets import QCheckBox
    shown = QCheckBox.text(b)
    assert shown.endswith("…") and len(shown) < len(b.text())
    assert b.text() in b.toolTip() and "half level" in b.toolTip()
    b.resize(800, 20)
    app.processEvents()
    assert QCheckBox.text(b) == b.text()
    assert b.toolTip() == "stored at half level"
    b.close()


def test_slot_minimum_does_not_follow_the_name(app):
    s = ChannelRefSlot(0, lambda ch: None, lambda: None, label="Ref 1")
    empty = s.minimumSizeHint().width()
    s.data = {"name": "a very long reference name " * 4}
    s._refresh()
    assert s.minimumSizeHint().width() == empty
