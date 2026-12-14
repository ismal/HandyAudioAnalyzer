"""Regression tests for the shared-foundation findings of the fourth review
(SH4-1 … SH4-4)."""

import os
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                        # noqa: E402
from PySide6.QtGui import QColor, QValidator                         # noqa: E402
from PySide6.QtWidgets import QApplication, QCheckBox, QSpinBox, QWidget  # noqa: E402

import levels                                                        # noqa: E402
import theme                                                         # noqa: E402
from ref_slot import ElidedCheckBox                                  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _levels_state():
    levels.configure(load=8.0, unit="W")
    yield
    levels.configure(load=8.0, unit="W")


# --------------------------------------------------------------------------- SH4-1
class _Tabs:
    def __init__(self, title, tab):
        self._items = [(title, tab)]

    def count(self):
        return len(self._items)

    def tabText(self, i):
        return self._items[i][0]

    def widget(self, i):
        return self._items[i][1]

    def currentIndex(self):
        return 0

    def setCurrentIndex(self, _i):
        pass


class _Window:
    def __init__(self, tab):
        self.tabs = _Tabs("THD vs power", tab)
        self.seq = None

    def width(self):
        return 800

    def height(self):
        return 600

    def resize(self, _w, _h):
        pass


def _show_tab():
    """A tab-like object with the dict of Show checkboxes the power / freq tabs keep."""
    tab = QWidget()
    tab.show_q = {key: QCheckBox(key) for key in ("thd", "thd_n", "h2", "h3")}
    tab.show_q["thd"].setChecked(True)
    tab.show_q["h2"].setChecked(True)
    tab.averages = QSpinBox()
    tab.averages.setRange(1, 100)
    tab.averages.setValue(8)
    return tab


def test_dict_valued_widgets_are_saved_and_loaded(app, tmp_path):
    """SH4-1: the Show checkboxes in a dict were not in a settings file at all."""
    import settings_store
    tab = _show_tab()
    win = _Window(tab)
    path = str(tmp_path / "show.xml")
    settings_store.save(win, path)

    names = {p.get("name") for p in ET.parse(path).getroot().find("tab").findall("param")}
    assert {"show_q[thd]", "show_q[thd_n]", "show_q[h2]", "show_q[h3]"} <= names

    for box in tab.show_q.values():
        box.setChecked(False)
    tab.averages.setValue(3)
    assert settings_store.load(win, path) == []
    assert tab.show_q["thd"].isChecked() and tab.show_q["h2"].isChecked()
    assert not tab.show_q["thd_n"].isChecked() and not tab.show_q["h3"].isChecked()
    assert tab.averages.value() == 8


def test_old_settings_file_without_the_dict_entries_still_loads(app, tmp_path):
    """A file written before this fix (no show_q entries) stays usable."""
    import settings_store
    tab = _show_tab()
    win = _Window(tab)
    path = str(tmp_path / "old.xml")
    settings_store.save(win, path)

    root = ET.parse(path).getroot()
    el = root.find("tab")
    for p in el.findall("param"):
        if p.get("name", "").startswith("show_q["):
            el.remove(p)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)

    for box in tab.show_q.values():
        box.setChecked(False)
    tab.averages.setValue(3)
    assert settings_store.load(win, path) == []
    assert tab.averages.value() == 8            # the ordinary settings still apply
    assert not any(box.isChecked() for box in tab.show_q.values())   # absent: left alone


# --------------------------------------------------------------------------- SH4-2
@pytest.mark.parametrize("text", ["4 V RMS", "4 v rms", "4 VRMS", "4 Vrms", "4 V rms"])
def test_parse_level_accepts_rms_in_any_case(text):
    assert levels.parse_level(text, "W", 8.0) == pytest.approx(2.0)


def test_power_spin_accepts_upper_case_rms(app):
    box = levels.PowerSpin()
    box.setRange(0, 100)
    box.setValue(1.0)
    text = "4 V RMS"
    assert box.validate(text, len(text))[0] == QValidator.Acceptable
    assert box.valueFromText(text) == pytest.approx(2.0)


@pytest.mark.parametrize("text,state", [
    ("4 A", QValidator.Invalid),          # complete number, unknown unit: not a typo in progress
    ("4 Vx", QValidator.Invalid),
    ("4 Vr", QValidator.Intermediate),    # still typing "Vrms"
    ("12 d", QValidator.Intermediate),    # still typing "dBV" / "dBu"
])
def test_complete_number_with_an_unknown_unit_is_invalid(app, text, state):
    box = levels.PowerSpin()
    box.setRange(0, 100)
    box.setValue(1.0)
    assert box.validate(text, len(text))[0] == state


# --------------------------------------------------------------------------- SH4-3
def test_user_white_foreground_stays_white_in_dark(app):
    theme.apply("dark")
    try:
        assert theme.map_qcolor(QColor("#ffffff")).name() == "#ffffff"
        assert theme.map_pen("#ffffff").color().name() == "#ffffff"
        assert theme.map_brush("#ffffff").color().name() == "#ffffff"
        # the oscilloscope X-cursor mapping (dark grey -> white) still works
        assert theme.map_qcolor(QColor("#202020")).name() == "#ffffff"
    finally:
        theme.apply("light")


def test_css_white_background_is_still_the_dark_plot(app):
    theme.apply("dark")
    try:
        assert theme.DARK["plot"].lower() == "#12161b"
        assert "background: #12161b" in theme.map_css(
            "QPushButton { background: #ffffff; }").lower()
        assert "background: #12161b" in theme.map_css(
            "QPushButton { background: white; }").lower()
        # black text still maps to the dark theme's text colour
        assert "#d8dee6" in theme.map_css("QLabel { color: #000000; }")
    finally:
        theme.apply("light")


# --------------------------------------------------------------------------- SH4-4
@pytest.mark.parametrize("text", ["", "x"])
def test_elided_checkbox_minimum_never_exceeds_size_hint(app, text):
    box = ElidedCheckBox(text)
    hint, minimum = box.sizeHint(), box.minimumSizeHint()
    assert minimum.width() <= hint.width(), (text, minimum.width(), hint.width())
    assert minimum.height() <= hint.height()
