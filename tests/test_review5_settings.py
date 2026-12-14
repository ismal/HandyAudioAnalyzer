"""Fifth review (2026-12), finding SH5-1: a huge integer or an infinite float in a settings
XML raised OverflowError, which load() did not catch per parameter, so the rest of the
load was skipped. Now it is a problem note like any other invalid value, and a too-large
number is limited to the widget's range with a note. Qt only; no HS3."""
import os
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                     # noqa: E402
from PySide6.QtWidgets import (QApplication, QDoubleSpinBox, QFormLayout,  # noqa: E402
                               QSpinBox, QTabWidget, QVBoxLayout, QWidget)

import settings_store                                             # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class FakeWindow(QWidget):
    """What settings_store.save/load need: a tab with a few input widgets."""

    def __init__(self):
        super().__init__()
        from scope_tab import ValueSlider
        self.tabs = QTabWidget(self)
        lay = QVBoxLayout(self)
        lay.addWidget(self.tabs)
        tab = QWidget()
        form = QFormLayout(tab)
        self.points = QSpinBox()                     # the Bode tab's Points
        self.points.setRange(1, 100)
        self.points.setValue(9)
        self.rated = QDoubleSpinBox()                # the Amplifier tab's Rated power
        self.rated.setRange(0, 100)
        self.rated.setValue(20.0)
        self.gen_amp = ValueSlider(0.0, 12.0, "{:.2f} V pk")   # kind "float" (a slider)
        self.gen_amp.setValue(1.0)
        self.sentinel = QSpinBox()                   # a later parameter: must still load
        self.sentinel.setRange(1, 10)
        self.sentinel.setValue(5)
        form.addRow("points", self.points)
        form.addRow("rated", self.rated)
        form.addRow("gen_amp", self.gen_amp)
        form.addRow("sentinel", self.sentinel)
        # settings_store reads the tab's own attributes (as on the real MainWindow tabs)
        for name in ("points", "rated", "gen_amp", "sentinel"):
            setattr(tab, name, getattr(self, name))
        self.tabs.addTab(tab, "Test")
        self.resize(900, 600)


def _baseline(tmp_path, win):
    path = str(tmp_path / "base.xml")
    settings_store.save(win, path)
    return path


def _load_with(tmp_path, win, base, edits, win_attr=None):
    """Load a copy of `base` with some param texts replaced ({(name): text})."""
    tree = ET.parse(base)
    root = tree.getroot()
    tab = root.find("tab")
    for p in tab.findall("param"):
        if p.get("name") in edits:
            p.text = edits[p.get("name")]
    if win_attr:
        for k, v in win_attr.items():
            root.find("window").set(k, v)
    path = str(tmp_path / "bad.xml")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return settings_store.load(win, path)


def test_huge_integer_is_limited_and_the_rest_loads(app, tmp_path):
    w = FakeWindow()
    base = _baseline(tmp_path, w)
    w.points.setValue(9)
    w.sentinel.setValue(5)
    probs = _load_with(tmp_path, w, base, {"points": "9999999999", "sentinel": "4"})
    assert w.points.value() == 100                   # limited to its range, with a note
    assert len(probs) == 1 and "outside 1 … 100" in probs[0] and "set to 100" in probs[0]
    assert w.sentinel.value() == 4                   # the parameters after it were loaded
    probs = _load_with(tmp_path, w, base, {"points": "1" + "0" * 29})
    assert w.points.value() == 100
    assert len(probs) == 1 and "e+29 is outside 1 … 100" in probs[0]
    w.close()


@pytest.mark.parametrize("text", ["inf", "-inf", "nan", "1e999", "1" * 5000])
def test_infinite_numbers_are_not_valid_values(app, tmp_path, text):
    w = FakeWindow()
    base = _baseline(tmp_path, w)
    w.points.setValue(9)
    w.sentinel.setValue(5)
    probs = _load_with(tmp_path, w, base, {"points": text, "sentinel": "4"})
    assert w.points.value() == 9                     # unchanged
    assert len(probs) == 1 and "is not a valid value" in probs[0]
    assert w.sentinel.value() == 4
    # a float spin box: "nan" used to be silently clamped to its maximum, no note
    w.rated.setValue(20.0)
    probs = _load_with(tmp_path, w, base, {"rated": text, "sentinel": "4"})
    assert w.rated.value() == 20.0
    assert len(probs) == 1 and "is not a valid value" in probs[0]
    assert w.sentinel.value() == 4
    # a slider (kind float): setValue(inf) raised OverflowError before
    w.gen_amp.setValue(1.0)
    probs = _load_with(tmp_path, w, base, {"gen_amp": text if text != "1" * 5000 else "inf",
                                        "sentinel": "4"})
    assert w.gen_amp.value() == pytest.approx(1.0)
    assert len(probs) == 1 and "is not a valid value" in probs[0]
    assert w.sentinel.value() == 4
    w.close()


def test_bad_window_size_does_not_stop_the_load(app, tmp_path):
    w = FakeWindow()
    base = _baseline(tmp_path, w)
    w.sentinel.setValue(5)
    probs = _load_with(tmp_path, w, base, {"sentinel": "4"}, {"width": "9999999999"})
    assert probs == []
    assert w.sentinel.value() == 4
    assert w.width() == 900                          # unchanged by the impossible size
    w.close()


def test_ordinary_bad_value_still_a_note(app, tmp_path):
    w = FakeWindow()
    base = _baseline(tmp_path, w)
    w.points.setValue(9)
    probs = _load_with(tmp_path, w, base, {"points": "abc", "sentinel": "4"})
    assert w.points.value() == 9
    assert len(probs) == 1 and "is not a valid value" in probs[0]
    assert w.sentinel.value() == 4
    w.close()
