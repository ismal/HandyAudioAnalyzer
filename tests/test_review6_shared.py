"""Regression tests for the sixth review's shared-foundation findings (SH6-1 … SH6-10).
Simulation only; the HS3 is never opened."""
import math
import os
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32" and os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                        # noqa: E402
from PySide6.QtCore import Qt                                        # noqa: E402
from PySide6.QtGui import QColor, QValidator                         # noqa: E402
from PySide6.QtTest import QTest                                     # noqa: E402
from PySide6.QtWidgets import (QApplication, QComboBox, QLabel,       # noqa: E402
                               QLineEdit, QTabWidget, QVBoxLayout, QWidget)

import levels                                                        # noqa: E402
import theme                                                         # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _levels_state():
    levels.configure(load=8.0, unit="W")
    yield
    levels.configure(load=8.0, unit="W")


@pytest.fixture(autouse=True)
def _light_theme():
    """Light theme for these tests. Applied only when it is not already light: theme.apply
    restyles every widget in the application, and in a full run thousands of widgets left by
    earlier test files make each call slow."""
    light = theme.THEMES["light"]
    if theme.current() is not light:
        theme.apply("light")
    yield
    if theme.current() is not light:
        theme.apply("light")


# --------------------------------------------------------------------------- SH6-1
@pytest.mark.parametrize("text", ["4.5e", "4.5E", "4,5e-", "4.5e+", ".5e", "4e-",
                                  "-", "+", ".", ",", "-."])
def test_scientific_notation_half_typed_is_intermediate(app, text):
    box = levels.PowerSpin()
    box.setRange(0.001, 100)
    box.setValue(1.0)
    assert box.validate(text, len(text))[0] == QValidator.Intermediate


def test_typing_scientific_notation_with_a_decimal_gives_the_right_level(app):
    w = QWidget()
    lay = QVBoxLayout(w)
    box = levels.PowerSpin()
    box.setRange(0.001, 100)
    box.setValue(1.0)
    other = QLineEdit()
    lay.addWidget(box)
    lay.addWidget(other)
    w.show()
    app.processEvents()
    try:
        box.setFocus()
        app.processEvents()
        box.lineEdit().selectAll()
        QTest.keyClicks(box.lineEdit(), "4.5e-2 W")
        QTest.keyClick(box.lineEdit(), Qt.Key_Return)
        app.processEvents()
        assert box.value() == pytest.approx(0.045, rel=1e-6)
    finally:
        levels._boxes.discard(box)
        w.close()


# --------------------------------------------------------------------------- SH6-2
def test_large_db_level_does_not_overflow_the_validator(app):
    assert math.isinf(levels.parse_level("7000 dBV", "W", 8.0))
    assert math.isinf(levels.from_unit(7000.0, "dBV", 8.0))
    box = levels.PowerSpin()
    try:
        box.setRange(0.01, 100)
        box.setValue(1.0)
        state, _, _ = box.validate("7000 dBV", 8)
        assert state == QValidator.Intermediate
        assert box.valueFromText("7000 dBV") == pytest.approx(1.0)
        state, _, _ = box.validate("1e999 W", 7)
        assert state == QValidator.Intermediate
        assert box.valueFromText("1e999 W") == pytest.approx(1.0)
    finally:
        levels._boxes.discard(box)


# --------------------------------------------------------------------------- SH6-3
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
        self.tabs = _Tabs("Oscilloscope", tab)
        self.seq = None

    def width(self):
        return 800

    def height(self):
        return 600

    def resize(self, _w, _h):
        pass


def _editable_combo_window():
    tab = QWidget()
    combo = QComboBox()
    combo.setEditable(True)
    combo.addItems(["1 ms", "100 ms"])
    combo.setCurrentText("1 ms")
    seen = []
    combo.lineEdit().editingFinished.connect(lambda: seen.append(combo.currentText()))
    tab.span = combo
    return _Window(tab), combo, seen


def test_loading_an_existing_editable_combo_item_emits_editing_finished(app, tmp_path):
    import settings_store
    win, combo, seen = _editable_combo_window()
    path = str(tmp_path / "span.xml")
    settings_store.save(win, path)
    combo.setCurrentText("100 ms")
    seen.clear()
    assert settings_store.load(win, path) == []
    assert combo.currentText() == "1 ms"
    assert seen == ["1 ms"]


def test_loading_a_typed_editable_combo_text_still_emits_editing_finished(app, tmp_path):
    import settings_store
    win, combo, seen = _editable_combo_window()
    path = str(tmp_path / "span.xml")
    settings_store.save(win, path)
    tree = ET.parse(path)
    tree.getroot().find("tab").find("param").text = "250 ms"
    tree.write(path, encoding="utf-8", xml_declaration=True)
    combo.setCurrentText("100 ms")
    seen.clear()
    assert settings_store.load(win, path) == []
    assert combo.currentText() == "250 ms"
    assert seen == ["250 ms"]


# --------------------------------------------------------------------------- SH6-4
def test_spectrum_cursor_switching_to_log_does_not_overflow(app):
    import pyqtgraph as pg
    from plot_cursors import SpectrumXCursor
    pw = pg.PlotWidget()
    vb = pw.getPlotItem().vb
    changes = []
    cur = SpectrumXCursor(vb, lambda: changes.append(1), log=False)
    cur.state = 2
    cur.lines[0].setValue(1000.0)
    cur.lines[1].setValue(10000.0)
    changes.clear()
    cur.set_log(True)
    assert cur.log is True
    assert cur.lines[0].value() == pytest.approx(3.0)
    assert cur.lines[1].value() == pytest.approx(4.0)
    assert len(changes) == 1             # updated once after both lines moved
    assert "1000" in cur.readout().replace("1 kHz", "1000") or "1kHz" in cur.readout()
    cur.set_log(False)
    assert cur.log is False
    assert cur.lines[0].value() == pytest.approx(1000.0)
    assert cur.lines[1].value() == pytest.approx(10000.0)
    pw.close()


# --------------------------------------------------------------------------- SH6-5
def test_white_foreground_text_stays_white_in_dark():
    theme.apply("dark")
    css = theme.map_css("QLabel { color: #ffffff; }")
    assert "#ffffff" in css.lower() and theme.DARK["plot"] not in css.lower()
    rich = theme.map_css("<span style='color:#ffffff'>white</span>")
    assert "#ffffff" in rich.lower() and theme.DARK["plot"] not in rich.lower()
    named = theme.map_css("QLabel { color: white; }")
    assert "white" in named.lower() and theme.DARK["plot"] not in named.lower()
    # a light-theme white background still becomes the dark plot background
    plot = theme.DARK["plot"].lower()
    assert plot in theme.map_css(
        "QPushButton { background-color: #ffffff; }").lower()
    assert plot in theme.map_css(
        "QPushButton { background: white; }").lower()


def test_white_reference_swatch_stays_white_in_dark(app):
    import pyqtgraph as pg
    from bode_refs import RefSlot
    from ref_slot import ChannelRefSlot

    theme.apply("light")
    ch_slot = ChannelRefSlot(0, lambda ch: None, lambda: None, color="#ffffff")
    g = pg.PlotWidget()
    ph = pg.PlotWidget()
    ref = RefSlot(0, g, ph, lambda: [])
    ref.color = QColor("#ffffff")
    ref._refresh()
    try:
        assert "255" in ch_slot.swatch.styleSheet()
        assert theme.DARK["plot"] not in ch_slot.swatch.styleSheet().lower()
        assert theme.DARK["plot"] not in ref.swatch.styleSheet().lower()
        theme.apply("dark")
        assert theme.DARK["plot"] not in ch_slot.swatch.styleSheet().lower()
        assert theme.DARK["plot"] not in ref.swatch.styleSheet().lower()
        assert "255" in ref.swatch.styleSheet()
        assert ref.curves[0][0].opts["pen"].color().name() == "#ffffff"
    finally:
        g.close()
        ph.close()


def test_white_rich_text_label_stays_white_in_dark(app):
    theme.apply("dark")
    lbl = QLabel()
    lbl.setText("<span style='color:#ffffff'>white</span>")
    assert "#ffffff" in lbl.text().lower()
    assert theme.DARK["plot"] not in lbl.text().lower()


# --------------------------------------------------------------------------- SH6-6
def test_scatter_plot_item_follows_the_theme(app):
    import pyqtgraph as pg
    theme.apply("light")
    pw = pg.PlotWidget()
    s = pg.ScatterPlotItem(symbol="t", size=9, pen=pg.mkPen("#1f77b4"), brush=None)
    pw.addItem(s)
    s.setData([1.0, 2.0], [3.0, 4.0])
    try:
        assert s.opts["pen"].color().name() == "#1f77b4"
        theme.apply("dark")
        assert s.opts["pen"].color().name() == "#f2c94c"
        theme.apply("light")
        assert s.opts["pen"].color().name() == "#1f77b4"
    finally:
        pw.close()


def test_scatter_plot_item_list_pens_and_brushes_follow_the_theme(app):
    import pyqtgraph as pg
    from PySide6.QtGui import QBrush, QPen
    theme.apply("light")
    pw = pg.PlotWidget()
    s = pg.ScatterPlotItem(size=9)
    pw.addItem(s)
    s.setData([1.0, 2.0], [3.0, 4.0])
    s.setPen([QPen(QColor("#1f77b4")), QPen(QColor("#d62728"))])
    s.setBrush([QBrush(QColor("#2ca02c")), QBrush(QColor("#ff7f0e"))])
    try:
        theme.apply("dark")
        assert [p.color().name() for p in s.data["pen"]] == ["#f2c94c", "#56ccf2"]
        assert [b.color().name() for b in s.data["brush"]] == ["#6fcf97", "#f2994a"]
        theme.apply("light")
        assert [p.color().name() for p in s.data["pen"]] == ["#1f77b4", "#d62728"]
        assert [b.color().name() for b in s.data["brush"]] == ["#2ca02c", "#ff7f0e"]
    finally:
        pw.close()


def test_scatter_plot_item_list_via_set_data_follows_the_theme(app):
    import pyqtgraph as pg
    from PySide6.QtGui import QPen
    theme.apply("light")
    pw = pg.PlotWidget()
    s = pg.ScatterPlotItem(size=9)
    pw.addItem(s)
    s.setData([1.0, 2.0], [3.0, 4.0],
              pen=[QPen(QColor("#1f77b4")), QPen(QColor("#d62728"))])
    try:
        theme.apply("dark")
        assert [p.color().name() for p in s.data["pen"]] == ["#f2c94c", "#56ccf2"]
        theme.apply("light")
        assert [p.color().name() for p in s.data["pen"]] == ["#1f77b4", "#d62728"]
    finally:
        pw.close()


def test_scatter_plot_item_rgb_tuple_is_one_colour(app):
    import pyqtgraph as pg
    theme.apply("light")
    pw = pg.PlotWidget()
    s = pg.ScatterPlotItem(size=9)
    pw.addItem(s)
    # 9 points, so a 3-tuple must not be taken for a list of per-point pens
    s.setData(list(range(9)), list(range(9)))
    s.setPen((31, 119, 180))
    s.setBrush((214, 39, 40))
    try:
        theme.apply("dark")
        assert s.opts["pen"].color().name() == "#f2c94c"
        assert s.opts["brush"].color().name() == "#56ccf2"
        theme.apply("light")
        assert s.opts["pen"].color().name() == "#1f77b4"
        assert s.opts["brush"].color().name() == "#d62728"
    finally:
        pw.close()


# --------------------------------------------------------------------------- SH6-7
class _SliderWindow(QWidget):
    def __init__(self):
        super().__init__()
        from scope_tab import ValueSlider
        self.tabs = QTabWidget(self)
        lay = QVBoxLayout(self)
        lay.addWidget(self.tabs)
        tab = QWidget()
        vlay = QVBoxLayout(tab)
        self.gen_amp = ValueSlider(0.0, 12.0, "{:.2f} V pk")
        self.gen_amp.setValue(1.0)
        self.sentinel = QComboBox()
        self.sentinel.setEditable(True)
        self.sentinel.addItems(["a", "b"])
        self.sentinel.setCurrentText("a")
        vlay.addWidget(self.gen_amp)
        vlay.addWidget(self.sentinel)
        tab.gen_amp = self.gen_amp
        tab.sentinel = self.sentinel
        self.tabs.addTab(tab, "Test")
        self.resize(900, 600)


def _load_edit(tmp_path, win, edits):
    import settings_store
    path = str(tmp_path / "base.xml")
    settings_store.save(win, path)
    tree = ET.parse(path)
    root = tree.getroot()
    for p in root.find("tab").findall("param"):
        if p.get("name") in edits:
            p.text = edits[p.get("name")]
    bad = str(tmp_path / "bad.xml")
    tree.write(bad, encoding="utf-8", xml_declaration=True)
    return settings_store.load(win, bad)


def test_value_slider_huge_value_is_clamped_with_a_note(app, tmp_path):
    win = _SliderWindow()
    try:
        win.gen_amp.setValue(1.0)
        win.sentinel.setCurrentText("a")
        probs = _load_edit(tmp_path, win, {"gen_amp": "1e300", "sentinel": "b"})
        assert win.gen_amp.value() == pytest.approx(12.0)
        assert len(probs) == 1 and "outside 0 … 12" in probs[0]
        assert "set to 12" in probs[0] and "not a valid value" not in probs[0]
        assert win.sentinel.currentText() == "b"
        probs = _load_edit(tmp_path, win, {"gen_amp": "-1e300"})
        assert win.gen_amp.value() == pytest.approx(0.0)
        assert len(probs) == 1 and "set to 0" in probs[0]
    finally:
        win.close()


# --------------------------------------------------------------------------- SH6-8 / SH6-9
def test_bad_ch2_cell_keeps_the_ch1_row(tmp_path):
    from bode_refs import load_bode_csv
    p = tmp_path / "stereo.csv"
    p.write_text(
        "freq_hz,gain_db,phase_deg,gain2_db,phase2_deg\n"
        "10,-1,5,-2,6\n"
        "20,-1.5,7,,-8\n"
        "30,-2,9,bad,10\n"
        "40,-2.5,11,-3,inf\n",
        encoding="utf-8")
    rows = load_bode_csv(str(p))
    assert [r["freq_hz"] for r in rows] == [10, 20, 30, 40]
    assert rows[0]["gain2_db"] == pytest.approx(-2) and rows[0]["phase2_deg"] == pytest.approx(6)
    assert rows[1]["phase2_deg"] == pytest.approx(-8) and "gain2_db" not in rows[1]
    assert rows[2]["phase2_deg"] == pytest.approx(10) and "gain2_db" not in rows[2]
    assert rows[3]["gain2_db"] == pytest.approx(-3) and "phase2_deg" not in rows[3]


@pytest.mark.parametrize("text", ["nan", "NaN", "inf", "-inf", "Infinity", "1e999"])
def test_bode_csv_rejects_non_finite_numbers(tmp_path, text):
    from bode_refs import _number, load_bode_csv
    with pytest.raises(ValueError):
        _number(text, False)
    p = tmp_path / "bad.csv"
    p.write_text(f"freq_hz,gain_db,phase_deg\n10,{text},0\n20,-1,{text}\n", encoding="utf-8")
    rows = load_bode_csv(str(p))
    assert len(rows) == 1 and rows[0]["freq_hz"] == pytest.approx(20)
    assert rows[0]["gain_db"] == pytest.approx(-1) and rows[0]["phase_deg"] is None


# --------------------------------------------------------------------------- SH6-10
@pytest.mark.parametrize("text", ["1e999", "1e308 meg", "9" * 400])
def test_parse_freq_rejects_non_finite(text):
    from si_units import parse_freq
    with pytest.raises(ValueError):
        parse_freq(text)


@pytest.mark.parametrize("text", ["1e999", "9" * 400])
def test_parse_time_rejects_non_finite(text):
    from si_units import parse_time
    with pytest.raises(ValueError):
        parse_time(text)
