"""Regression tests for the seventh review's shared-foundation findings
(SH7-1 … SH7-8). Simulation only; the HS3 is never opened."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32" and os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                        # noqa: E402
from PySide6.QtGui import QValidator                                 # noqa: E402
from PySide6.QtWidgets import QApplication, QDoubleSpinBox           # noqa: E402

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
    light = theme.THEMES["light"]
    if theme.current() is not light:
        theme.apply("light")
    yield
    if theme.current() is not light:
        theme.apply("light")


# --------------------------------------------------------------------------- SH7-1
@pytest.mark.parametrize("unit", levels.UNITS)
def test_power_spin_accepts_its_shown_range_endpoints(app, unit):
    box = levels.PowerSpin()
    try:
        box.setRange(0.01, 100)
        box.setValue(1.0)
        levels.configure(load=8.0, unit=unit)
        lo_t = box.textFromValue(box.minimum())
        hi_t = box.textFromValue(box.maximum())
        assert box.validate(lo_t, len(lo_t))[0] == QValidator.Acceptable, lo_t
        assert box.validate(hi_t, len(hi_t))[0] == QValidator.Acceptable, hi_t
        assert box.valueFromText(lo_t) == pytest.approx(box.minimum(), rel=1e-3)
        assert box.valueFromText(hi_t) == pytest.approx(box.maximum(), rel=1e-3)
    finally:
        levels._boxes.discard(box)


def test_power_spin_endpoint_examples_validate(app):
    box = levels.PowerSpin()
    try:
        box.setRange(0.01, 100)
        box.setValue(1.0)
        levels.configure(load=8.0, unit="V rms")
        assert box.textFromValue(box.minimum()) == "0.2828 V"
        assert box.validate("0.2828 V", 8)[0] == QValidator.Acceptable
        levels.configure(load=8.0, unit="dBu")
        assert box.textFromValue(box.maximum()) == "+31.25 dBu"
        assert box.validate("+31.25 dBu", 10)[0] == QValidator.Acceptable
    finally:
        levels._boxes.discard(box)


def test_power_spin_still_rejects_clearly_out_of_range_levels(app):
    box = levels.PowerSpin()
    try:
        box.setRange(0.01, 100)
        box.setValue(1.0)
        for unit, text in (("V rms", "0.27 V"), ("V rms", "30 V"),
                           ("dBV", "-30 dBV"), ("dBu", "33 dBu"), ("W", "101 W")):
            levels.configure(load=8.0, unit=unit)
            assert box.validate(text, len(text))[0] == QValidator.Intermediate, (unit, text)
    finally:
        levels._boxes.discard(box)


# --------------------------------------------------------------------------- SH7-8
def test_unicode_minus_in_level_exponent_and_leading_sign(app):
    assert levels.parse_level("4,5e−2 W", "W", 8.0) == pytest.approx(0.045)
    assert levels.parse_level("4.5e−2 W", "W", 8.0) == pytest.approx(0.045)
    assert levels.parse_level("4,5e−2", "W", 8.0) == pytest.approx(0.045)
    assert levels.parse_level("−6 dBV", "W", 8.0) == pytest.approx(
        levels.parse_level("-6 dBV", "W", 8.0))
    box = levels.PowerSpin()
    try:
        box.setRange(0.001, 100)
        box.setValue(1.0)
        assert box.validate("4,5e−2 W", 8)[0] == QValidator.Acceptable
        assert box.validate("4,5e−", 5)[0] == QValidator.Intermediate
        assert box.valueFromText("4,5e−2 W") == pytest.approx(0.045)
    finally:
        levels._boxes.discard(box)


# --------------------------------------------------------------------------- SH7-2
def _centre_color(plot_widget):
    plot_widget.repaint()
    QApplication.processEvents()
    img = plot_widget.grab().toImage()
    return img.pixelColor(img.width() // 2, img.height() // 2).name().lower()


def test_scatter_spots_restyle_repaints_new_colour(app):
    import pyqtgraph as pg
    theme.apply("light")
    pw = pg.PlotWidget()
    pw.resize(200, 200)
    pw.show()
    s = pg.ScatterPlotItem()
    pw.addItem(s)
    s.setData([{"pos": (0, 0), "size": 40,
                "pen": pg.mkPen("#1f77b4"), "brush": pg.mkBrush("#d62728")}])
    pw.setRange(xRange=(-1, 1), yRange=(-1, 1), padding=0)
    for side in ("left", "bottom"):
        pw.getPlotItem().hideAxis(side)
    try:
        app.processEvents()
        assert _centre_color(pw) == "#d62728"
        theme.apply("dark")
        assert _centre_color(pw) == "#56ccf2"
        theme.apply("light")
        assert _centre_color(pw) == "#d62728"
    finally:
        pw.close()


# --------------------------------------------------------------------------- SH7-3
def test_dark_mapped_colour_remembers_its_light_original(app):
    """SH7-3: tabs hand their light-theme palette colours to the hooked setters; created
    while the dark theme is active, they show the dark counterpart and switch back to the
    light original. (The reverse map was dropped in review 8: callers must not pre-map.)"""
    import pyqtgraph as pg
    theme.apply("dark")
    pw = pg.PlotWidget()
    pw.show()
    try:
        item = pg.PlotDataItem([1, 2], [3, 4], pen=pg.mkPen("#1f77b4", width=3))
        pw.addItem(item)
        assert item.opts["pen"].color().name() == "#f2c94c"
        theme.apply("light")
        assert item.opts["pen"].color().name() == "#1f77b4"
        assert item.opts["pen"].width() == 3
        theme.apply("dark")
        assert item.opts["pen"].color().name() == "#f2c94c"

        txt = pg.TextItem("x", color="#d62728")
        pw.addItem(txt)
        theme.apply("light")
        assert txt.color.name() == "#d62728"

        sc = pg.ScatterPlotItem()
        pw.addItem(sc)
        sc.setData([1, 2], [3, 4])
        theme.apply("dark")
        sc.setPen("#2ca02c")
        sc.setBrush("#ff7f0e")
        theme.apply("light")
        assert sc.opts["pen"].color().name() == "#2ca02c"
        assert sc.opts["brush"].color().name() == "#ff7f0e"
    finally:
        pw.close()


def test_white_and_light_chosen_dark_colours_are_not_remapped(app):
    import pyqtgraph as pg
    pw = pg.PlotWidget()
    pw.show()
    try:
        white = pg.PlotDataItem([1, 2], [3, 4], pen=pg.mkPen("#ffffff"))
        pw.addItem(white)
        theme.apply("dark")
        assert white.opts["pen"].color().name() == "#ffffff"
        theme.apply("light")
        assert white.opts["pen"].color().name() == "#ffffff"
        # a colour chosen in the light theme that happens to equal a dark-theme colour
        # stays that colour in both themes
        yellow = pg.PlotDataItem([1, 2], [3, 4], pen=pg.mkPen("#f2c94c"))
        pw.addItem(yellow)
        theme.apply("dark")
        assert yellow.opts["pen"].color().name() == "#f2c94c"
        theme.apply("light")
        assert yellow.opts["pen"].color().name() == "#f2c94c"
    finally:
        pw.close()


# --------------------------------------------------------------------------- SH7-4
def test_csv_header_fallback_keeps_recognised_phase_column(tmp_path):
    from bode_refs import load_bode_csv
    p = tmp_path / "mixed.csv"
    p.write_text("Frequency;Phase;Verstärkung\n10;-3;-45\n100;2;-40\n", encoding="utf-8")
    rows = load_bode_csv(str(p))
    assert [r["freq_hz"] for r in rows] == [10.0, 100.0]
    assert [r["gain_db"] for r in rows] == [-45.0, -40.0]
    assert [r["phase_deg"] for r in rows] == [-3.0, 2.0]


def test_csv_header_unknown_names_still_load_positionally(tmp_path):
    from bode_refs import load_bode_csv
    p = tmp_path / "unknown.csv"
    p.write_text("Foo;Bar;Baz\n10;-1;-20\n20;-2;-30\n", encoding="utf-8")
    rows = load_bode_csv(str(p))
    assert [r["gain_db"] for r in rows] == [-1.0, -2.0]
    assert [r["phase_deg"] for r in rows] == [-20.0, -30.0]
    # without both a recognised/positional frequency and gain column: refused
    p.write_text("Foo;Bar\n10;20\n", encoding="utf-8")
    assert len(load_bode_csv(str(p))) == 1          # headerless numeric rows
    p.write_text("Phase;Gain\n10;20\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_bode_csv(str(p))


# --------------------------------------------------------------------------- SH7-5
def test_bode_csv_keeps_mode_column_and_stereo_reference_is_shown(app, tmp_path):
    import pyqtgraph as pg
    from bode_refs import RefSlot, load_bode_csv
    p = tmp_path / "stereo.csv"
    p.write_text("freq_hz,gain_db,phase_deg,gain2_db,phase2_deg,mode\n"
                 "10,-1,5,,,Stereo\n20,-2,6,-3,7,Stereo\n", encoding="utf-8")
    rows = load_bode_csv(str(p))
    assert rows[0]["mode"] == "stereo" and rows[1]["mode"] == "stereo"
    g, ph = pg.PlotWidget(), pg.PlotWidget()
    ref = RefSlot(0, g, ph, lambda: [])
    try:
        ref.view_mode = "stereo"
        ref.set_points(rows, "stereo ref")
        assert ref.mode == "stereo"
        ref._apply_visibility()
        assert all(curve.isVisible() for curve, _, _ in ref.curves)
    finally:
        g.close()
        ph.close()


def test_stereo_inferred_when_any_later_point_has_ch2(tmp_path):
    from bode_refs import load_bode_csv, RefSlot
    import pyqtgraph as pg
    p = tmp_path / "stereo2.csv"
    p.write_text("freq_hz,gain_db,phase_deg,gain2_db,phase2_deg\n"
                 "10,-1,5,,\n20,-2,6,-3,7\n", encoding="utf-8")
    rows = load_bode_csv(str(p))
    assert "mode" not in rows[0]
    g, ph = pg.PlotWidget(), pg.PlotWidget()
    ref = RefSlot(0, g, ph, lambda: [])
    try:
        ref.set_points(rows, "stereo ref")
        assert ref.mode == "stereo"
    finally:
        g.close()
        ph.close()


# --------------------------------------------------------------------------- SH7-6
def test_value_slider_off_grid_in_range_has_no_outside_note(app):
    import settings_store
    from scope_tab import ValueSlider
    s = ValueSlider(0.0, 12.0, "{:.2f} V pk")
    s.setValue(1.0)
    try:
        assert settings_store._set(s, "float", "0.005") is None
        assert s.value() == pytest.approx(0.0)
        assert settings_store._set(s, "float", "0.999") is None
        assert s.value() == pytest.approx(1.0)
        note = settings_store._set(s, "float", "1e300")
        assert note is not None and "outside 0 … 12" in note and "set to 12" in note
        note = settings_store._set(s, "float", "-1e300")
        assert note is not None and "set to 0" in note
    finally:
        s.close()


def test_spin_box_rounding_inside_range_has_no_outside_note(app):
    import settings_store
    spin = QDoubleSpinBox()
    spin.setRange(0.0, 100.0)
    spin.setDecimals(2)
    spin.setValue(20.0)
    try:
        assert settings_store._set(spin, "float", "20.001") is None
        assert spin.value() == pytest.approx(20.0)
        note = settings_store._set(spin, "float", "200")
        assert note is not None and "outside 0 … 100" in note and "set to 100" in note
    finally:
        spin.close()


# --------------------------------------------------------------------------- SH7-7
def test_pen_removal_is_remembered_across_theme_switch(app):
    import pyqtgraph as pg
    theme.apply("light")
    pw = pg.PlotWidget()
    pw.show()
    try:
        curve = pg.PlotDataItem([1, 2], [3, 4], pen=pg.mkPen("#1f77b4", width=2))
        pw.addItem(curve)
        theme.apply("dark")
        assert curve.opts["pen"].color().name() == "#f2c94c"
        curve.setPen(None)
        theme.apply("light")
        assert curve.opts["pen"] is None
        theme.apply("dark")
        assert curve.opts["pen"] is None

        curve2 = pg.PlotDataItem([1, 2], [3, 4], pen=pg.mkPen("#1f77b4"))
        pw.addItem(curve2)
        theme.apply("light")
        curve2.setData([1, 2], [3, 4], pen=None)
        assert curve2.opts["pen"] is None
        theme.apply("dark")
        assert curve2.opts["pen"] is None
        theme.apply("light")
        assert curve2.opts["pen"] is None

        marked = pg.PlotDataItem([1, 2], [3, 4], symbol="o", pen=pg.mkPen("#1f77b4"),
                                 symbolPen=pg.mkPen("#d62728"))
        pw.addItem(marked)
        theme.apply("dark")
        marked.setSymbolPen(None)
        theme.apply("light")
        assert marked.opts["symbolPen"] is None

        fill = pg.PlotDataItem([1, 2], [3, 4], fillLevel=0, brush=pg.mkBrush("#ff7f0e"))
        pw.addItem(fill)
        theme.apply("dark")
        assert fill.opts["fillBrush"].color().name() == "#f2994a"
        fill.setData([1, 2], [3, 4], brush=None)
        theme.apply("light")
        assert fill.opts["fillBrush"] is None
        theme.apply("dark")
        assert fill.opts["fillBrush"] is None
    finally:
        pw.close()
