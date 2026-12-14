"""FFT tab cursors: CH1 / CH2 Y-cursors on each channel's level axis, the X-cursor on the
frequency axis (linear or log), and the cursor buttons next to the reference slots on
every tab."""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                        # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt                       # noqa: E402
from PySide6.QtTest import QTest                                     # noqa: E402
from PySide6.QtWidgets import QApplication                           # noqa: E402

import thd_tab                                                       # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _measure(app, tab, channels):
    tab.simulate.setChecked(True)
    tab.channel.setCurrentIndex(tab.channel.findText(channels))
    tab.averages.setValue(1) if hasattr(tab, "averages") else None
    tab.start(False)
    t0 = time.monotonic()
    while tab.last is None and time.monotonic() - t0 < 60:
        app.processEvents()
        time.sleep(0.01)
    while tab.worker is not None and tab.worker.isRunning() and time.monotonic() - t0 < 60:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert tab.last is not None


@pytest.fixture
def tab(app):
    t = thd_tab.ThdTab()
    t.resize(1300, 900)
    t.show()
    for _ in range(5):
        app.processEvents()
    yield t
    t.request_stop() if hasattr(t, "request_stop") else None
    t.close()


def _pt(t, vb, x, y):
    vp = t.spec_plot.mapFromScene(vb.mapViewToScene(QPointF(x, y)))
    return QPoint(vp.x(), vp.y())


def _place(app, t, a, b):
    vp = t.spec_plot.viewport()
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, a)
    app.processEvents()
    QTest.mouseMove(vp, b)
    app.processEvents()
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, b)
    app.processEvents()


def test_y_cursors_on_each_channels_axis(app, tab):
    _measure(app, tab, "CH1 + CH2")
    vb, vb2 = tab.spec_vb, tab.spec_vb2
    vb.setRange(xRange=(0, 20e3), yRange=(-160, 0), padding=0)
    vb2.setYRange(-80, 80, padding=0)                   # CH2 on another scale
    app.processEvents()
    tab.ycur_btns[0].setChecked(True)
    _place(app, tab, _pt(tab, vb, 5e3, -20), _pt(tab, vb, 5e3, -100))
    a, b = tab.ycursors[0].values()
    assert a == pytest.approx(-20, abs=1) and b == pytest.approx(-100, abs=1)
    tab.ycur_btns[1].setChecked(True)
    _place(app, tab, _pt(tab, vb2, 15e3, 40), _pt(tab, vb2, 15e3, -40))
    c = tab.ycursors[1]
    assert c.vb is vb2
    a, b = c.values()
    assert a == pytest.approx(40, abs=1) and b == pytest.approx(-40, abs=1)
    text = tab.cursor_info.text()
    assert "dBV" in text and "Δ" in text
    tab.units.setCurrentText("dBc")                    # other units: the pairs go
    app.processEvents()
    assert tab.ycursors[0].state == 0 and tab.ycursors[1].state == 0
    assert tab.ycur_btns[0].isChecked()


def test_ch2_button_off_without_ch2(app, tab):
    _measure(app, tab, "CH1")
    assert tab.ycur_btns[0].isEnabled() and not tab.ycur_btns[1].isEnabled()


def test_x_cursor_df_linear_and_log(app, tab):
    _measure(app, tab, "CH1")
    vb = tab.spec_vb
    vb.setRange(xRange=(0, 2000), yRange=(-160, 0), padding=0)
    app.processEvents()
    tab.xcur_btn.setChecked(True)
    _place(app, tab, _pt(tab, vb, 950, -80), _pt(tab, vb, 1050, -80))
    f1, f2 = tab.xcursor.values()
    px = 2000 / vb.width()
    assert f1 == pytest.approx(950, abs=2 * px) and f2 == pytest.approx(1050, abs=2 * px)
    assert "Δf" in tab.cursor_info.text()
    tab.logx.setChecked(True)                          # the lines keep their frequencies
    app.processEvents()
    a, b = tab.xcursor.values()
    assert 10 ** a == pytest.approx(f1) and 10 ** b == pytest.approx(f2)
    tab.logx.setChecked(False)
    a, b = tab.xcursor.values()
    assert a == pytest.approx(f1) and b == pytest.approx(f2)


def test_cursor_buttons_next_to_the_references(app, tab):
    for b in tab.cset.buttons:
        assert b.geometry().bottom() < tab.spec_plot.geometry().top()
        assert abs(b.geometry().center().y()
                   - tab.ref_slots[0].geometry().center().y()) < 12
    import scope_tab
    import tiepie_gui
    s = scope_tab.ScopeTab()
    bd = tiepie_gui.BodeTab()
    for w in (s, bd):
        w.resize(1300, 800)
        w.show()
    app.processEvents()
    for b in s.cur_btns:
        assert b.mapTo(s, QPoint(0, 0)).y() < s.plot.mapTo(s, QPoint(0, 0)).y()
    for b in bd.cset.buttons:
        assert b.mapTo(bd, QPoint(0, 0)).y() < bd.gain_plot.mapTo(bd, QPoint(0, 0)).y()
    s.close()
    bd.close()


def test_fmt_df():
    import plot_cursors
    assert plot_cursors.fmt_df(100.0) == "+100 Hz"
    assert plot_cursors.fmt_df(-1500.0) == "−1.5 kHz"
    assert plot_cursors.fmt_df(0) == "0 Hz"
