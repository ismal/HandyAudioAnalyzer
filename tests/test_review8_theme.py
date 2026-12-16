"""Regression tests for the review-8 residuals: the theme colour mechanism without the
reverse map (SH7-3 follow-up), the transformer mode-3 ceiling headroom (BIC7-1 follow-up)
and the fixed-power probe limit (FFT7-1 follow-up). Simulation only; never opens the HS3."""
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32" and os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                # noqa: E402
import pytest                                                     # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel                # noqa: E402

import theme                                                      # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _light_theme():
    light = theme.THEMES["light"]
    if theme.current() is not light:
        theme.apply("light")
    yield
    if theme.current() is not light:
        theme.apply("light")


# --------------------------------------------------------------------------- SH7-3 follow-up
def test_plot_items_created_dark_switch_back_to_light(app):
    import pyqtgraph as pg
    theme.apply("dark")
    pw = pg.PlotWidget()
    pw.show()
    try:
        pdi = pg.PlotDataItem([1, 2], [3, 4], pen=pg.mkPen("#1f77b4", width=2),
                              symbolBrush="#d62728", symbolPen="#2ca02c")
        pw.addItem(pdi)
        assert pdi.opts["pen"].color().name() == "#f2c94c"
        assert pdi.opts["symbolBrush"].color().name() == "#56ccf2"
        assert pdi.opts["symbolPen"].color().name() == "#6fcf97"

        line = pg.InfiniteLine(angle=0, pen=pg.mkPen("#d62728", width=1.5))
        pw.addItem(line)
        assert line.pen.color().name() == "#56ccf2"

        txt = pg.TextItem("x", color="#1f77b4")
        pw.addItem(txt)
        assert txt.color.name() == "#f2c94c"

        sc = pg.ScatterPlotItem()
        pw.addItem(sc)
        sc.setData([1, 2], [3, 4])
        sc.setPen("#2ca02c")
        sc.setBrush("#ff7f0e")
        assert sc.opts["pen"].color().name() == "#6fcf97"
        assert sc.opts["brush"].color().name() == "#f2994a"

        bar = pg.BarGraphItem(x=[1], height=[2], width=0.5,
                              pen=pg.mkPen("#d62728"), brush="#1f77b4")
        pw.addItem(bar)
        assert bar.opts["pen"].color().name() == "#56ccf2"
        assert bar.opts["brush"].color().name() == "#f2c94c"

        theme.apply("light")
        assert pdi.opts["pen"].color().name() == "#1f77b4"
        assert pdi.opts["pen"].width() == 2
        assert pdi.opts["symbolBrush"].color().name() == "#d62728"
        assert pdi.opts["symbolPen"].color().name() == "#2ca02c"
        assert line.pen.color().name() == "#d62728"
        assert line.pen.widthF() == 1.5
        assert txt.color.name() == "#1f77b4"
        assert sc.opts["pen"].color().name() == "#2ca02c"
        assert sc.opts["brush"].color().name() == "#ff7f0e"
        assert bar.opts["pen"].color().name() == "#d62728"
        assert bar.opts["brush"].color().name() == "#1f77b4"
    finally:
        pw.close()


def test_user_colour_equal_to_a_mapped_dark_colour_is_kept(app):
    """Review 8: no reverse map. A user-chosen colour that happens to equal a dark-theme
    value (#56ccf2) must stay #56ccf2, including when the item is created while dark."""
    import pyqtgraph as pg
    theme.apply("dark")
    pw = pg.PlotWidget()
    pw.show()
    try:
        item = pg.PlotDataItem([1, 2], [3, 4], pen=pg.mkPen("#56ccf2", width=2))
        pw.addItem(item)
        txt = pg.TextItem("x", color="#56ccf2")
        pw.addItem(txt)
        sc = pg.ScatterPlotItem()
        pw.addItem(sc)
        sc.setData([1, 2], [3, 4])
        sc.setPen("#56ccf2")
        sc.setBrush("#ff9f43")
        assert item.opts["pen"].color().name() == "#56ccf2"
        assert txt.color.name() == "#56ccf2"
        assert sc.opts["pen"].color().name() == "#56ccf2"
        assert sc.opts["brush"].color().name() == "#ff9f43"
        theme.apply("light")
        assert item.opts["pen"].color().name() == "#56ccf2"
        assert txt.color.name() == "#56ccf2"
        assert sc.opts["pen"].color().name() == "#56ccf2"
        assert sc.opts["brush"].color().name() == "#ff9f43"
    finally:
        pw.close()


def test_rich_text_label_maps_dark_and_restores_light(app):
    theme.apply("dark")
    lbl = QLabel()
    lbl.setText("<b style='color:#1f77b4'>CH1</b> "
                "<span style='color:#d62728'>CH2</span> "
                "<span style='color:#56ccf2'>chosen</span>")
    assert "#f2c94c" in lbl.text() and "#56ccf2" in lbl.text()
    assert lbl.property("_themeText").startswith("<b style='color:#1f77b4'>")
    theme.apply("light")
    assert "#1f77b4" in lbl.text() and "#d62728" in lbl.text()
    # the user colour equal to a mapped dark value is unchanged
    assert "#56ccf2" in lbl.text()


def test_tab_rich_text_keys_switch_with_theme(app):
    import crosstalk_tab
    import freq_tab
    import imd_tab

    theme.apply("dark")
    tab = freq_tab.FreqTab()
    try:
        tab._update_key()
        assert "#f2c94c" in tab.key.text() and "#56ccf2" in tab.key.text()
        theme.apply("light")
        assert "#1f77b4" in tab.key.text() and "#d62728" in tab.key.text()
        assert "#f2c94c" not in tab.key.text()
    finally:
        tab.close()

    class _KeyOwner:
        _set_key = crosstalk_tab.CrosstalkTab._set_key

        def __init__(self):
            self.key = QLabel()
            self._key_text = ""
            self._hovering = False

    owner = _KeyOwner()
    theme.apply("dark")
    crosstalk_tab.CrosstalkTab._update_key(owner)
    assert "#f2c94c" in owner.key.text() and "#56ccf2" in owner.key.text()
    theme.apply("light")
    assert "#1f77b4" in owner.key.text() and "#d62728" in owner.key.text()

    class _ImdOwner:
        def __init__(self):
            self.key = QLabel()

        @staticmethod
        def _reference():
            return None

        @staticmethod
        def _method_key():
            return "two"

    imd = _ImdOwner()
    theme.apply("dark")
    imd_tab.ImdTab._update_key(imd)
    assert "#f2c94c" in imd.key.text() and "#56ccf2" in imd.key.text()
    theme.apply("light")
    assert "#1f77b4" in imd.key.text() and "#d62728" in imd.key.text()


def test_diana_noise_marks_follow_theme(app):
    from diana import distortion_tab as dt
    theme.apply("dark")
    tab = dt.DistortionTab()
    try:
        assert tab.noise_marks.opts["pen"].color().name() == "#56ccf2"
        theme.apply("light")
        assert tab.noise_marks.opts["pen"].color().name() == "#d62728"
    finally:
        tab.shutdown()
        tab.timer.stop()
        tab.deleteLater()


# --------------------------------------------------------------------------- BIC7-1 follow-up
def test_transformer_ceiling_has_headroom(app):
    import balance_tab as bt
    assert 0 < bt.TRANSFORMER_HEADROOM < 1
    assert bt.TRANSFORMER_CEILING_VPK == pytest.approx(
        min(bt.TRANSFORMER_MAX_VPK, bt.HS3_INPUT_MAX_VPK) * bt.TRANSFORMER_HEADROOM)

    def run(amplitude, probe2=10):
        cfg = SimpleNamespace(run=1, mode=3, freqs=[1000.0], amplitude=amplitude,
                              rs=100e3, c_in=100e-12, open_cal=None, calibrating=False,
                              probe1=1, probe2=probe2, averages=1, resolution=12, mains=50.0,
                              simulate=True, record_length=10000, periods=20)
        w = bt.SweepWorker(cfg)
        failed, pts = [], []
        w.failed.connect(failed.append)
        w.point.connect(pts.append)
        w.run()
        return w, failed, pts

    # the simulator's turns ratio is 25: at 10x probe the old ceiling (80 V at the HS3
    # input) allowed 32 V pk; 30 V is now above the 72 V safe ceiling and refused
    w, failed, pts = run(30.0)
    assert failed and not pts
    assert "safe ceiling" in failed[0] and "72 V" in failed[0]
    # With a 1x CH2 the HS3 ceiling is the one that binds (through 10x the 100 V pk limit
    # on the primary comes first, review BIC9-2): 72 V / 25 = 2.88 V pk
    w, failed, pts = run(3.0, probe2=1)
    assert failed and not pts
    assert "safe ceiling" in failed[0] and "72 V" in failed[0]
    # below the headroom ceiling the sweep runs
    w, failed, pts = run(2.7, probe2=1)
    assert not failed, failed
    assert len(pts) == 1
    assert w._mode3_ceiling == pytest.approx(72.0 / 25.0, rel=0.01)


# --------------------------------------------------------------------------- FFT7-1 follow-up
def test_fixed_power_very_low_max_power_levels_from_probe(app, monkeypatch):
    """A 10 mV probe output of 80 mW (gain 20, 0.5 Ω) must not abort a sweep whose Max.
    output power is 10 mW: levelling continues downwards from the probe and measures."""
    import freq_tab
    import power_tab
    import thd_tab
    clock = SimpleNamespace(sleep=lambda s: None, monotonic=time.monotonic,
                            time=time.time, strftime=time.strftime)
    monkeypatch.setattr(power_tab, "time", clock)
    monkeypatch.setattr(thd_tab, "time", clock)
    monkeypatch.setattr(power_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(freq_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(thd_tab, "wait", lambda *a, **k: None)
    cfg = SimpleNamespace(
        run=1, mode=0, freqs=[997.0, 2000.0], channels=[0, 1], power=1.0, level=1.0,
        p_start=0.1, ppd=6, n_harm=10, n_avg=1, bandwidth=80e3, record_length=65536,
        load=0.5, max_power=0.01, max_thd=50.0, gen_limit=12.0, simulate=True,
        open_timeout=1.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = power_tab.SimAmp(cfg)
    dev.rng = np.random.default_rng(1)
    pts = []
    w.point.connect(pts.append)
    reason = w._fixed_power(dev, dev.rates())
    assert len(pts) == 2, reason
    assert "above the max. output power" not in reason
    for p in pts:
        assert p["target"] == pytest.approx(0.01)
        assert max(p["power"]) <= 0.01 * 1.05
        assert not p["off_target"]
    assert reason.startswith("2 frequencies at 10 mW")
