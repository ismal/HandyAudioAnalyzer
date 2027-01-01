"""Gain compression on the THD vs power tab: the calculation (compression.py), the second plot,
the table and the CSV. Simulated amplifiers only."""

import csv
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gain_compression as cp  # noqa: E402
import power_tab  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog  # noqa: E402

NAN = float("nan")


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication([])


def point(power, change=0.0, gain=20.0, load=8.0, thd=1.0, f=1e3, **kw):
    """A sweep point of CH1 whose gain is `change` dB away from `gain`."""
    v = math.sqrt(power * load)
    p = dict(freq=f, chs=[0], vin=v / (gain * 10 ** (change / 20)), v1=[v, NAN],
             power=[power, NAN], thd=[thd, NAN], thdn=[thd, NAN], h=[{}, {}],
             clip=[False, False], thd_limit=[False, False], range=[8.0, 8.0])
    p.update(kw)
    return p


LOW = [point(0.01), point(0.02), point(0.04)]              # a flat start: 6 dB of drive


# ---------------------------------------------------------------------------- calculation
def test_mark_between_two_points():
    # compression as the power (0.5 dB at 4 W, 2 dB at 16 W): 1 dB at 8 W
    c = cp.Compression(LOW + [point(4.0, -0.5), point(16.0, -2.0)], 0)
    assert c.state == cp.OK and c.gain_db == pytest.approx(20 * math.log10(20))
    hit = c.at(1.0)
    assert hit["power"] == pytest.approx(8.0)
    # the generator level at that power: 1 dB more than the small-signal gain asks for
    assert hit["vin"] == pytest.approx(math.sqrt(8 * 8.0) / 20 * 10 ** (1 / 20))


def test_mark_exactly_on_a_point():
    c = cp.Compression(LOW + [point(4.0, -0.5), point(8.0, -1.0), point(9.0, -2.0)], 0)
    assert c.at(0.5)["power"] == pytest.approx(4.0)
    assert c.at(1.0)["power"] == pytest.approx(8.0)


def test_not_reached():
    c = cp.Compression(LOW + [point(4.0, -0.3)], 0)
    assert c.at(0.5) is None and c.text(0.5, power_tab.fmt_w) == "> 4 W"


def test_expansion_then_compression():
    """A gain that first rises is kept as it is, and the first crossing counts."""
    c = cp.Compression(LOW + [point(1.0, 0.4), point(4.0, -0.5), point(5.0, -0.2),
                              point(8.0, -1.5)], 0)
    assert max(r[4] for r in c.rows) == pytest.approx(0.4)
    assert c.at(0.5)["power"] == pytest.approx(4.0)
    assert 5.0 < c.at(1.0)["power"] < 8.0


def test_falling_output_gives_the_last_point_before():
    c = cp.Compression(LOW + [point(6.0, -0.4), point(4.0, -4.0)], 0)
    assert c.at(1.0)["power"] == pytest.approx(6.0)


@pytest.mark.parametrize("bad", [
    dict(clip=[True, False]), dict(v1=[NAN, NAN]), dict(power=[NAN, NAN]), dict(chs=[1])])
def test_nothing_is_interpolated_across_a_bad_point(bad):
    pts = LOW + [point(4.0, -0.3), dict(point(6.0, -0.6), **bad), point(8.0, -2.0)]
    c = cp.Compression(pts, 0)
    assert len(c.rows) == 4 and c.at(1.0) is None
    assert c.text(1.0, power_tab.fmt_w) == "> 4 W"


def test_same_frequency_swept_twice():
    c = cp.Compression(LOW + [point(4.0, -0.3)] + LOW + [point(4.0, -2.0)], 0)
    assert len(c.rows) == 4


@pytest.mark.parametrize("n", [0, 1, 2])
def test_too_few_points(n):
    c = cp.Compression(LOW[:n], 0)
    assert c.state == cp.FEW and c.gain_db is None and c.at(1.0) is None
    assert c.text(1.0, power_tab.fmt_w) == "–"


@pytest.mark.parametrize("ppd", [2, 6, 14, 20])
def test_reference_with_any_steps_per_decade(ppd):
    """The first three points alone span 1 dB of drive at 20 steps per decade."""
    p = [0.01 * 10 ** (k / ppd) for k in range(3 * ppd + 1)]
    c = cp.Compression([point(x, -x / 8) for x in p], 0)     # 1 dB at 8 W
    assert c.state == cp.OK
    ref = [r for r in c.rows if 20 * math.log10(r[1] / c.rows[0][1]) < cp.REF_SPAN_DB - 1e-9]
    assert c.gain_db == pytest.approx(20 * math.log10(20), abs=0.01) and len(ref) <= ppd


def test_start_where_it_already_compresses():
    """0.12 … 0.26 dB down at the first points: by themselves flat enough, and every power
    read too high. The gain read at 10 mV before the start power shows it."""
    pts = [point(0.5, -0.12), point(0.73, -0.17), point(1.08, -0.26), point(4.0, -1.1)]
    assert cp.Compression(pts, 0).state == cp.OK                       # nothing to tell by
    probe = {k: v for k, v in point(0.005).items() if k in ("vin", "v1", "power", "clip")}
    c = cp.Compression([dict(p, probe=probe) for p in pts], 0)
    assert c.state == cp.NOT_FLAT and c.at(1.0) is None
    assert c.text(1.0, power_tab.fmt_w) == "not flat"
    # a first level above the start of the ramp is not its small signal
    c = cp.Compression([dict(p, probe=dict(probe, vin=9.0)) for p in LOW], 0)
    assert c.state == cp.OK


def test_first_point_already_at_the_mark():
    low = {k: v for k, v in point(0.001).items() if k in ("vin", "v1", "power", "clip")}
    pts = [dict(p, probe=low) for p in (point(0.1, -0.13), point(0.2, -0.13), point(4.0, -2))]
    c = cp.Compression(pts, 0)
    assert c.state == cp.OK and c.at(0.1) is None
    assert c.text(0.1, power_tab.fmt_w) == "< start"
    assert 0.2 < c.at(1.0)["power"] < 4.0


def test_thd_at_the_mark():
    pts = LOW + [point(4.0, -0.5, thd=1.0), point(16.0, -2.0, thd=4.0)]
    assert cp.Compression(pts, 0).at(1.0)["thd"] == pytest.approx(2.0)
    pts[-2]["thd_limit"] = [True, False]                     # hidden by the noise there
    assert cp.Compression(pts, 0).at(1.0)["thd"] is None


# ---------------------------------------------------------------------------- real sweep
def _cfg(**kw):
    c = dict(freqs=[997.0], channels=[0, 1], p_start=0.01, ppd=6, n_harm=10, n_avg=1,
             bandwidth=20e3, record_length=65536, load=8.0, max_power=15.0, max_thd=10.0,
             gen_limit=12.0, mains=50.0, simulate=True, open_timeout=1)
    return SimpleNamespace(**dict(c, **kw))


def _sweep(monkeypatch, cfg):
    monkeypatch.setattr(power_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(power_tab, "time", SimpleNamespace(sleep=lambda s: None,
                                                           strftime=time.strftime))
    w, pts, bad = power_tab.PowerSweepWorker(cfg), [], []
    w.point.connect(pts.append, Qt.DirectConnection)
    w.failed.connect(bad.append, Qt.DirectConnection)
    w.run()
    assert not bad and pts
    return pts


def _true_power(ch, mark, f=997.0):
    """The simulated amplifier's own power at `mark` dB of compression (SimAmp)."""
    gain, vmax, h2 = (20.0, 12.0, 0.04) if ch == 0 else (18.5, 11.0, 0.09)
    vmax *= min(1.0, (f / 60.0) ** 0.7) / math.sqrt(1 + (f / 30e3) ** 2)
    s = np.sin(np.arange(4096) / 4096 * 2 * np.pi)

    def v1(a):
        y = vmax * np.tanh(gain * a * s / vmax)
        return abs(np.fft.rfft(y + h2 * y * y / vmax)[1]) / 2048
    lo, hi = 1e-4, 12.0
    for _ in range(50):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if 20 * math.log10(v1(mid) / mid / gain) > -mark else (lo, mid)
    return v1(lo) ** 2 / 2 / 8.0


@pytest.mark.parametrize("ppd, tol", [(2, 0.06), (6, 0.03), (20, 0.03)])
def test_sweep_gives_the_amplifiers_own_powers(app, monkeypatch, ppd, tol):
    pts = _sweep(monkeypatch, _cfg(ppd=ppd))
    for ch in (0, 1):
        c = cp.Compression(pts, ch)
        for mark in (0.5, 1.0):
            assert c.at(mark)["power"] == pytest.approx(_true_power(ch, mark), rel=tol)


def test_sweep_from_too_high_a_start_power(app, monkeypatch):
    pts = _sweep(monkeypatch, _cfg(p_start=0.5))
    assert [cp.Compression(pts, ch).state for ch in (0, 1)] == [cp.NOT_FLAT] * 2


# ---------------------------------------------------------------------------- tab
def _tab(pts, cfg=None):
    tab = power_tab.PowerTab()
    tab.cfg = cfg or _cfg()
    for p in pts:
        tab._on_point(p)
    return tab


def _cells(tab, row=0):
    return [tab.summary.item(row, j).text() for j in range(tab.summary.columnCount())]


def test_table_and_plot(app):
    curve = [point(4.0, -0.5), point(16.0, -2.0)]
    tab = _tab(LOW + curve + [point(x, f=43.0) for x in (0.01, 0.02, 0.04, 1.0)])
    heads = [tab.summary.horizontalHeaderItem(j).text() for j in range(8)]
    assert heads[-2:] == ["P −0.5 dB", "P −1 dB"]
    assert _cells(tab)[-2:] == ["4 W", "8 W"] and _cells(tab, 1)[-2:] == ["> 1 W"] * 2
    assert set(tab.gain_curves) == {(1e3, 0), (43.0, 0)}
    c = tab.gain_curves[1e3, 0]
    np.testing.assert_allclose(c.yData, [0, 0, 0, -0.5, -2.0], atol=1e-9)
    np.testing.assert_allclose(c.xData, [0.01, 0.02, 0.04, 4.0, 16.0])
    assert c.opts["pen"].style() == Qt.SolidLine
    # the symbols of the distortion plot: one per frequency, high to low
    for f in (1e3, 43.0):
        assert tab.gain_curves[f, 0].opts["symbol"] == tab.curves[f, 0, "thd"].opts["symbol"]
    # one power axis for both plots
    x = [p.getViewBox().viewRange()[0] for p in (tab.plot, tab.gain_plot)]
    assert tab.gain_plot.getViewBox().linkedView(0) is tab.plot.getViewBox(), x
    tab._clear()
    tab.points = []
    tab._redraw()
    assert not tab.gain_curves
    tab.deleteLater()


def test_reference_not_flat_is_shown_as_such(app):
    tab = _tab([point(0.01), point(0.02, -0.2), point(0.04, -0.4), point(4.0, -3.0)])
    assert _cells(tab)[-2:] == ["not flat"] * 2
    assert "Lower the start power" in tab.summary.item(0, 7).toolTip()
    assert tab.gain_curves[1e3, 0].opts["pen"].style() == Qt.DashLine
    tab.deleteLater()


def test_show_box_hides_the_plot_and_is_saved(app):
    import settings_store
    tab = power_tab.PowerTab()
    assert not tab.gain_plot.isHidden()
    tab.show_gain.setChecked(False)
    assert tab.gain_plot.isHidden() and not tab.plot.isHidden()
    assert "show_gain" in [name for name, _, _ in settings_store._widgets(tab)]
    tab.deleteLater()


def test_csv(app, monkeypatch, tmp_path):
    path = str(tmp_path / "p.csv")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (path, ""))
    pts = LOW + [point(4.0, -0.5, thd=1.0), point(16.0, -2.0, thd=4.0, clip=[False, False])]
    tab = _tab(pts + [point(17.0, -3.5, clip=[True, False])])
    tab.export_csv()
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert any("gain from the generator setting" in r for r in rows)
    i = next(i for i, r in enumerate(rows) if r[:2] == ["freq_hz", "channel"])
    head, data = rows[i], rows[i + 1:i + 7]
    assert head[:3] == ["freq_hz", "channel", "gen_vrms"] and all(len(r) == len(head) for r in data)
    change = [r[head.index("gain_change_db")] for r in data]
    assert [float(x) for x in change[:5]] == pytest.approx([0, 0, 0, -0.5, -2.0])
    assert change[5] == ""                                   # the clipped record
    head, r = rows[i + 8], rows[i + 9]
    d = dict(zip(head, r))
    assert len(head) == len(r) and d["gain_reference"] == "ok"
    assert float(d["small_signal_gain_db"]) == pytest.approx(20 * math.log10(20), abs=1e-3)
    assert float(d["power_at_1db_compression_w"]) == pytest.approx(8.0)
    assert float(d["thd_pct_at_1db_compression"]) == pytest.approx(2.0)
    assert float(d["gen_vrms_at_1db_compression"]) > 0 and d["power_at_3db_compression_w"] == ""
    tab.deleteLater()
