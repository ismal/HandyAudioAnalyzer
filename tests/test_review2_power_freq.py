"""Review 2026-12, second round (DPF-2 … DPF-5): THD vs power and THD vs frequency.
Upper-limit THD kept and NaN-safe limits, THD above the level from the ramp start, levelling
to the set power, and a ramp that starts at the start power. Simulators only."""
import csv
import html
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

import freq_tab  # noqa: E402
import power_tab  # noqa: E402
from freq_tab import FreqSweepWorker, FreqTab, bandwidth_edges  # noqa: E402
from power_tab import PowerSweepWorker, SimAmp, finite_max, power_at_thd  # noqa: E402

NAN = float("nan")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    """No settling waits, no simulated capture time."""
    monkeypatch.setattr(power_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(freq_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(power_tab, "time", SimpleNamespace(sleep=lambda s: None,
                                                           strftime=time.strftime))


def _cfg(**kw):
    c = dict(run=1, mode=0, freqs=[997.0], channels=[0, 1], power=1.0, level=1.0, p_start=0.1,
             ppd=6, n_harm=10, n_avg=1, bandwidth=80e3, record_length=65536, load=8.0,
             max_power=15.0, max_thd=10.0, gen_limit=12.0, simulate=True, open_timeout=1)
    c.update(kw)
    return SimpleNamespace(**c)


def _sim(cfg, seed=1, cls=SimAmp):
    dev = cls(cfg)
    dev.rng = np.random.default_rng(seed)
    return dev


class LowGainAmp(SimAmp):
    """SimAmp with a 4× lower input sensitivity (e.g. a 4 V rms input amplifier)."""
    def capture(self, should_stop=None):
        a = self.amp
        self.amp = a / 4
        try:
            return super().capture(should_stop)
        finally:
            self.amp = a


class CleanDev:
    """A perfectly linear amplifier output: no harmonic above 0.3 mV of noise."""
    ranges = [0.2, 0.4, 0.8, 2, 4, 8, 20, 40, 80]

    def __init__(self, f, amp=0.1 * math.sqrt(2)):
        self.f, self.amp, self.fs, self.n = f, amp, 195312.5 / 2, 65536
        self.rng = np.random.default_rng(1)

    def set_range(self, v, ch):
        return min(r for r in self.ranges if r >= v * 0.9999)

    def capture(self, should_stop=None):
        t = np.arange(self.n) / self.fs
        x = 20 * self.amp * np.sin(2 * np.pi * self.f * t + 0.3)
        return [x + self.rng.normal(0, 0.3e-3, self.n) for _ in range(2)]


# --------------------------------------------------------------------------- #
# DPF-2: upper-limit THD kept; NaN-safe limits
# --------------------------------------------------------------------------- #
def test_dpf2_upper_limit_thd_is_kept(app):
    """All harmonics under the noise: THD was set to NaN (point dropped, limit skipped)."""
    w = FreqSweepWorker(_cfg(n_avg=2))
    dev = CleanDev(1000.0)
    p = w._measure(dev, 1000.0, dev.fs, [8.0, 8.0], 0.1)
    for ch in (0, 1):
        assert 0 < p["thd"][ch] < 0.01 and p["thd_limit"][ch]
        assert all(math.isnan(v) for v in p["h"][ch].values())   # harmonics not plotted


def test_dpf2_no_harmonic_in_band_still_has_no_thd(app):
    w = FreqSweepWorker(_cfg(bandwidth=40e3))
    dev = CleanDev(30e3)                                  # H2 at 60 kHz: outside the band
    p = w._measure(dev, 30e3, dev.fs, [8.0, 8.0], 0.1)
    assert p["n_avail"] == [0, 0] and math.isnan(p["thd"][0]) and math.isnan(p["thd"][1])


def test_dpf2_limits_are_nan_safe(app):
    """max([nan, 12.0]) is nan: the faulty CH2 slipped past Max. THD."""
    assert finite_max([NAN, 12.0]) == 12.0 and math.isnan(finite_max([NAN, NAN]))
    p = dict(thd=[NAN, 12.0])
    assert "THD limit 10 %" in PowerSweepWorker(_cfg())._thd_done(p, [0, 1])
    assert "THD limit 10 %" in FreqSweepWorker(_cfg())._thd_done(p, [0, 1])
    # power bandwidth: past the level once every channel with a THD is
    assert "THD level 1 %" in FreqSweepWorker(_cfg())._thd_done(dict(thd=[NAN, 2.0]), [0, 1])
    assert FreqSweepWorker(_cfg())._thd_done(dict(thd=[0.5, 2.0]), [0, 1]) == ""


def _fixed_point(f, thd, lim, power=1.0):
    return dict(freq=f, chs=[0], vin=0.05, v1=[2.83, NAN], power=[power, NAN], thd=[thd, NAN],
                thdn=[thd * 2, NAN], h=[{2: NAN, 3: NAN}, {}], clip=[False, False],
                thd_limit=[lim, False], target=1.0, gen_limited=False)


def test_dpf2_summary_marks_upper_limits(app):
    tab = FreqTab()
    tab.cfg = _cfg()
    tab.mode_of_points = 0
    tab.points = [_fixed_point(20.0, 0.004, True), _fixed_point(1e3, 0.003, True),
                  _fixed_point(20e3, 0.02, False)]
    tab._redraw()                                         # hollow symbols: must not fail
    text = html.unescape(tab.summary.text())
    assert "no harmonic is in the band" not in text
    assert "THD at 1 kHz: < 0.003 %" in text and "upper limit" in text
    assert "THD at 20 kHz: 0.02 %" in text


# --------------------------------------------------------------------------- #
# DPF-3: power bandwidth, THD above the level from the first ramp point on
# --------------------------------------------------------------------------- #
def test_dpf3_level_exceeded_at_the_ramp_start(app, tmp_path, monkeypatch):
    """10.4 Hz, SimAmp: the transformer saturates, 1 % is passed before the ramp start.
    Was reported as '1 % not reached (power or generator limit)', end 'THD limit 10 %'."""
    cfg = _cfg(mode=1, freqs=[10.4, 997.0])
    w = FreqSweepWorker(cfg)
    pts = []
    w.point.connect(pts.append)
    dev = _sim(cfg)
    w._power_bandwidth(dev, dev.rates())
    lo, mid = pts
    assert lo["pmax"] == [None, None] and lo["reason"] == "THD level 1 % reached"
    for ch in (0, 1):
        assert lo["below"][ch] == pytest.approx(lo["ramp"][0]["power"][ch])
        assert lo["ramp"][0]["thd"][ch] >= 1.0
    assert mid["pmax"][0] == pytest.approx(0.84, rel=0.05) and mid["below"] == [None, None]

    tab = FreqTab()
    tab.cfg, tab.mode_of_points, tab.points = cfg, 1, pts
    tab._update_summary()
    text = tab.summary.text()
    assert "from the ramp start" in text and "not reached" not in text

    import settings_store
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    path = str(tmp_path / "pbw.csv")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    tab.export_csv()
    rows = list(csv.reader(open(path, encoding="utf-8")))
    head = next(r for r in rows if r and r[0] == "freq_hz")
    row = rows[rows.index(head) + 1]
    assert head[2:4] == ["power_at_level_w", "level_below_w"]
    assert row[2] == "" and float(row[3]) == pytest.approx(lo["below"][0])
    assert row[-1] == "THD level 1 % reached"


def test_dpf3_bandwidth_edge_uses_a_bound_below_the_half_power():
    """The low edge lies between 10 and 15 Hz; at 10 Hz the level was passed at the ramp
    start (< 1 W, under half of 10 W). Ignoring that point gave no low edge at all."""
    def pt(f, p, below=None):
        return dict(freq=f, pmax=[p, None], below=[below, None], chs=[0])
    pts = [pt(10.0, None, 1.0)] + [pt(f, 10.0 / (1 + (12.0 / f) ** 4))
                                   for f in np.geomspace(15, 20e3, 20)]
    p_ref, lo, hi = bandwidth_edges(pts, 0)
    assert p_ref == pytest.approx(10.0, rel=0.01) and lo is not None and 10.0 < lo < 15.0
    # a bound above the half power says nothing: no edge from it
    pts[0] = pt(10.0, None, 8.0)
    assert bandwidth_edges(pts, 0)[1] is None


# --------------------------------------------------------------------------- #
# DPF-4: THD at fixed power levels the first frequency too
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls,power", [(SimAmp, 8.0), (LowGainAmp, 5.0)])
def test_dpf4_first_frequency_is_levelled(app, cls, power):
    """Was 7.05 W for 8 W (−11.9 %) and 4.11 W for 5 W (−17.9 %), unflagged."""
    cfg = _cfg(freqs=[997.0, 2000.0], power=power, max_thd=50.0)
    w = FreqSweepWorker(cfg)
    pts = []
    w.point.connect(pts.append)
    dev = _sim(cfg, cls=cls)
    reason = w._fixed_power(dev, dev.rates())
    for p in pts:
        assert abs(max(p["power"]) / power - 1) <= freq_tab.LEVEL_TOL + 0.005
        assert not p["off_target"] and not p["gen_limited"]
    assert reason == f"2 frequencies at {power:g} W"


def test_dpf4_point_still_off_target_is_flagged(app, monkeypatch):
    monkeypatch.setattr(freq_tab, "LEVEL_STEPS_MAX", 2)        # not enough to get there
    cfg = _cfg(freqs=[997.0], power=8.0, max_thd=50.0)
    w = FreqSweepWorker(cfg)
    pts = []
    w.point.connect(pts.append)
    dev = _sim(cfg)
    reason = w._fixed_power(dev, dev.rates())
    p = pts[0]
    assert p["off_target"] and p["power_ratio"] < 0.9 and "1 of them more than 3 % off" in reason
    tab = FreqTab()
    tab.cfg, tab.mode_of_points, tab.points = cfg, 0, pts
    tab._update_summary()
    assert "not levelled to within 3 %" in tab.summary.text()


# --------------------------------------------------------------------------- #
# DPF-5: THD vs power starts at the start power and keeps its steps
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("p_start", [0.3, 2.0])
def test_dpf5_ramp_starts_at_the_start_power(app, p_start):
    """Was [0.08, 1.19, 3.66 …] W for a 2 W start at 6 / decade, and P(1 %) came out 7 % low."""
    cfg = _cfg(p_start=p_start, ppd=6, bandwidth=20e3)
    w = PowerSweepWorker(cfg)
    pts = []
    w.point.connect(pts.append)
    dev = _sim(cfg)
    w._sweep(dev, dev.rates(), 0, 997.0)
    pw = [max(p["power"]) for p in pts]
    assert pw[0] == pytest.approx(p_start, rel=0.1)
    step = 10 ** (1 / 6)
    for a, b in zip(pw, pw[1:-1]):                        # the last one may aim at the limit
        assert b / a < step * 1.25
    if p_start < 0.84:
        assert power_at_thd(pts, 0, 1.0) == pytest.approx(0.841, rel=0.03)
    assert not any(p.get("levelling") for p in pts)       # steps on the way are not shown


def test_dpf5_levelling_step_shown_when_the_ramp_ends_on_it(app):
    """Already past Max. THD below the start power: that step is the result, not hidden."""
    cfg = _cfg(p_start=2.0, max_thd=0.15, bandwidth=20e3)
    w = PowerSweepWorker(cfg)
    pts = []
    w.point.connect(pts.append)
    dev = _sim(cfg)
    reason = w._sweep(dev, dev.rates(), 0, 997.0)
    assert reason == "THD limit 0.15 % reached"
    assert len(pts) == 1 and pts[0]["levelling"] and max(pts[0]["power"]) < 2.0


def test_per_point_brushes_in_dark_theme():
    """Hollow upper-limit points pass one brush per point: the dark-theme mapping must
    take a list (it raised 'Not sure how to make a color from ([...],)')."""
    import pyqtgraph as pg
    import theme
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    theme.install()
    theme.apply("dark")
    try:
        w = pg.PlotWidget()
        c = w.plot([1, 2, 3], [1, 2, 3], symbol="o",
                   symbolBrush=[pg.mkBrush(None), pg.mkBrush("#f2c94c"), pg.mkBrush("#f2c94c")],
                   symbolPen="#f2c94c")
        c.setData([1, 2], [3, 4], symbolBrush=[pg.mkBrush(None), pg.mkBrush("#f2c94c")])
        assert app is not None
    finally:
        theme.apply("light")
