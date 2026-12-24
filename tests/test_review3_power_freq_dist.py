"""Review 2026-12, third round (DPF3-1 ... DPF3-6): THD vs power and THD vs frequency.
No THD in the band no longer disables the THD stop, the levelling stops at Max. THD, the
THD+N band covers the setting (or is reported), symbols match the key, and the empty
Power bandwidth plot is labelled in W. Simulators only (no hardware)."""
import math
import os
import re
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
import thd_analysis as ta  # noqa: E402
from freq_tab import FreqSweepWorker, FreqTab  # noqa: E402
from power_tab import PowerSweepWorker, PowerTab, SimAmp, check_band  # noqa: E402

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
             ppd=3, n_harm=10, n_avg=1, bandwidth=20e3, record_length=65536, load=8.0,
             max_power=15.0, max_thd=10.0, gen_limit=12.0, simulate=True, open_timeout=1)
    c.update(kw)
    return SimpleNamespace(**c)


def _sim(cfg, seed=1):
    dev = SimAmp(cfg)
    dev.rng = np.random.default_rng(seed)
    return dev


# --------------------------------------------------------------------------- #
# DPF3-1: no harmonic in the band -> no THD; the ramp must not run on to the power limit
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("f,bw", [(12e3, 20e3), (997.0, 1500.0), (997.0, 25.0)])
def test_dpf3_1_power_ramp_stops_without_thd(app, f, bw):
    """Was 'power limit 15 W reached' with the simulated amp saturated at ~9.5-10 W."""
    cfg = _cfg(freqs=[f], bandwidth=bw)
    w = PowerSweepWorker(cfg)
    pts = []
    w.point.connect(pts.append)
    dev = _sim(cfg)
    reason = w._sweep(dev, dev.rates(), 0, f)
    assert reason.startswith("no THD") and "THD+N band" in reason
    assert len(pts) == 1 and max(pts[0]["power"]) < 2 * cfg.p_start
    assert all(math.isnan(t) for t in pts[0]["thd"])


def test_dpf3_1_power_bandwidth_ramp_stops_without_thd(app):
    """freq_tab dropped the NaN channels and ramped on to Max. power."""
    cfg = _cfg(mode=1, freqs=[997.0], bandwidth=1500.0)
    w = FreqSweepWorker(cfg)
    pts = []
    w.point.connect(pts.append)
    dev = _sim(cfg)
    w._power_bandwidth(dev, dev.rates())
    assert pts[0]["reason"].startswith("no THD")
    assert max(max(q["power"]) for q in pts[0]["ramp"]) < 2 * cfg.p_start
    tab = FreqTab()
    tab.cfg, tab.mode_of_points, tab.points = cfg, 1, pts
    tab._update_summary()
    assert "no THD at 1 frequencies" in tab.summary.text()


def test_dpf3_1_thd_done_keeps_the_limit_of_a_channel_with_thd(app):
    p = dict(freq=997.0, thd=[NAN, 12.0])
    assert "THD limit" in PowerSweepWorker(_cfg())._thd_done(p, [0, 1])
    assert PowerSweepWorker(_cfg())._thd_done(dict(freq=997.0, thd=[NAN, 1.0]), [0, 1]) == ""
    assert PowerSweepWorker(_cfg())._thd_done(dict(freq=997.0, thd=[NAN, NAN]), [0, 1]) \
        .startswith("no THD")
    assert FreqSweepWorker(_cfg())._thd_done(dict(freq=997.0, thd=[NAN, NAN]), [0, 1]) \
        .startswith("no THD")


def test_dpf3_1_start_refuses_frequencies_above_half_the_band(app, monkeypatch):
    # 3rd harmonic since review DS19-1: H2 alone does not show a push-pull amplifier's clipping
    with pytest.raises(ValueError, match="3rd harmonic"):
        check_band([997.0, 12e3], 20e3)
    check_band([997.0, 10e3], 30e3)                       # H3 at 30 kHz: in the band
    warned = []
    monkeypatch.setattr(power_tab.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: warned.append(a[2])))
    tab = PowerTab()
    tab.simulate.setChecked(True)
    tab.freqs.setText("12k")
    tab.start()
    assert tab.worker is None and warned and "THD+N band" in warned[0]
    # THD vs frequency, power bandwidth: the same refusal; fixed power still runs
    monkeypatch.setattr(freq_tab.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: warned.append(a[2])))
    ft = FreqTab()
    ft.simulate.setChecked(True)
    ft.mode.setCurrentIndex(1)
    ft.fstart.setText("1k")
    ft.fstop.setText("20k")
    ft.bandwidth.setText("20k")
    ft.start()
    assert ft.worker is None and "3rd harmonic" in warned[-1]


def test_dpf3_1_summary_shows_dash_without_thd(app):
    tab = PowerTab()
    pts = [dict(freq=12e3, vin=0.01 * k, chs=[0], v1=[0.1 * k, NAN], power=[0.01 * k, NAN],
                thd=[NAN, NAN], thdn=[0.01, NAN], h=[{}, {}], clip=[False, False],
                range=[0.8, 0.0], thd_limit=[False, False]) for k in (1, 2)]
    for p in pts:
        tab._on_point(p)
    vals = [tab.summary.item(0, j).text() for j in range(2, 6)]
    assert vals == ["–"] * 4                              # was "< start" at every level


# --------------------------------------------------------------------------- #
# DPF3-2: levelling at fixed power stops as soon as THD passes Max. THD
# --------------------------------------------------------------------------- #
def test_dpf3_2_levelling_stops_at_max_thd(app):
    """Was steps of 15.8, 22.9, 28.1 and 32.2 % before the stop at 20 Hz, 5 W."""
    cfg = _cfg(freqs=[20.4, 997.0], power=5.0, bandwidth=80e3)
    w = FreqSweepWorker(cfg)
    msgs, pts = [], []
    w.status.connect(msgs.append)
    w.point.connect(pts.append)
    dev = _sim(cfg)
    reason = w._fixed_power(dev, dev.rates())
    assert "THD above the 10 % limit" in reason
    steps = [m for m in msgs if "levelling" in m and "measuring" not in m]
    over = [m for m in steps if max(float(x) for x in re.findall(r"THD ([\d.]+) %", m)) > 10]
    assert len(over) == 1                                 # the first step past the limit ends it
    assert len(pts) == 1 and pts[0]["off_target"]


# --------------------------------------------------------------------------- #
# DPF3-3: the THD+N band is not silently cut to fs/2 at low frequencies
# --------------------------------------------------------------------------- #
def test_dpf3_3_band_covered_at_low_frequency(app):
    """THD vs power at 23 Hz measured THD+N over 12.2 kHz of the 20 kHz band."""
    for f in (23.0, 43.0, 997.0):
        cfg = _cfg(freqs=[f])
        w = PowerSweepWorker(cfg)
        dev = _sim(cfg)
        fs = w._acquisition(dev, dev.rates(), f)
        assert fs / 2 >= cfg.bandwidth
        assert dev.n * f / fs >= power_tab.MIN_BINS        # fundamental still clear of DC
        p = w._measure(dev, f, fs, [8.0, 8.0], 0.01)
        assert p["f_high"][0] == pytest.approx(cfg.bandwidth, rel=1e-3)


def test_dpf3_3_band_used_reported_where_the_record_is_too_short(app):
    """80 kHz band at 20 Hz: the longest record can't give fs >= 160 kSa/s with the
    fundamental 40 bins from DC. The band used was 12.2 kHz and not stored anywhere."""
    cfg = _cfg(freqs=[20.4], bandwidth=80e3)
    w = FreqSweepWorker(cfg)
    infos = []
    w.info.connect(infos.append)
    dev = _sim(cfg)
    fs = w._acquisition(dev, dev.rates(), 20.4)
    assert "THD+N band only" in infos[-1]
    p = w._measure(dev, 20.4, fs, [8.0, 8.0], 0.01)
    assert 20e3 <= p["f_high"][0] < 80e3                  # 24.4 kHz, was 12.2 kHz
    tab = FreqTab()
    tab.cfg, tab.mode_of_points, tab.points = cfg, 0, [p]
    tab._update_summary()
    assert "THD+N band below 80 kHz" in tab.summary.text()


def test_dpf3_3_choose_acquisition_bins_unchanged_at_mid_frequency(app):
    """Where choose_acquisition's rate already covers the band nothing changes."""
    cfg = _cfg(freqs=[997.0])
    bits, fs, ok = ta.choose_acquisition(997.0, 10, 65536,
                                         {b: v[0] for b, v in SimAmp(cfg).rates().items()})
    w = PowerSweepWorker(cfg)
    dev = _sim(cfg)
    assert w._acquisition(dev, dev.rates(), 997.0) == dev.configure(bits, fs, 65536)[0]
    assert dev.n == 65536


# --------------------------------------------------------------------------- #
# DPF3-5: symbol per frequency matches the key with low-first frequencies
# --------------------------------------------------------------------------- #
def test_dpf3_5_symbols_match_key(app):
    tab = PowerTab()

    def pt(f, p, thd):
        return dict(freq=f, vin=0.1, chs=[0], v1=[1.0, NAN], power=[p, NAN], thd=[thd, NAN],
                    thdn=[thd, NAN], h=[{2: thd}, {}], clip=[False, False], range=[2.0, 0.0],
                    thd_limit=[False, False])
    for f in (23.0, 997.0):
        for p, thd in ((0.01, 0.1), (0.1, 0.3), (1.0, 2.0)):
            tab._on_point(pt(f, p, thd))
    sym = {f: c.opts["symbol"] for (f, ch, key), c in tab.curves.items() if key == "thd"}
    assert sym == {997.0: "o", 23.0: "s"}                 # both were "o"
    assert "● 997 Hz ■ 23 Hz" in tab.key_label.text()


# --------------------------------------------------------------------------- #
# DPF3-6: empty Power bandwidth plot: W axis and title
# --------------------------------------------------------------------------- #
def test_dpf3_6_empty_power_bandwidth_axis(app):
    tab = FreqTab()
    tab.mode.setCurrentIndex(1)
    ax = tab.plot.getAxis("left")
    assert ax.fmt is power_tab.fmt_w and ax.labelText == "Power at 1 % THD"
    tab.level.setCurrentIndex(2)
    assert ax.labelText == "Power at 5 % THD"
    tab.mode.setCurrentIndex(0)
    assert ax.fmt is power_tab.fmt_pct_axis and ax.labelText == "Distortion"
