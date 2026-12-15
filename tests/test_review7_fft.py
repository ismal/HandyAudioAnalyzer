"""Seventh review (2026-12), FFT / THD vs power / THD vs frequency findings:
FFT7-1 ... FFT7-9. Simulation only: nothing here opens the HS3."""
import math
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                   # noqa: E402
import pytest                                        # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox   # noqa: E402

import freq_tab                                      # noqa: E402
import power_tab                                     # noqa: E402
import thd_tab                                       # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    """No settling waits, no simulated capture time (our own time.sleep is left alone)."""
    clock = SimpleNamespace(sleep=lambda s: None, monotonic=time.monotonic, time=time.time,
                            strftime=time.strftime)
    monkeypatch.setattr(power_tab, "time", clock)
    monkeypatch.setattr(thd_tab, "time", clock)
    monkeypatch.setattr(power_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(freq_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(thd_tab, "wait", lambda *a, **k: None)


@pytest.fixture(autouse=True)
def no_dialogs(monkeypatch):
    out = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: out.append(a[2])))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: out.append(a[2])))
    return out


def _wait(app, cond, timeout=60.0):
    t0 = time.monotonic()
    while not cond() and time.monotonic() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert cond(), "condition not reached in time"


def _freq_cfg(**kw):
    c = dict(run=1, mode=0, freqs=[997.0], channels=[0, 1], power=1.0, level=1.0,
             p_start=0.1, ppd=6, n_harm=10, n_avg=1, bandwidth=80e3, record_length=65536,
             load=8.0, max_power=15.0, max_thd=50.0, gen_limit=12.0, simulate=True,
             open_timeout=1.0)
    c.update(kw)
    return SimpleNamespace(**c)


def _power_cfg(**kw):
    c = dict(freqs=[997.0], channels=[0, 1], p_start=0.5, ppd=3, n_harm=10, n_avg=1,
             bandwidth=80e3, record_length=65536, load=8.0, max_power=15.0, max_thd=50.0,
             gen_limit=12.0, simulate=True, open_timeout=1.0)
    c.update(kw)
    return SimpleNamespace(**c)


def _sim(cfg, seed=1):
    dev = power_tab.SimAmp(cfg)
    dev.rng = np.random.default_rng(seed)
    return dev


# --------------------------------------------------------------------------- FFT7-1
def test_fft7_1_fixed_power_retargets_lowered_max_power(app, monkeypatch):
    """Output power retargets to min(set power, Max. output power): a sweep at 1 W under
    a max lowered to 0.2 W levels to 0.2 W, not still aiming at 1 W."""
    cfg = _freq_cfg(freqs=[997.0, 2000.0], power=1.0, max_power=15.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = _sim(cfg)
    pts, state = [], {"trig": False}

    def fake_wait(seconds, should_stop=None):
        if not state["trig"] and dev.amp > 0.15:
            state["trig"] = True
            w.set_limits(max_power=0.2)
            if should_stop:
                should_stop()
            # the drive is cut at once to what 0.2 W needs at the measured gain (~20x)
            assert dev.amp <= math.sqrt(0.2 * cfg.load) / 20.0 * math.sqrt(2) * 1.05

    monkeypatch.setattr(freq_tab, "wait", fake_wait)
    w.point.connect(pts.append)
    reason = w._fixed_power(dev, dev.rates())
    assert state["trig"]
    assert len(pts) == 2
    for p in pts:
        assert p["target"] == pytest.approx(0.2)
        assert max(p["power"]) <= 0.2 * 1.05
        assert abs(p["power_ratio"] - 1) <= freq_tab.LEVEL_TOL + 0.01
        assert not p["off_target"] and not p["gen_limited"]
    assert reason == "2 frequencies at 200 mW"


def test_fft7_1_fixed_power_stops_before_next_point_over_lowered_max_thd(app, monkeypatch):
    """A Max. THD lowered after the first point stops the sweep with a THD reason before
    the next frequency is measured and emitted above the new limit."""
    cfg = _freq_cfg(freqs=[997.0, 2000.0], power=4.0, max_thd=50.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = _sim(cfg)
    pts, seen = [], []
    orig = freq_tab.FreqSweepWorker._measure

    def measure(self, dev, f, fs, rng, vin):
        seen.append(f)
        return orig(self, dev, f, fs, rng, vin)

    def on_point(p):
        pts.append(p)
        if len(pts) == 1:
            w.set_limits(max_thd=p["thd"][0] / 2)

    monkeypatch.setattr(freq_tab.FreqSweepWorker, "_measure", measure)
    w.point.connect(on_point)
    reason = w._fixed_power(dev, dev.rates())
    assert len(pts) == 1
    assert "THD above the" in reason and "limit" in reason
    assert all(abs(f - 997.0) < 1e-6 for f in seen), seen


# --------------------------------------------------------------------------- FFT7-2
def test_fft7_2_power_worker_clamps_max_power_during_settle(app, monkeypatch):
    """Max. output power lowered during a settle wait lowers the generator at once from
    the last gain, and the point is measured at the clamped drive (not the old one)."""
    cfg = _power_cfg(p_start=1.0, ppd=3, max_power=15.0)
    w = power_tab.PowerSweepWorker(cfg)
    dev = _sim(cfg)
    pts, state = [], {"trig": False, "amp": None}

    def fake_wait(seconds, should_stop=None):
        if not state["trig"] and dev.amp > 0.15:
            state["trig"] = True
            w.set_limits(max_power=0.2)
            if should_stop:
                should_stop()
            state["amp"] = dev.amp
            assert dev.amp <= math.sqrt(0.2 * cfg.load) / 20.0 * math.sqrt(2) * 1.05

    monkeypatch.setattr(power_tab, "wait", fake_wait)
    w.point.connect(pts.append)
    reason = w._sweep(dev, dev.rates(), 0, 997.0)
    assert state["trig"] and state["amp"] is not None
    assert reason == "power limit 200 mW reached"
    assert pts and max(pts[-1]["power"]) <= 0.2 * 1.10
    assert pts[-1].get("ramp_end") == reason


def test_fft7_2_fixed_power_clamps_max_power_during_settle(app, monkeypatch):
    """Same clamp in FreqSweepWorker._fixed_power: the point is taken at the new drive,
    re-levelled to the retargeted 0.2 W instead of the old 1 W."""
    cfg = _freq_cfg(freqs=[997.0], power=1.0, max_power=15.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = _sim(cfg)
    pts, state = [], {"trig": False, "amp": None}

    def fake_wait(seconds, should_stop=None):
        if not state["trig"] and dev.amp > 0.15:
            state["trig"] = True
            w.set_limits(max_power=0.2)
            if should_stop:
                should_stop()
            state["amp"] = dev.amp
            assert dev.amp <= math.sqrt(0.2 * cfg.load) / 20.0 * math.sqrt(2) * 1.05

    monkeypatch.setattr(freq_tab, "wait", fake_wait)
    w.point.connect(pts.append)
    reason = w._fixed_power(dev, dev.rates())
    assert state["trig"] and state["amp"] is not None
    assert len(pts) == 1
    p = pts[0]
    assert max(p["power"]) <= 0.2 * 1.05
    assert p["target"] == pytest.approx(0.2)
    assert p["power_ratio"] == pytest.approx(1.0, abs=0.05)
    assert not p["gen_limited"]
    assert reason == "1 frequencies at 200 mW"


# --------------------------------------------------------------------------- FFT7-3
def test_fft7_3_power_bandwidth_limit_reasons_warn_from_start(app):
    """A power-bandwidth ramp stopped by a limit already in force at Start (generator or
    power limit) warns in the final status, not 'Done — N frequencies' clean."""
    cfg = _freq_cfg(mode=1, freqs=[997.0], level=10.0, p_start=1.0, ppd=3,
                    gen_limit=0.02, max_power=15.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = _sim(cfg)
    pts = []
    w.point.connect(pts.append)
    reason = w._power_bandwidth(dev, dev.rates())
    assert pts and pts[-1]["reason"] == "generator limit 0.02 V pk reached"
    assert reason.startswith("⚠") and "generator limit 0.02 V pk reached" in reason

    cfg = _freq_cfg(mode=1, freqs=[997.0], level=10.0, p_start=0.1, ppd=3,
                    max_power=0.05, gen_limit=12.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = _sim(cfg)
    pts = []
    w.point.connect(pts.append)
    reason = w._power_bandwidth(dev, dev.rates())
    assert pts and pts[-1]["reason"] == "power limit 50 mW reached"
    assert reason.startswith("⚠") and "power limit 50 mW reached" in reason


# --------------------------------------------------------------------------- FFT7-4
def test_fft7_4_check_band_low_uses_the_lowest_analysis_bin(app, no_dialogs):
    """A band above min(20 Hz, f/2) but below the lowest analysis bin (DC lobe / bin
    grid) is refused, instead of analyze() raising 'The analysis band is empty' later."""
    with pytest.raises(ValueError, match="lowest analysis bin"):
        power_tab.check_band_low([997.0], 20.1)
    with pytest.raises(ValueError, match="lowest analysis bin"):
        power_tab.check_band_low([20000.0], 48.0)
    power_tab.check_band_low([997.0], 30.0)          # enough room above the 20.86 Hz bin

    tab = freq_tab.FreqTab()
    try:
        tab.simulate.setChecked(True)
        tab.mode.setCurrentIndex(0)                  # fixed power: check_band not called
        tab.fstart.setText("990")
        tab.fstop.setText("1010")
        tab.bandwidth.setText("20.1")
        tab.start()
        assert tab.worker is None
        assert no_dialogs and "THD+N band high" in no_dialogs[-1]
        assert "lowest analysis bin" in no_dialogs[-1]
    finally:
        tab.close()


# --------------------------------------------------------------------------- FFT7-5
def test_fft7_5_freq_tab_start_clears_acquisition_line_and_buttons(app, monkeypatch,
                                                                   no_dialogs):
    """A new FreqTab start drops the previous acquisition line and disables Export and
    the reference button, even when the run fails before its first acquisition."""
    tab = freq_tab.FreqTab()
    try:
        tab.simulate.setChecked(True)
        tab.mode.setCurrentIndex(0)
        tab.fstart.setText("990")
        tab.fstop.setText("1010")
        tab.ppd.setValue(3)
        tab.power.setValue(0.1)
        tab.n_avg.setValue(1)
        tab.start()
        _wait(app, lambda: not tab.is_running())
        assert tab.points
        assert tab.acq_label.text() and tab.export_btn.isEnabled()
        assert tab.ref_btn.isEnabled()

        class Boom:
            def __init__(self, *a, **k):
                raise RuntimeError("boom before acquisition")

        monkeypatch.setattr(freq_tab, "SimAmp", Boom)
        tab.start()
        assert tab.acq_label.text() == ""
        assert not tab.export_btn.isEnabled()
        assert not tab.ref_btn.isEnabled()
        _wait(app, lambda: not tab.is_running())
        assert tab.acq_label.text() == ""
        assert not tab.export_btn.isEnabled()
        assert not tab.ref_btn.isEnabled()
        assert tab.status.text().startswith("Error:") and "boom" in no_dialogs[-1]
    finally:
        tab.close()


# --------------------------------------------------------------------------- FFT7-6
def test_fft7_6_unavailable_harmonic_note_is_not_a_vrms_value(app):
    """An unavailable harmonic shows '–' in the value columns; its note is in the
    tooltip, not written into the V rms column."""
    tab = thd_tab.ThdTab()
    try:
        tab.simulate.setChecked(True)
        tab.freq.setText("997")
        tab.bandwidth.setText("2k")
        tab.band_low.setText("20")
        tab.n_harm.setValue(5)
        tab.n_avg.setValue(1)
        tab.record_length.setCurrentIndex(0)
        tab.start(False)
        _wait(app, lambda: not tab._running())
        assert tab.table.rowCount() >= 4
        found = False
        for i in range(tab.table.rowCount()):
            order = tab.table.item(i, 1).text()
            if order not in ("1 (fund.)", "2"):
                found = True
                vals = [tab.table.item(i, j).text() for j in (3, 4, 5)]
                assert vals == ["–", "–", "–"], (i, vals)
                tip = tab.table.item(i, 3).toolTip()
                assert "Not measured:" in tip and "above bandwidth" in tip
        assert found
    finally:
        tab.close()


# --------------------------------------------------------------------------- FFT7-7
def test_fft7_7_huge_finite_hint_refused_and_preview_agrees(app, no_dialogs):
    """A huge finite external hint (1e308) is refused at Start with a clear message, and
    the preview shows no plan instead of failing inside choose_acquisition later."""
    tab = thd_tab.ThdTab()
    try:
        tab.source.setCurrentIndex(1)
        tab.hint.setText("1e308")
        tab._update_preview()
        assert tab._preview_f0() is None
        assert tab.acq_label.text() == "–"
        with pytest.raises(ValueError, match="fundamental hint"):
            tab._read_settings(False)
        tab.start(False)
        assert tab.worker is None
        assert no_dialogs and "fundamental hint" in no_dialogs[-1]

        tab.hint.setText("997")
        tab._update_preview()
        assert tab._preview_f0() == pytest.approx(997.0)
        assert tab._read_settings(False).hint == pytest.approx(997.0)
    finally:
        tab.close()


# --------------------------------------------------------------------------- FFT7-8
def test_fft7_8_clear_results_clears_tile_tooltips(app):
    """_clear_results empties the old tiles' tooltips as well as their values."""
    tab = thd_tab.ThdTab()
    try:
        tab.simulate.setChecked(True)
        tab.n_avg.setValue(1)
        tab.record_length.setCurrentIndex(0)
        tab.start(False)
        _wait(app, lambda: not tab._running())
        assert tab.last is not None
        assert tab.tiles["mains"][0].toolTip()
        tab._clear_results()
        for key, (val, sub) in tab.tiles.items():
            assert val.text() == "–", key
            assert val.toolTip() == "", key
            assert sub.toolTip() == "", key
    finally:
        tab.close()


# --------------------------------------------------------------------------- FFT7-9
def test_fft7_9_dead_capture_vin_is_removed():
    assert not hasattr(power_tab.PowerSweepWorker, "_capture_vin")
