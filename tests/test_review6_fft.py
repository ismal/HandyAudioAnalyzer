"""Sixth review (2026-12), FFT / THD vs power / THD vs frequency findings:
LIM6-2, LIM6-4, LIM6-5, FFT6-1, FFT6-2, FFT6-3, FHI6-2, FHI6-6, SH6-10 (FFT part).
Simulation only: nothing here opens the HS3."""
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
import sequence_tab                                  # noqa: E402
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


def _wait(app, cond, timeout=30.0):
    t0 = time.monotonic()
    while not cond() and time.monotonic() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert cond(), "condition not reached in time"


def _fft_cfg(**kw):
    c = dict(source="gen", waveform="Sine", freq=997.0, amplitude=4.0, hint=None,
             channels=[0], range=8.0, coupling_ac=False, n_harm=5, n_avg=1,
             record_length=8192, window="bh7", bandwidth=None, f_low=20.0, auto_acq=True,
             bits=16, fs=None, simulate=True, sim_harm=[1.0, 0.5], sim_noise=50e-6,
             sim_hum=0.0, mains=50.0, continuous=False, open_timeout=1.0)
    c.update(kw)
    return SimpleNamespace(**c)


def _power_cfg(**kw):
    c = dict(run=1, mode=0, freqs=[997.0], channels=[0], power=1.0, level=1.0, p_start=0.1,
             ppd=3, n_harm=10, n_avg=1, bandwidth=80e3, record_length=65536, load=8.0,
             max_power=15.0, max_thd=50.0, gen_limit=12.0, simulate=True, open_timeout=1)
    c.update(kw)
    return SimpleNamespace(**c)


def _freq_cfg(**kw):
    c = dict(_power_cfg(freqs=[997.0], channels=[0], power=1.0, level=1.0, p_start=0.1,
                        ppd=3, n_avg=1, bandwidth=80e3).__dict__)
    c.update(kw)
    return SimpleNamespace(**c)


# --------------------------------------------------------------------------- LIM6-2
def test_lim6_2_pending_limit_adopted_before_start_gen(monkeypatch):
    cfg = _fft_cfg(amplitude=4.0)
    starts, caps = [], []
    orig_start, orig_cap = thd_tab.SimBackend.start_gen, thd_tab.SimBackend.capture

    def start_gen(self, kind, f, amplitude):
        starts.append(amplitude)
        return orig_start(self, kind, f, amplitude)

    def capture(self, should_stop=None):
        caps.append(self.amp)
        return orig_cap(self, should_stop)

    monkeypatch.setattr(thd_tab.SimBackend, "start_gen", start_gen)
    monkeypatch.setattr(thd_tab.SimBackend, "capture", capture)
    w = thd_tab.ThdWorker(cfg)
    results, failed = [], []
    w.result.connect(results.append)
    w.failed.connect(failed.append)
    w.set_amplitude(0.5)                 # lowered while opening
    w.run()
    assert not failed
    assert starts == [pytest.approx(0.5)]
    assert caps and max(caps) <= 0.5 + 1e-9
    assert results and results[0]["cfg"].amplitude == pytest.approx(0.5)
    assert results[0]["chans"][0]["res"].v1_rms == pytest.approx(0.5 / math.sqrt(2), rel=0.05)


def test_lim6_2_single_measure_restarts_average_at_new_limit(monkeypatch):
    cfg = _fft_cfg(amplitude=4.0, n_avg=2, range=None)
    holder = {}
    caps = []
    orig_cap = thd_tab.SimBackend.capture

    def capture(self, should_stop=None):
        caps.append(self.amp)
        if len(caps) == 1:               # lowered during the first (auto-range) capture
            holder["w"].set_amplitude(0.5)
        return orig_cap(self, should_stop)

    monkeypatch.setattr(thd_tab.SimBackend, "capture", capture)
    w = thd_tab.ThdWorker(cfg)
    holder["w"] = w
    results, failed = [], []
    w.result.connect(results.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed
    assert results and results[0]["cfg"].amplitude == pytest.approx(0.5)
    assert results[0]["chans"][0]["res"].v1_rms == pytest.approx(0.5 / math.sqrt(2), rel=0.05)
    assert all(a <= 0.5 + 1e-9 for a in caps[1:])


def test_lim6_2_continuous_result_cfg_is_frozen():
    cfg = _fft_cfg(amplitude=4.0, continuous=True, range=8.0)
    w = thd_tab.ThdWorker(cfg)
    results, failed = [], []

    def on_result(d):
        results.append(d)
        if len(results) == 1:
            w.set_amplitude(0.5)
        elif len(results) >= 2:
            w.stop()

    w.result.connect(on_result)
    w.failed.connect(failed.append)
    w.run()
    assert not failed and len(results) >= 2
    assert results[0]["cfg"].amplitude == pytest.approx(4.0)
    assert results[1]["cfg"].amplitude == pytest.approx(0.5)
    assert results[0]["cfg"] is not cfg and results[1]["cfg"] is not cfg
    assert results[0]["cfg"] is not results[1]["cfg"]
    assert results[1]["chans"][0]["res"].v1_rms == pytest.approx(0.5 / math.sqrt(2), rel=0.05)
    assert w.cfg.amplitude == pytest.approx(0.5)


# --------------------------------------------------------------------------- FFT6-1
def test_fft6_1_stop_before_start_gen_skips_generator_and_autorange(monkeypatch):
    cfg = _fft_cfg(amplitude=4.0, range=None)
    events = []
    orig_start, orig_cap = thd_tab.SimBackend.start_gen, thd_tab.SimBackend.capture

    def start_gen(self, kind, f, amplitude):
        events.append("start")
        return orig_start(self, kind, f, amplitude)

    def capture(self, should_stop=None):
        events.append("capture")
        return orig_cap(self, should_stop)

    monkeypatch.setattr(thd_tab.SimBackend, "start_gen", start_gen)
    monkeypatch.setattr(thd_tab.SimBackend, "capture", capture)
    w = thd_tab.ThdWorker(cfg)
    status, results, failed = [], [], []
    w.status.connect(status.append)
    w.result.connect(results.append)
    w.failed.connect(failed.append)
    w.stop()
    w.run()
    assert events == []
    assert results == [] and failed == []
    assert status and status[-1] == "Stopped"


def test_fft6_1_sim_capture_honours_stop():
    dev = thd_tab.SimBackend(_fft_cfg())
    with pytest.raises(InterruptedError):
        dev.capture(lambda: True)


def test_fft6_1_settle_wait_is_interruptible(monkeypatch):
    cfg = _fft_cfg(amplitude=4.0, range=8.0)
    starts = []
    orig_start = thd_tab.SimBackend.start_gen

    def start_gen(self, kind, f, amplitude):
        starts.append(amplitude)
        return orig_start(self, kind, f, amplitude)

    monkeypatch.setattr(thd_tab.SimBackend, "start_gen", start_gen)
    w = thd_tab.ThdWorker(cfg)
    waits = []

    def fake_wait(seconds, should_stop=None):
        waits.append(seconds)
        assert should_stop is not None
        w.stop()                         # Stop pressed while the generator settles
        if should_stop():
            raise thd_tab.Aborted

    monkeypatch.setattr(thd_tab, "wait", fake_wait)
    status, results, failed = [], [], []
    w.status.connect(status.append)
    w.result.connect(results.append)
    w.failed.connect(failed.append)
    w.run()
    assert starts == [pytest.approx(4.0)]
    assert waits and waits[0] == pytest.approx(0.2)
    assert results == [] and failed == []
    assert status and status[-1] == "Stopped"


# --------------------------------------------------------------------------- FFT6-2
def test_fft6_2_clear_results_resets_dual_plot_and_labels(app):
    tab = thd_tab.ThdTab()
    try:
        tab.simulate.setChecked(True)
        tab.channel.setCurrentText("CH1 + CH2")
        tab.n_avg.setValue(1)
        tab.record_length.setCurrentIndex(0)
        tab.start(False)
        _wait(app, lambda: not tab._running())
        pi = tab.spec_plot.getPlotItem()
        assert tab.last is not None and tab._dual()
        assert pi.getAxis("right").isVisible()
        assert tab.spec_vb.area_x_only
        assert pi.getAxis("left").labelText == "CH1 level"
        tab.cursor_label.setText("old cursor")
        tab._clear_results()
        assert tab.last is None and not tab._dual()
        assert not pi.getAxis("right").isVisible()
        assert not tab.spec_vb.area_x_only
        assert pi.getAxis("left").labelText == "Level"
        assert tab.info_label.text() == ""
        assert tab.cursor_label.text().strip() == ""
        assert tab._labels == []
    finally:
        tab.close()


# --------------------------------------------------------------------------- FFT6-3
def test_fft6_3_clear_empties_key_and_acq_label(app):
    tab = power_tab.PowerTab()
    try:
        tab.acq_label.setText("997 Hz: 16 bit · 48.8 kSa/s")
        tab._on_point(dict(freq=997.0, vin=0.1, chs=[0], v1=[2.83, float("nan")],
                           power=[1.0, float("nan")], thd=[0.1, float("nan")],
                           thdn=[0.2, float("nan")], h=[{2: 0.05, 3: 0.02}, {}],
                           clip=[False, False], range=[8.0, 0.0],
                           thd_limit=[False, False]))
        assert "997 Hz" in tab.key_label.text()
        tab._clear()
        assert tab.acq_label.text() == ""
        assert "997" not in tab.key_label.text()
    finally:
        tab.close()


# --------------------------------------------------------------------------- LIM6-4
def test_lim6_4_power_measure_restarts_when_limit_lowered_during_captures():
    cfg = _power_cfg(n_avg=2, power=4.0, max_thd=50.0, gen_limit=12.0)
    w = power_tab.PowerSweepWorker(cfg)
    dev = power_tab.SimAmp(cfg)
    w._start_drive(dev, 997.0, 0.5)       # generator at 0.5 V rms (0.707 V pk)
    amps, state = [], {"lowered": False}
    orig_cap = dev.capture

    def capture(should_stop=None):
        amps.append(dev.amp)
        if not state["lowered"] and len(amps) == 3:
            state["lowered"] = True
            w.set_gen_limit(0.3)          # lowered during the n_avg captures
            if should_stop:
                should_stop()
        return orig_cap(should_stop)

    dev.capture = capture
    p = w._measure(dev, 997.0, 100e3, [8.0], 0.5)
    assert state["lowered"]
    assert p["vin"] == pytest.approx(0.3 / math.sqrt(2), rel=1e-6)
    # the final average is at the new drive (v1 around 4 V rms, not the old ~8 V)
    assert 3.0 < p["v1"][0] < 5.0
    assert p["power"][0] == pytest.approx(p["v1"][0] ** 2 / cfg.load, rel=1e-9)
    assert all(a <= 0.3 + 1e-9 for a in amps[3:])


def test_lim6_4_freq_fixed_power_does_not_relabel_old_captures(monkeypatch):
    cfg = _freq_cfg(mode=0, power=4.0, max_thd=50.0, gen_limit=12.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = power_tab.SimAmp(cfg)
    pts, state = [], {"trig": False, "vin": None}
    orig = freq_tab.FreqSweepWorker._measure

    def measure(self, dev, f, fs, rng, vin):
        p = orig(self, dev, f, fs, rng, vin)
        if not state["trig"] and vin * math.sqrt(2) > 0.3:
            state["trig"] = True
            state["vin"] = vin
            self.set_gen_limit(0.3)       # lowered just after the captures finished
        return p

    monkeypatch.setattr(freq_tab.FreqSweepWorker, "_measure", measure)
    w.point.connect(pts.append)
    reason = w._fixed_power(dev, dev.rates())
    assert state["trig"]
    assert "generator limit 0.3 V pk reached" in reason
    assert reason.startswith("⚠")
    assert pts and pts[-1]["gen_limited"]
    # the point keeps the drive it was measured at, not the new lower limit
    assert pts[-1]["vin"] == pytest.approx(state["vin"])
    assert pts[-1]["vin"] * math.sqrt(2) > 0.3 + 1e-6


def test_lim6_4_power_sweep_does_not_relabel_old_captures(monkeypatch):
    cfg = _power_cfg(p_start=4.0, ppd=3, max_thd=50.0, gen_limit=12.0)
    w = power_tab.PowerSweepWorker(cfg)
    dev = power_tab.SimAmp(cfg)
    pts, state = [], {"trig": False, "vin": None}
    orig = power_tab.PowerSweepWorker._measure

    def measure(self, dev, f, fs, rng, vin):
        p = orig(self, dev, f, fs, rng, vin)
        if not state["trig"] and vin * math.sqrt(2) > 0.3:
            state["trig"] = True
            state["vin"] = vin
            self.set_gen_limit(0.3)
        return p

    monkeypatch.setattr(power_tab.PowerSweepWorker, "_measure", measure)
    w.point.connect(pts.append)
    reason = w._sweep(dev, dev.rates(), 0, 997.0)
    assert state["trig"]
    assert "generator limit 0.3 V pk reached" in reason
    assert pts and pts[-1]["vin"] == pytest.approx(state["vin"])
    assert pts[-1]["vin"] * math.sqrt(2) > 0.3 + 1e-6


# --------------------------------------------------------------------------- LIM6-5
class FakeSetup:
    def __init__(self, gen=12.0, load=8.0, maxp=15.0, maxt=10.0):
        self.gen, self.load, self.maxp, self.maxt = gen, load, maxp, maxt

    def load_ohm(self):
        return self.load

    def max_power_w(self):
        return self.maxp

    def max_thd_pct(self):
        return self.maxt

    def gen_limit_vpk(self):
        return self.gen

    def mains_hz(self):
        return 50.0


@pytest.mark.parametrize("cls", [power_tab.PowerTab, freq_tab.FreqTab])
def test_lim6_5_update_from_setup_pushes_limits_and_load(app, cls):
    tab = cls()
    try:
        class FakeWorker:
            def __init__(self):
                self.kw = None

            def isRunning(self):
                return True

            def set_limits(self, **kw):
                self.kw = kw

        w = FakeWorker()
        tab.setup = FakeSetup(gen=0.5, load=4.0, maxp=2.0, maxt=1.5)
        tab.worker = w
        tab.update_from_setup()
        assert w.kw == dict(load=4.0, max_power=2.0, max_thd=1.5, gen_limit=0.5)
    finally:
        tab.worker = None
        tab.close()


def test_lim6_5_power_worker_adopts_lowered_max_thd(monkeypatch):
    cfg = _power_cfg(p_start=0.1, ppd=3, max_thd=10.0, max_power=15.0)
    w = power_tab.PowerSweepWorker(cfg)
    dev = power_tab.SimAmp(cfg)
    pts, state = [], {"lowered": False}
    orig = power_tab.PowerSweepWorker._measure

    def measure(self, dev, f, fs, rng, vin):
        p = orig(self, dev, f, fs, rng, vin)
        if not state["lowered"] and p["power"][0] > 0.15:
            state["lowered"] = True
            self.set_limits(max_thd=0.5)  # what update_from_setup pushes mid-sweep
        return p

    monkeypatch.setattr(power_tab.PowerSweepWorker, "_measure", measure)
    w.point.connect(pts.append)
    reason = w._sweep(dev, dev.rates(), 0, 997.0)
    assert state["lowered"]
    assert reason == "THD limit 0.5 % reached"
    assert cfg.max_thd == 0.5
    assert max(p["power"][0] for p in pts) < 2.0      # old limit climbed to ~10 W


def test_lim6_5_power_worker_adopts_lowered_max_power(monkeypatch):
    cfg = _power_cfg(p_start=0.1, ppd=3, max_power=15.0, max_thd=50.0)
    w = power_tab.PowerSweepWorker(cfg)
    dev = power_tab.SimAmp(cfg)
    pts, state = [], {"lowered": False}
    orig = power_tab.PowerSweepWorker._measure

    def measure(self, dev, f, fs, rng, vin):
        p = orig(self, dev, f, fs, rng, vin)
        if not state["lowered"] and p["power"][0] > 0.15:
            state["lowered"] = True
            self.set_limits(max_power=0.5)
        return p

    monkeypatch.setattr(power_tab.PowerSweepWorker, "_measure", measure)
    w.point.connect(pts.append)
    reason = w._sweep(dev, dev.rates(), 0, 997.0)
    assert state["lowered"]
    assert reason == "power limit 500 mW reached"
    assert cfg.max_power == 0.5
    assert max(p["power"][0] for p in pts) < 1.0


def test_lim6_5_changed_load_is_refused_and_stops():
    cfg = _power_cfg()
    w = power_tab.PowerSweepWorker(cfg)
    dev = power_tab.SimAmp(cfg)
    w.set_limits(load=4.0)
    reason = w._sweep(dev, dev.rates(), 0, 997.0)
    assert reason.startswith("load changed")
    assert "8" in reason and "4" in reason and "stop" in reason
    assert cfg.load == 8.0
    assert dev.amp == 0.0                 # refused before the generator was driven


def test_lim6_5_freq_worker_adopts_lowered_max_thd(monkeypatch):
    cfg = _freq_cfg(mode=0, power=4.0, max_thd=50.0, max_power=15.0, gen_limit=12.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = power_tab.SimAmp(cfg)
    pts, state = [], {"lowered": False}
    orig = freq_tab.FreqSweepWorker._measure

    def measure(self, dev, f, fs, rng, vin):
        p = orig(self, dev, f, fs, rng, vin)
        if not state["lowered"] and p["power"][0] > 1.0:
            state["lowered"] = True
            self.set_limits(max_thd=0.3)
        return p

    monkeypatch.setattr(freq_tab.FreqSweepWorker, "_measure", measure)
    w.point.connect(pts.append)
    reason = w._fixed_power(dev, dev.rates())
    assert state["lowered"]
    assert "0.3 % limit" in reason
    assert cfg.max_thd == 0.3
    assert pts and pts[-1]["thd"][0] > 0.3


def test_lim6_5_freq_power_bandwidth_uses_pushed_max_power():
    cfg = _freq_cfg(mode=1, power=1.0, level=10.0, p_start=0.1, ppd=3, max_power=15.0,
                    max_thd=50.0, gen_limit=12.0)
    w = freq_tab.FreqSweepWorker(cfg)
    w.set_limits(max_power=0.5)
    dev = power_tab.SimAmp(cfg)
    pts = []
    w.point.connect(pts.append)
    w._power_bandwidth(dev, dev.rates())
    assert pts and pts[-1]["reason"] == "power limit 500 mW reached"
    assert cfg.max_power == 0.5


# --------------------------------------------------------------------------- FHI6-2
@pytest.mark.parametrize("mains", [50.0, 60.0])
def test_fhi6_2_grid_stays_inside_range_and_band(mains):
    g = freq_tab.freq_grid(20, 40e3, 6, mains)
    assert min(g) >= 20 - 1e-9 and max(g) <= 40e3 + 1e-9
    g20 = freq_tab.freq_grid(20, 20e3, 6, mains)
    assert min(g20) >= 20 - 1e-9 and max(g20) <= 20e3 + 1e-9
    plain = np.geomspace(20, 20e3, len(g20))
    for f, f0 in zip(g20, plain):
        assert abs(f / f0 - 1) <= 0.04 + 1e-9
        assert freq_tab.mains_clearance(f, mains) >= 2.0
    gb = freq_tab.freq_grid(20, 40e3, 6, mains, band=80e3)
    assert min(gb) >= 20 - 1e-9 and max(gb) <= 40e3 + 1e-9
    assert all(2 * f <= 80e3 + 1e-9 for f in gb)


def test_fhi6_2_power_bandwidth_40k_needs_the_3rd_harmonic_in_the_band(app, monkeypatch,
                                                                       no_dialogs):
    """Up to 40 kHz with an 80 kHz band only H2 of the top points counts: a push-pull
    amplifier's clipping is H3, so the THD limit could not end the ramp. Refused with the band
    to set (review DS19-1); with that band it starts, and the top frequency is kept (FHI6-2)."""
    started = []
    monkeypatch.setattr(freq_tab.FreqSweepWorker, "start", lambda self: started.append(1))
    monkeypatch.setattr(freq_tab.FreqSweepWorker, "isRunning", lambda self: False)
    tab = freq_tab.FreqTab()
    try:
        tab.simulate.setChecked(True)
        tab.mode.setCurrentIndex(1)
        tab.fstart.setText("20")
        tab.fstop.setText("40k")
        tab.bandwidth.setText("80k")
        tab.start()
        assert not started and len(no_dialogs) == 1 and "3rd harmonic" in str(no_dialogs[0])
        assert "120 kHz" in str(no_dialogs[0])
        no_dialogs.clear()
        tab.bandwidth.setText("120k")
        tab.start()
        assert not no_dialogs, no_dialogs
        assert started == [1]
        freqs = tab.cfg.freqs
        assert 39e3 < max(freqs) <= 40e3 and all(3 * f <= 120e3 + 1e-6 for f in freqs)
    finally:
        tab.worker = None
        tab.close()


# --------------------------------------------------------------------------- FHI6-6
def test_fhi6_6_fixed_power_generator_limit_and_off_target_warn(app, monkeypatch):
    # generator limit lowered mid-levelling
    cfg = _freq_cfg(mode=0, power=5.0, max_thd=50.0, gen_limit=12.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = power_tab.SimAmp(cfg)
    state = {"trig": False}

    def fake_wait(seconds, should_stop=None):
        if not state["trig"] and dev.amp > 0.3:
            state["trig"] = True
            w.set_gen_limit(0.3)
            if should_stop:
                should_stop()

    monkeypatch.setattr(freq_tab, "wait", fake_wait)
    reason = w._fixed_power(dev, dev.rates())
    assert state["trig"]
    assert reason.startswith("⚠") and "generator limit 0.3 V pk reached" in reason
    assert not sequence_tab.step_ok(reason)
    assert not sequence_tab.step_ok("Done — " + reason)

    # a point that stays off the set power
    monkeypatch.setattr(freq_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(freq_tab, "LEVEL_STEPS_MAX", 2)
    cfg = _freq_cfg(mode=0, power=8.0, max_thd=50.0, gen_limit=12.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = power_tab.SimAmp(cfg)
    pts = []
    w.point.connect(pts.append)
    reason = w._fixed_power(dev, dev.rates())
    assert "off it" in reason and reason.startswith("⚠")
    assert pts and pts[0]["off_target"]
    assert not sequence_tab.step_ok(reason)


def test_fhi6_6_fixed_power_generator_limit_from_start_warns(app):
    cfg = _freq_cfg(mode=0, power=5.0, max_thd=50.0, gen_limit=0.02)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = power_tab.SimAmp(cfg)
    pts = []
    w.point.connect(pts.append)
    reason = w._fixed_power(dev, dev.rates())
    assert pts and pts[-1]["gen_limited"]
    assert reason.startswith("⚠") and "generator limit" in reason
    assert not sequence_tab.step_ok(reason)
    assert not sequence_tab.step_ok("Done — " + reason)
    tab = freq_tab.FreqTab()
    try:
        tab.cfg, tab.mode_of_points, tab.points = cfg, 0, pts
        tab._update_summary()
        assert "⚠ generator limit" in tab.summary.text()
    finally:
        tab.close()


def test_fhi6_6_power_bandwidth_generator_limit_warns(app, monkeypatch):
    cfg = _freq_cfg(mode=1, power=1.0, level=10.0, p_start=1.0, ppd=3, gen_limit=12.0,
                    max_thd=50.0, max_power=15.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = power_tab.SimAmp(cfg)
    pts, state = [], {"trig": False}
    orig = freq_tab.FreqSweepWorker._measure

    def measure(self, dev, f, fs, rng, vin):
        p = orig(self, dev, f, fs, rng, vin)
        if not state["trig"] and vin * math.sqrt(2) > 0.3:
            state["trig"] = True
            self.set_gen_limit(0.3)
            self._adopt_gen_limit(dev)
        return p

    monkeypatch.setattr(freq_tab.FreqSweepWorker, "_measure", measure)
    w.point.connect(pts.append)
    reason = w._power_bandwidth(dev, dev.rates())
    assert state["trig"]
    assert reason.startswith("⚠") and "generator limit 0.3 V pk reached" in reason
    assert not sequence_tab.step_ok(reason)
    assert not sequence_tab.step_ok("Done — " + reason)


# --------------------------------------------------------------------------- DSP6-2
def test_dsp6_2_power_tab_refuses_an_empty_thdn_band(app, no_dialogs):
    tab = power_tab.PowerTab()
    try:
        tab.simulate.setChecked(True)
        tab.freqs.setText("997")
        tab.bandwidth.setText("0")
        tab.start()
        assert tab.worker is None and no_dialogs
        with pytest.raises(ValueError, match="band"):
            power_tab.check_band_low([997.0], 0.0)
        with pytest.raises(ValueError, match="low edge"):
            power_tab.check_band_low([10.0], 5.0)
        power_tab.check_band_low([997.0], 20e3)
    finally:
        tab.close()


# --------------------------------------------------------------------------- SH6-10
def test_sh6_10_overflowing_frequency_text_is_graceful(app):
    tab = thd_tab.ThdTab()
    try:
        tab.freq.setText("1e999")        # textChanged -> preview slot, must not raise
        tab._update_preview()
        assert tab.acq_label.text() == "–"
        assert tab._preview_f0() is None
        tab.auto_acq.setChecked(False)
        tab.fs_edit.setText("1e999")
        tab._update_preview()
        assert tab.acq_label.text() == "Invalid sample rate"
        tab.auto_acq.setChecked(True)
        with pytest.raises(ValueError):
            tab._read_settings(False)
        tab.source.setCurrentIndex(1)
        tab.hint.setText("1e999")
        with pytest.raises(ValueError):
            tab._read_settings(False)
        tab.hint.setText("0")
        assert tab._read_settings(False).hint is None
        tab.source.setCurrentIndex(0)
        tab.freq.setText("997")
        tab.bandwidth.setText("1e999")
        with pytest.raises(ValueError):
            tab._read_settings(False)
        tab.bandwidth.setText("")
        tab.band_low.setText("1e999")
        with pytest.raises(ValueError):
            tab._read_settings(False)
        tab.band_low.setText("20")
        tab.auto_acq.setChecked(False)
        tab.fs_edit.setText("1e999")
        with pytest.raises(ValueError):
            tab._read_settings(False)
    finally:
        tab.close()


def test_sh6_10_finite_checks_also_work_if_parser_returns_inf(app, monkeypatch):
    tab = thd_tab.ThdTab()
    orig = thd_tab.parse_freq
    monkeypatch.setattr(thd_tab, "parse_freq",
                        lambda text: float("inf") if "999" in text else orig(text))
    try:
        tab.freq.setText("1e999")
        tab._update_preview()
        assert tab.acq_label.text() == "–"
        assert tab._preview_f0() is None
        with pytest.raises(ValueError):
            tab._read_settings(False)
        tab.source.setCurrentIndex(1)
        tab.hint.setText("1e999")
        with pytest.raises(ValueError):
            tab._read_settings(False)
    finally:
        tab.close()
