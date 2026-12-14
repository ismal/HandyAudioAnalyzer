"""Fifth review (2026-12), LIVE5-1: lowering the Amplifier tab's generator limit while a
THD vs power or THD vs frequency sweep is running must reach the running worker, lower the
generator at once when it is driven above the new limit, and end the sweep with the
generator-limit reason.

Simulation only: nothing here opens the HS3. Each test fails on the code before the fix.
"""
import math
import os
import sys
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                             # noqa: E402
import pytest                                                  # noqa: E402
from PySide6.QtWidgets import QApplication                     # noqa: E402

import freq_tab                                                # noqa: E402
import power_tab                                               # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def fast(app, monkeypatch):
    """No simulated capture time (the settling wait stays real so the run stays live)."""
    clock = SimpleNamespace(sleep=lambda s: None, strftime=time.strftime)
    monkeypatch.setattr(power_tab, "time", clock)


def _pump(app, cond, timeout=20.0):
    t0 = time.monotonic()
    while not cond() and time.monotonic() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert cond(), "condition not reached in time"


class FakeSetup:
    def __init__(self, gen=12.0):
        self.gen = gen

    def load_ohm(self):
        return 8.0

    def max_power_w(self):
        return 15.0

    def max_thd_pct(self):
        return 10.0

    def gen_limit_vpk(self):
        return self.gen

    def mains_hz(self):
        return 50.0


def _cfg(**kw):
    c = dict(run=1, mode=0, freqs=[997.0], channels=[0, 1], power=1.0, level=1.0,
             p_start=0.1, ppd=6, n_harm=10, n_avg=1, bandwidth=80e3,
             record_length=65536, load=8.0, max_power=15.0, max_thd=10.0,
             gen_limit=12.0, simulate=True, open_timeout=1)
    c.update(kw)
    return SimpleNamespace(**c)


def _sim(cfg, seed=1):
    dev = power_tab.SimAmp(cfg)
    dev.rng = np.random.default_rng(seed)
    return dev


class _Recorder:
    """Records simulator amplitudes after the limit has been lowered."""

    def __init__(self, monkeypatch, limit=0.3):
        self.limit = limit
        self.enabled = False
        self.lock = threading.Lock()
        self.amps = []
        self.high = []
        cls = power_tab.SimAmp
        orig_set, orig_start, orig_cap = cls.set_amplitude, cls.start_gen, cls.capture

        def note(a):
            with self.lock:
                if self.enabled:
                    self.amps.append(a)
                    if a > self.limit * (1 + 1e-6):
                        self.high.append(a)

        def start_gen(dev, kind, f, amplitude):
            note(amplitude)
            return orig_start(dev, kind, f, amplitude)

        def set_amplitude(dev, a):
            note(a)
            return orig_set(dev, a)

        def capture(dev, should_stop=None):
            with self.lock:
                if self.enabled and dev.amp > self.limit * (1 + 1e-6):
                    self.high.append(dev.amp)
            return orig_cap(dev, should_stop)

        monkeypatch.setattr(cls, "start_gen", start_gen)
        monkeypatch.setattr(cls, "set_amplitude", set_amplitude)
        monkeypatch.setattr(cls, "capture", capture)


# --------------------------------------------------------------------------- #
# THD vs power
# --------------------------------------------------------------------------- #
def test_live_limit_power_tab_lowered_mid_sweep(app, monkeypatch):
    """A running THD-vs-power sweep keeps the generator limit from Start; lowering it
    on the Amplifier tab mid-sweep must clamp the generator and end with that reason."""
    rec = _Recorder(monkeypatch)
    setup = FakeSetup(12.0)
    tab = power_tab.PowerTab()
    tab.setup = setup
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.freqs.setText("997")
    tab.p_start.setValue(0.2)
    tab.n_avg.setValue(1)
    tab.start()
    try:
        _pump(app, lambda: len(tab.points) >= 1 and tab.is_running())
        setup.gen = 0.3
        tab.update_from_setup()                    # what _apply_setup does mid-run
        with rec.lock:
            rec.enabled = True
        _pump(app, lambda: not tab.is_running())
        _pump(app, lambda: tab.status.text() not in ("Stopping…", "Ready"))
    finally:
        if tab.is_running():
            tab.stop()
            _pump(app, lambda: not tab.is_running())
        tab.close()
    assert rec.amps, "no generator amplitude was applied after lowering the limit"
    assert rec.high == [], rec.high
    assert "generator limit 0.3 V pk reached" in tab.status.text()
    assert tab.cfg.gen_limit == pytest.approx(0.3)


def test_live_limit_power_worker_lowers_at_once_while_settling(app, monkeypatch):
    """Direct worker test: lowering the limit while the generator is driven above it
    lowers the device before the next capture and ends the ramp with that reason."""
    cfg = _cfg(p_start=1.0, gen_limit=12.0)
    w = power_tab.PowerSweepWorker(cfg)
    dev = _sim(cfg)
    pts, state = [], {"triggered": False}
    w.point.connect(pts.append)

    def fake_wait(seconds, should_stop=None):
        if not state["triggered"] and dev.amp > 0.3:
            state["triggered"] = True
            w.set_gen_limit(0.3)
            if should_stop:
                should_stop()                      # what hs3_common.wait polls
            assert dev.amp <= 0.3 + 1e-9, "generator not lowered at once"
            assert cfg.gen_limit == pytest.approx(0.3)

    monkeypatch.setattr(power_tab, "wait", fake_wait)
    reason = w._sweep(dev, dev.rates(), 0, 997.0)
    assert state["triggered"], "the ramp never went above the new limit"
    assert "generator limit 0.3 V pk reached" in reason
    assert dev.amp <= 0.3 + 1e-9
    assert cfg.gen_limit == pytest.approx(0.3)


# --------------------------------------------------------------------------- #
# THD vs frequency
# --------------------------------------------------------------------------- #
def test_live_limit_freq_tab_lowered_mid_sweep(app, monkeypatch):
    """A running THD-vs-frequency (fixed power) sweep must follow a lowered generator
    limit and stop with the generator-limit reason instead of driving on."""
    rec = _Recorder(monkeypatch)
    setup = FakeSetup(12.0)
    tab = freq_tab.FreqTab()
    tab.setup = setup
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.mode.setCurrentIndex(0)
    tab.fstart.setText("1k")
    tab.fstop.setText("1.1k")
    tab.power.setValue(3.0)
    tab.n_avg.setValue(1)
    tab.start()
    try:
        _pump(app, lambda: len(tab.points) >= 1 and tab.is_running())
        setup.gen = 0.3
        tab.update_from_setup()
        with rec.lock:
            rec.enabled = True
        _pump(app, lambda: not tab.is_running())
        _pump(app, lambda: tab.status.text() not in ("Stopping…", "Ready"))
    finally:
        if tab.is_running():
            tab.stop()
            _pump(app, lambda: not tab.is_running())
        tab.close()
    assert rec.amps, "no generator amplitude was applied after lowering the limit"
    assert rec.high == [], rec.high
    assert "generator limit 0.3 V pk reached" in tab.status.text()
    assert tab.cfg.gen_limit == pytest.approx(0.3)
    assert tab.points and tab.points[-1]["gen_limited"]
    assert tab.points[-1]["vin"] <= 0.3 / math.sqrt(2) + 1e-9


def test_live_limit_freq_worker_lowers_at_once_while_settling(app, monkeypatch):
    """Direct FreqSweepWorker test: a lowered limit cuts the levelling at once, lowers
    the generator before the capture, and the point/result carry the real limit."""
    cfg = _cfg(mode=0, freqs=[997.0], power=5.0, max_thd=50.0, gen_limit=12.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = _sim(cfg)
    pts, state = [], {"triggered": False}
    w.point.connect(pts.append)

    def fake_wait(seconds, should_stop=None):
        if not state["triggered"] and dev.amp > 0.3:
            state["triggered"] = True
            w.set_gen_limit(0.3)
            if should_stop:
                should_stop()
            assert dev.amp <= 0.3 + 1e-9, "generator not lowered at once"
            assert cfg.gen_limit == pytest.approx(0.3)

    monkeypatch.setattr(freq_tab, "wait", fake_wait)
    reason = w._fixed_power(dev, dev.rates())
    assert state["triggered"], "the levelling never went above the new limit"
    assert "generator limit 0.3 V pk reached" in reason
    assert dev.amp <= 0.3 + 1e-9
    assert len(pts) == 1 and pts[0]["gen_limited"]
    assert pts[0]["vin"] <= 0.3 / math.sqrt(2) + 1e-9
    assert cfg.gen_limit == pytest.approx(0.3)


def test_live_limit_power_bandwidth_worker_lowered_mid_ramp(app, monkeypatch):
    """Power bandwidth shares _sweep: a limit lowered mid-ramp cuts it with the generator
    limit reason and stops the run instead of ramping the next frequency again."""
    cfg = _cfg(mode=1, freqs=[997.0], p_start=1.0, ppd=3, level=10.0, gen_limit=12.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = _sim(cfg)
    pts, state = [], {"triggered": False}
    w.point.connect(pts.append)
    orig_measure = freq_tab.FreqSweepWorker._measure

    def measure(self, dev, f, fs, rng, vin):
        p = orig_measure(self, dev, f, fs, rng, vin)
        if not state["triggered"] and vin * math.sqrt(2) > 0.3:
            state["triggered"] = True
            w.set_gen_limit(0.3)
            w._adopt_gen_limit(dev)
            assert dev.amp <= 0.3 + 1e-9
        return p

    monkeypatch.setattr(freq_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(freq_tab.FreqSweepWorker, "_measure", measure)
    w._power_bandwidth(dev, dev.rates())
    assert state["triggered"], "the ramp never went above the new limit"
    assert pts and pts[-1]["reason"] == "generator limit 0.3 V pk reached"
    assert dev.amp <= 0.3 + 1e-9
    assert cfg.gen_limit == pytest.approx(0.3)


# --------------------------------------------------------------------------- #
# update_from_setup robustness
# --------------------------------------------------------------------------- #
def test_update_from_setup_handles_none_setup_and_other_workers(app):
    for cls in (power_tab.PowerTab, freq_tab.FreqTab):
        tab = cls()
        try:
            class OtherWorker:
                def isRunning(self):
                    return True

            tab.worker = OtherWorker()
            tab.setup = None
            tab.update_from_setup()                # must not raise
            fake_calls = []

            class FakeWorker:
                def isRunning(self):
                    return True

                def set_gen_limit(self, lim):
                    fake_calls.append(lim)

            tab.worker = FakeWorker()
            tab.setup = FakeSetup(0.5)
            tab.update_from_setup()
            assert fake_calls == [0.5]
        finally:
            tab.close()
