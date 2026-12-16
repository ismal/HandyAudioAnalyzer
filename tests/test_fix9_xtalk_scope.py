"""Ninth-review findings for the Crosstalk and Oscilloscope tabs (BIC9-4, BOD9-8, BOD9-9).

Simulation, fake generators and fake workers only: nothing here opens the HS3.
"""
import math
import os
import sys
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bode_hs3  # noqa: E402
import crosstalk_tab as ct  # noqa: E402
import hs3_common  # noqa: E402
import scope_tab  # noqa: E402
import settings_store  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """No dialogs, and nothing written into the user's Documents."""
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(scope_tab.QMessageBox, name, staticmethod(lambda *a, **k: None))
        monkeypatch.setattr(ct.QMessageBox, name, staticmethod(lambda *a, **k: None))


def wait_until(app, cond, timeout=15.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    app.processEvents()
    return cond()


# --------------------------------------------------------------------------- BIC9-4
MARGIN = 1.05           # a capture may read 5 % over Max. output power (THD vs power's rule)


def _xt_cfg(**kw):
    cfg = dict(freqs=[20.0, 29.0, 43.0], direction=0, power=1.0, max_power=1.5,
               load=8.0, gen_limit=12.0, averages=2, resolution=14, simulate=True,
               mode="transfer", mains=50.0, record_length=10000, periods=20, run=1)
    cfg.update(kw)
    return SimpleNamespace(**cfg)


def _run_xt(monkeypatch, sim_cls, cfg):
    """Run the worker synchronously; log every measured point's driven-output power
    (V pk on CH1, v1² / 2R) and whether the gain stage was over (level emitted)."""
    log = []
    stage = {"sweep": False}
    real = bode_hs3.measure_point

    def logged(dev, f, args, rng):
        r = real(dev, f, args, rng)
        log.append((stage["sweep"], f, r["vin_pk"] ** 2 / 2 / args.load))
        return r

    monkeypatch.setattr(ct, "SimCrosstalk", sim_cls)
    monkeypatch.setattr(ct.bode_hs3, "measure_point", logged)
    w = ct.CrosstalkWorker(cfg)
    msgs, failed, pts = [], [], []
    w.status.connect(msgs.append)
    w.failed.connect(failed.append)
    w.point.connect(pts.append)
    w.level.connect(lambda *a: stage.__setitem__("sweep", True))
    w.run()
    return log, msgs, failed, pts


class _LowRolloff(ct.SimCrosstalk):
    """A 2nd-order high-pass at 30 Hz: the gain rises steeply from 20 Hz to 43 Hz (the
    reviewer's xt_overshoot.py)."""

    def amp_gain(self, f):
        s = 1j * f / 30.0
        return 20.0 * abs(s * s / (1 + 1.414 * s + s * s))


def test_bic9_4_level_raised_in_lf_rolloff_not_carried_over_max_power(monkeypatch):
    cfg = _xt_cfg()
    log, msgs, failed, pts = _run_xt(monkeypatch, _LowRolloff, cfg)
    assert not failed, failed
    assert msgs[-1] == "Done", msgs
    # before the fix: 2.9 W at 29 Hz with Max. output power 1.5 W
    worst = max(p for _, _, p in log)
    assert worst <= cfg.max_power * MARGIN, log
    assert len(pts) == 3
    for p in pts:                                   # still levelled to the 1 W target
        assert p["power"] == pytest.approx(1.0, rel=0.13), (p["freq"], p["power"])


def test_bic9_4_start_level_unit():
    c = SimpleNamespace(power=1.0, max_power=1.5, load=8.0)
    cap = math.sqrt(2 * 1.5 * 8.0) / 20.0           # Max. output power at gain 20
    assert ct.start_level(1.0, 20.0, c) == pytest.approx(cap)
    assert ct.start_level(0.1, 20.0, c) == 0.1      # a lower level is kept as it is
    c.max_power = None                              # no Max.: bounded by the target
    assert ct.start_level(1.0, 20.0, c) == pytest.approx(math.sqrt(2 * 1.0 * 8.0) / 20.0)
    assert ct.start_level(1.0, None, c) == 1.0
    # the capture check: 5 % allowed over Max. output power
    c.max_power = 1.0
    v = math.sqrt(2 * 1.0 * 8.0)
    assert not ct.over_max_power(v * 1.02, c)
    assert ct.over_max_power(v * 1.03, c)
    c.max_power = None
    assert not ct.over_max_power(100.0, c)


class _Resonance(ct.SimCrosstalk):
    """1.6× the gain at 2 kHz only: higher than anywhere before (2.56 W for 1 W)."""

    def amp_gain(self, f):
        return super().amp_gain(f) * (1.6 if 1.9e3 < f < 2.1e3 else 1.0)


def test_bic9_4_capture_above_max_power_is_relevelled_at_once(monkeypatch):
    cfg = _xt_cfg(freqs=[1e3, 2e3, 4e3], averages=4)
    log, msgs, failed, pts = _run_xt(monkeypatch, _Resonance, cfg)
    assert not failed, failed
    assert msgs[-1] == "Done", msgs
    over = [(f, p) for _, f, p in log if p > cfg.max_power * MARGIN]
    # the first capture at the resonance cannot be foreseen; before the fix all 4
    # captures of its average ran there before the re-level
    assert len(over) == 1, log
    for p in pts:
        assert p["power"] <= cfg.max_power * MARGIN, (p["freq"], p["power"])


class _Stuck(ct.SimCrosstalk):
    """The output stays at 3 W at 2 kHz whatever the generator does (a fault)."""

    def acquire(self, fs, n):
        if 1.9e3 < self.f < 2.1e3:
            self.amp = math.sqrt(2 * 3.0 * 8.0)
        return super().acquire(fs, n)


def test_bic9_4_output_staying_above_max_power_stops_the_sweep(monkeypatch):
    cfg = _xt_cfg(freqs=[1e3, 2e3, 4e3])
    log, msgs, failed, pts = _run_xt(monkeypatch, _Stuck, cfg)
    assert failed and "above the max. output power" in failed[0], (failed, msgs)
    assert "Done" not in msgs
    assert [p["freq"] for p in pts] == [pytest.approx(1e3, rel=0.01)]
    over = [p for _, _, p in log if p > cfg.max_power * MARGIN]
    assert len(over) == ct.POWER_TRIES + 1, log      # bounded


class _Compressing(ct.SimCrosstalk):
    """×200 small-signal gain, soft-limiting at 6 V pk: the 50 mV probe gives 5.6 V pk
    (1.9 W into 8 Ω) and reads the gain far too low."""
    G, VSAT = 200.0, 6.0

    def amp_gain(self, f):
        a = self._a
        if a <= 0:
            return self.G
        return self.VSAT * math.tanh(self.G * a / self.VSAT) / a


def test_bic9_4_gain_probe_above_max_power_remeasured_within_it(monkeypatch):
    cfg = _xt_cfg(freqs=[1e3, 2e3], power=0.8, max_power=1.0)
    log, msgs, failed, pts = _run_xt(monkeypatch, _Compressing, cfg)
    assert not failed, failed
    assert msgs[-1] == "Done", msgs
    gain_stage = [p for sweep, _, p in log if not sweep]
    assert gain_stage[0] > cfg.max_power * MARGIN      # the probe itself
    assert gain_stage[-1] <= cfg.max_power * MARGIN    # the gain used: within
    # before the fix the level came from the compressed probe gain: 1.4 W in the sweep
    sweep = [p for s, _, p in log if s]
    assert sweep and max(sweep) <= cfg.max_power * MARGIN, log


# --------------------------------------------------------------------------- BOD9-8
class _TypeGen:
    """Fake running generator (square wave) that logs stop() and amplitude writes."""
    has_frequency = has_amplitude = has_offset = True
    frequency_min, frequency_max = 1e-3, 2e6
    amplitude_min, amplitude_max = 0.0, 12.0
    offset_min, offset_max = -12.0, 12.0

    def __init__(self, log):
        self.__dict__["log"] = log
        self.__dict__["v"] = dict(amplitude=2.0, offset=0.0, signal_type=4, frequency=1e3,
                                  output_enable=True, is_running=True)

    def __getattr__(self, k):
        try:
            return self.__dict__["v"][k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, val):
        self.__dict__["v"][k] = val
        self.__dict__["log"].append((k, val))

    def start(self):
        self.__dict__["v"]["is_running"] = True
        self.__dict__["log"].append(("start", None))

    def stop(self):
        self.__dict__["v"]["is_running"] = False
        self.__dict__["log"].append(("stop", None))


def test_bod9_8_waveform_change_ramps_down_before_stop(monkeypatch):
    log = []
    gen = _TypeGen(log)
    monkeypatch.setattr(scope_tab, "ramp_down",
                        lambda g: log.append(("ramp", g.amplitude)), raising=False)
    hw = scope_tab.HwScope.__new__(scope_tab.HwScope)
    hw.lt = SimpleNamespace(ST_SINE=1, ST_SQUARE=4, ST_TRIANGLE=2, ST_DC=8, ST_NOISE=16)
    hw.gen = gen
    s = scope_tab.ScopeSettings(gen_on=True, gen_wave="Sine", gen_freq=1e3, gen_amp=2.0,
                                gen_offset=0.0)
    hw.set_generator(s)
    names = [k for k, _ in log]
    assert "ramp" in names and "stop" in names, log
    assert names.index("ramp") < names.index("stop"), log      # ramped, then stopped
    assert gen.signal_type == 1 and gen.amplitude == 2.0 and names[-1] == "start"


def test_bod9_8_missing_libtiepie_friendly_message(monkeypatch):
    class NoDriver:
        def __init__(self):
            raise ImportError("No module named 'libtiepie'")

    monkeypatch.setattr(scope_tab, "HwScope", NoDriver)
    monkeypatch.setattr(scope_tab.traceback, "print_exc", lambda *a, **k: None)
    w = scope_tab.ScopeWorker(scope_tab.ScopeSettings(simulate=False))
    failed = []
    w.failed.connect(failed.append)
    w.run()
    assert failed == [hs3_common.driver_error(ImportError("x"))], failed
    assert "ImportError" not in failed[0]


# --------------------------------------------------------------------------- BOD9-9
def test_bod9_9_stale_failure_after_synchronous_stop_shown_in_status(app, monkeypatch):
    class Failing(scope_tab.SimScope):
        def capture(self, abort):
            raise RuntimeError("HS3 lost")

    dialogs = []
    monkeypatch.setattr(scope_tab.QMessageBox, "critical",
                        staticmethod(lambda *a, **k: dialogs.append(a)))
    monkeypatch.setattr(scope_tab, "SimScope", Failing)
    monkeypatch.setattr(scope_tab.traceback, "print_exc", lambda *a, **k: None)
    tab = scope_tab.ScopeTab()
    try:
        tab.simulate.setChecked(True)
        tab.start_acquisition()
        w = tab.worker
        assert w.wait(5000)                 # failed: queued, the GUI processed no events
        tab.stop_acquisition(wait=True)     # as a tab change does
        assert not tab.is_running()
        for _ in range(50):
            app.processEvents()
            time.sleep(0.002)
        assert "HS3 lost" in tab.status.text(), tab.status.text()
        assert tab._status_is_error()
        assert dialogs == []                # no dialog over another tab
    finally:
        tab.stop_acquisition(wait=True)
        tab.close()


def test_bod9_9_stale_failure_not_shown_while_a_new_worker_runs(app):
    tab = scope_tab.ScopeTab()
    try:
        old = object()
        tab.worker = SimpleNamespace(isRunning=lambda: True)      # a new run
        tab._set_status("Running")
        tab.sender = lambda: old                                   # from the old worker
        tab._on_failed("HS3 lost")
        assert tab.status.text() == "Running"
        assert not tab._status_is_error()
    finally:
        tab.worker = None
        tab.close()


def test_bod9_9_stale_frames_still_dropped(app):
    tab = scope_tab.ScopeTab()
    try:
        tab.sender = lambda: object()       # an old worker, none running now
        tab._on_worker_status("Running…")
        tab._on_gen_state(dict(on=True, wave="Sine", freq=1e3, amp=1.0, offset=0.0))
        assert not tab.status.text().startswith("Running")
        assert tab.gen_actual.text() == ""
    finally:
        tab.close()
