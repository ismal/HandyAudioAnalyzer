"""Sixth review fixes for the Output impedance and Bias & balance tabs
(LIM6-1, BIC6-1, BIC6-2, BIC6-3, BIC6-4, BIC6-6).

Simulation only: nothing here opens the HS3."""
import os
import sys
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import balance_tab as bt  # noqa: E402
import impedance_tab as it  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _wait(app, cond, timeout=15):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert cond(), "condition not reached in time"


class FakeSetup:
    def __init__(self, gen=12.0, load=8.0, maxp=15.0):
        self.gen = gen
        self.load = load
        self.maxp = maxp

    def load_ohm(self):
        return self.load

    def max_power_w(self):
        return self.maxp

    def gen_limit_vpk(self):
        return self.gen

    def mains_hz(self):
        return 50.0


# --------------------------------------------------------------------------- LIM6-1
def test_amplitude_box_minimum_and_floor_of_gen_limit(app):
    """Before: a limit below 0.05 gave 0.05; 1.999 rounded the spin maximum up to 2.00
    so the value did not change and nothing was pushed."""
    tab = it.ZoutTab()
    setup = FakeSetup(gen=12.0)
    tab.setup = setup
    tab.update_from_setup()
    assert tab.amplitude.minimum() == pytest.approx(0.01)

    setup.gen = 0.01
    tab.update_from_setup()
    assert tab.amplitude.maximum() == pytest.approx(0.01)
    assert tab.amplitude.value() == pytest.approx(0.01)

    setup.gen = 0.03
    tab.update_from_setup()
    assert tab.amplitude.maximum() == pytest.approx(0.03)
    assert tab.amplitude.value() <= 0.03 + 1e-9

    # 1.999 rounds DOWN to the 2-decimal box; the value is clamped and pushed
    setup.gen = 12.0
    tab.update_from_setup()
    tab.amplitude.setValue(2.0)
    setup.gen = 1.999
    tab.update_from_setup()
    assert tab.amplitude.maximum() == pytest.approx(1.99)
    assert tab.amplitude.value() == pytest.approx(1.99)
    assert tab.amplitude.value() <= 1.999
    tab.close()


def test_zout_worker_clamps_drive_to_gen_limit():
    """The worker itself never drives above cfg.gen_limit, even if cfg.amplitude is
    above it (no UI clamp involved)."""
    cfg = SimpleNamespace(
        method=it.INJECTION, r1=8.0, r2=16.0, rs=22.0, load=8.0, channel=0, run=1,
        freqs=[1e3], amplitude=2.0, averages=1, resolution=14, simulate=True,
        mode="transfer", mains=50.0, record_length=10000, periods=20, gen_limit=0.01)
    w = it.ZoutWorker(cfg)
    amps = []
    orig = it.SimInjection.acquire

    def acquire(self, *a, **k):
        amps.append(self.amp)
        return orig(self, *a, **k)

    # SimInjection inherits bode_hs3.Simulated's acquire; patch at the class used
    it.SimInjection.acquire = acquire
    try:
        pts = []
        w.point.connect(pts.append)
        w.failed.connect(lambda m: pytest.fail(m))
        w.run()
    finally:
        it.SimInjection.acquire = orig
    assert pts and amps
    assert max(amps) <= 0.01 + 1e-9
    assert pts[0]["v1"] <= 0.01 * 1.01


def test_zout_lowered_limit_1999_pushes_and_reaches_running_worker(app, monkeypatch):
    """A limit of 1.999 V pk must clamp the box down (1.99) and reach the running
    worker; before, the box did not change and nothing was pushed."""
    tab = it.ZoutTab()
    setup = FakeSetup(gen=12.0)
    tab.setup = setup
    tab.update_from_setup()
    tab.method.setCurrentIndex(it.INJECTION)
    tab.simulate.setChecked(True)
    tab.fstart.setText("100")
    tab.fstop.setText("1k")
    tab.ppd.setValue(4)
    tab.averages.setValue(1)
    tab.amplitude.setValue(2.0)

    pushed = []
    orig_set = it.SimInjection.set_amplitude

    def set_amplitude(self, a):
        pushed.append(a)
        return orig_set(self, a)

    monkeypatch.setattr(it.SimInjection, "set_amplitude", set_amplitude)
    pts = []
    tab.start()
    try:
        tab.worker.point.connect(pts.append)
        _wait(app, lambda: len(pts) >= 1)
        setup.gen = 1.999
        tab.update_from_setup()
        assert tab.amplitude.value() == pytest.approx(1.99)
        _wait(app, lambda: len(pts) >= 2)
        tab.stop()
        _wait(app, lambda: not tab.is_running())
    finally:
        tab.stop()
        if tab.is_running():
            _wait(app, lambda: not tab.is_running())
        tab.close()
    assert pushed and min(pushed) <= 1.99 + 1e-9
    assert tab.worker is not None and tab.worker.cfg.amplitude <= 1.99 + 1e-9
    assert pts[-1]["v1"] <= 1.99 * 1.01


# --------------------------------------------------------------------------- BIC6-1
def test_two_load_amplitude_is_capped_and_refused_above_cap(app, monkeypatch):
    msgs = []
    monkeypatch.setattr(it.QMessageBox, "warning",
                        staticmethod(lambda *a: msgs.append(a[2])))
    tab = it.ZoutTab()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(it.TWO_LOADS)
    assert tab.amplitude.maximum() <= it.TWO_LOADS_MAX_VPK + 1e-9
    tab.amplitude.setValue(12.0)
    assert tab.amplitude.value() <= it.TWO_LOADS_MAX_VPK + 1e-9
    tab.r1.setValue(8.0)
    tab.r2.setValue(16.0)
    # bypass the box cap: start() must still refuse a two-load level of 12 V pk
    tab.amplitude.setMaximum(12.0)
    tab.amplitude.setValue(12.0)
    tab.start()
    assert not tab.is_running() and tab.worker is None
    assert msgs and "input" in msgs[0].lower() and "v pk" in msgs[0].lower()
    tab.close()


def test_two_load_rejects_near_short_r2(app, monkeypatch):
    msgs = []
    monkeypatch.setattr(it.QMessageBox, "warning",
                        staticmethod(lambda *a: msgs.append(a[2])))
    tab = it.ZoutTab()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(it.TWO_LOADS)
    tab.r1.setValue(8.0)
    tab.r2.setValue(0.01)
    tab.amplitude.setValue(0.1)
    tab.start()
    assert not tab.is_running() and tab.worker is None
    assert msgs and "near short" in msgs[0].lower() and "r2" in msgs[0].lower()
    tab.close()


def test_two_load_worker_caps_drive_too(app):
    cfg = SimpleNamespace(
        method=it.TWO_LOADS, r1=8.0, r2=16.0, freqs=[1e3], channel=0, rs=22.0,
        load=8.0, amplitude=12.0, averages=1, resolution=12, simulate=True,
        mode="transfer", mains=50.0, record_length=10000, periods=20, run=1,
        gen_limit=12.0)
    w = it.ZoutWorker(cfg)
    starts = []
    orig = it.SimTwoLoad.start_generator

    def start_generator(self, f, a):
        starts.append(a)
        return orig(self, f, a)

    it.SimTwoLoad.start_generator = start_generator
    try:
        w.swap.connect(lambda r1, r2: w.proceed())
        w.failed.connect(lambda m: pytest.fail(m))
        w.run()
    finally:
        it.SimTwoLoad.start_generator = orig
    assert starts == [pytest.approx(it.TWO_LOADS_MAX_VPK)] * 2


# --------------------------------------------------------------------------- BIC6-4
def test_injection_rs_minimum_amplitude_cap_and_tooltip(app):
    tab = it.ZoutTab()
    tab.rs.setValue(1.0)                         # clamped to the 10 Ω minimum
    assert tab.rs.value() == pytest.approx(it.RS_MIN)
    tab.amplitude.setValue(12.0)
    assert tab.amplitude.value() <= it.injection_max_amplitude(tab.rs.value()) + 1e-9
    assert tab.amplitude.maximum() == pytest.approx(
        it.floor_to_decimals(it.injection_max_amplitude(tab.rs.value())))
    tip = tab.amplitude.toolTip()
    assert "87 mA" in tip and "20 mA" not in tip
    # default 2 V pk / 22 Ω remains allowed (cap 0.1 A × 22 Ω = 2.2 V pk)
    tab.rs.setValue(22.0)
    assert tab.amplitude.maximum() == pytest.approx(2.2)
    tab.amplitude.setValue(2.0)
    assert tab.amplitude.value() == pytest.approx(2.0)
    tab.close()


def test_injection_current_guard_refuses_forced_high_amplitude(app, monkeypatch):
    msgs = []
    monkeypatch.setattr(it.QMessageBox, "warning",
                        staticmethod(lambda *a: msgs.append(a[2])))
    tab = it.ZoutTab()
    tab.simulate.setChecked(True)
    tab.rs.setValue(10.0)
    assert tab.amplitude.maximum() == pytest.approx(1.0)
    # bypass the box maximum (e.g. an edited value): start() still refuses
    tab.amplitude.setMaximum(12.0)
    tab.amplitude.setValue(5.0)
    tab.start()
    assert not tab.is_running() and tab.worker is None
    assert msgs and "ma pk" in msgs[0].lower() and "inject" in msgs[0].lower()
    tab.close()


def test_injection_worker_clamps_current():
    """Direct worker check: Rs 1 Ω / 12 V pk must not drive 12 A into the output."""
    cfg = SimpleNamespace(
        method=it.INJECTION, r1=8.0, r2=16.0, rs=1.0, load=8.0, channel=0, run=1,
        freqs=[1e3], amplitude=12.0, averages=1, resolution=14, simulate=True,
        mode="transfer", mains=50.0, record_length=10000, periods=20, gen_limit=12.0)
    w = it.ZoutWorker(cfg)
    amps = []
    orig = it.SimInjection.acquire

    def acquire(self, *a, **k):
        amps.append(self.amp)
        return orig(self, *a, **k)

    it.SimInjection.acquire = acquire
    try:
        w.failed.connect(lambda m: pytest.fail(m))
        w.run()
    finally:
        it.SimInjection.acquire = orig
    assert amps and max(amps) <= it.MAX_INJECT_A_PK * 1.0 + 1e-9


# --------------------------------------------------------------------------- BIC6-6
def test_zero_before_first_reading_is_deferred_until_range_is_set():
    """Before: Zero clicked at Start was captured with autorange off on the initial 8 V
    range, so the offset was stored for 8 V and never applied to the 0.8 / 2 V range."""
    cfg = SimpleNamespace(run=1, mode=0, channels=[0, 1], probes=[1, 1],
                          r_ohm=[10.0, 10.0], mains=50.0, simulate=True)
    w = bt.BiasWorker(cfg)
    readings = []

    def on_reading(r):
        readings.append(r)
        if len(readings) >= 3:
            w.stop()

    w.reading.connect(on_reading)
    w.zero_pending.set()                       # clicked before the first reading
    w.run()
    assert len(readings) >= 3
    assert readings[0]["zero"] is False         # first capture is a normal autoranged one
    assert readings[0]["chans"][0]["range"] == pytest.approx(0.8)
    assert readings[1]["zero"] is True          # the zero runs on that established range
    assert readings[1]["chans"][0]["range"] == pytest.approx(0.8)


# --------------------------------------------------------------------------- BIC6-2
def test_transformer_defaults_to_x10_ch2_and_requires_it(app, monkeypatch):
    tab = bt.BalanceTab()
    tab.mode.setCurrentIndex(3)
    assert tab.probe2.currentData() == 10
    assert tab.probe1.currentData() == 1
    msgs = []
    monkeypatch.setattr(bt.QMessageBox, "warning",
                        staticmethod(lambda *a: msgs.append(a[2])))
    tab.probe2.setCurrentIndex(0)               # 1×
    tab.simulate.setChecked(True)
    tab.start()
    assert not tab.is_running() and tab.worker is None
    assert msgs and "×10" in msgs[0] and "probe" in msgs[0].lower()
    tab.close()


def test_transformer_measures_ratio_at_low_level_before_full_drive(monkeypatch):
    """Before: the first capture auto-ranged at the full amplitude. With 1× on CH2,
    12 V pk and 25:1 the true primary was 300 V pk / 300 V at the HS3 input."""
    cfg = SimpleNamespace(run=1, mode=3, freqs=[20.0, 100.0], amplitude=12.0,
                          rs=100e3, c_in=100e-12, open_cal=None, calibrating=False,
                          probe1=1, probe2=10, averages=1, resolution=12, mains=50.0,
                          simulate=True, record_length=10000, periods=20)
    amps = []
    orig_acq = bt.SimBalance.acquire

    def acquire(self, *a, **k):
        amps.append(self.amp)
        return orig_acq(self, *a, **k)

    # 75:1: at 12 V pk the primary is 900 V pk; with the ×10 probe 90 V at the input
    def transfer_h(self, f):
        return 75.0 * self.cfg.probe1 / self.cfg.probe2

    monkeypatch.setattr(bt.SimBalance, "acquire", acquire)
    monkeypatch.setattr(bt.SimBalance, "transfer_h", transfer_h)
    w = bt.SweepWorker(cfg)
    failed, pts = [], []
    w.failed.connect(failed.append)
    w.point.connect(pts.append)
    w.run()
    assert failed and not pts
    msg = failed[0]
    assert "75 × 12 V pk = 900 V pk at CH2" in msg
    assert "90 V at the HS3 input" in msg
    assert "80 V" in msg and "200 V" in msg
    # only the low-level probe capture ran: never driven at full level
    assert amps and max(amps) <= 0.05 + 1e-9


def test_transformer_sweep_safe_with_x10_probe_after_low_level_check():
    # 3 V pk: 25:1 puts 75 V pk on the primary, below its 100 V pk limit (12 V pk, 300 V pk,
    # is now refused: review BIC9-2)
    cfg = SimpleNamespace(run=1, mode=3, freqs=[20.0, 100.0, 1e3], amplitude=3.0,
                          rs=100e3, c_in=100e-12, open_cal=None, calibrating=False,
                          probe1=1, probe2=10, averages=1, resolution=12, mains=50.0,
                          simulate=True, record_length=10000, periods=20)
    amps = []
    orig_acq = bt.SimBalance.acquire

    def acquire(self, *a, **k):
        amps.append(self.amp)
        return orig_acq(self, *a, **k)

    bt.SimBalance.acquire = acquire
    try:
        w = bt.SweepWorker(cfg)
        pts = []
        w.point.connect(pts.append)
        w.failed.connect(lambda m: pytest.fail(m))
        w.run()
    finally:
        bt.SimBalance.acquire = orig_acq
    assert len(pts) == 3
    for p in pts[:2]:                           # 25:1 through the 20 Hz high-pass
        s = 1j * p["freq"]
        expected = 25.0 * abs((s / 4) / (1 + s / 4))
        assert abs(abs(p["H"]) - expected) < 0.3
    assert amps[0] <= 0.05 + 1e-9               # probe capture at the safe low level
    assert max(amps) == pytest.approx(3.0, rel=0.01)


# --------------------------------------------------------------------------- BIC6-3
def test_push_pull_balance_defaults_x10_and_keeps_user_probes(app):
    tab = bt.BalanceTab()
    tab.mode.setCurrentIndex(2)
    assert tab.probe1.currentData() == 1 and tab.probe2.currentData() == 1
    tab.mode.setCurrentIndex(1)                 # first push-pull entry
    assert tab.probe1.currentData() == 10 and tab.probe2.currentData() == 10
    tab.probe1.setCurrentIndex(2)               # user picks 100× on CH1
    assert tab.probe1.currentData() == 100
    tab.mode.setCurrentIndex(2)
    tab.mode.setCurrentIndex(3)
    tab.mode.setCurrentIndex(1)
    assert tab.probe1.currentData() == 100 and tab.probe2.currentData() == 10
    tab.close()


def test_push_pull_balance_refuses_start_with_1x_probes(app, monkeypatch):
    msgs = []
    monkeypatch.setattr(bt.QMessageBox, "warning",
                        staticmethod(lambda *a: msgs.append(a[2])))
    tab = bt.BalanceTab()
    tab.mode.setCurrentIndex(1)
    tab.probe1.setCurrentIndex(0)
    tab.probe2.setCurrentIndex(0)
    tab.simulate.setChecked(True)
    tab.start()
    assert not tab.is_running() and tab.worker is None
    assert msgs and ("1:10" in msgs[0] or "10×" in msgs[0]) and "b+" in msgs[0].lower()
    tab.close()


def test_input_impedance_level_is_capped(app, monkeypatch):
    """BIC6-5: Input impedance is a small-signal check with the amplifier on and driven;
    Start refuses a level above the cap and the worker clamps the drive to it."""
    msgs = []
    monkeypatch.setattr(bt.QMessageBox, "warning",
                        staticmethod(lambda *a: msgs.append(a[2])))
    tab = bt.BalanceTab()
    tab.mode.setCurrentIndex(2)
    tab.simulate.setChecked(True)
    tab.amplitude.setValue(2.0)                 # e.g. a decimal slip
    tab.start()
    assert not tab.is_running() and tab.worker is None
    assert msgs and "0.5 V pk" in msgs[0] and "small-signal" in msgs[0]
    tab.amplitude.setValue(0.2)                 # the default level is accepted
    tab.start()
    _wait(app, lambda: len(tab.points[2]) > 0 and not tab.is_running())
    assert tab.cfg.amplitude == pytest.approx(0.2)
    tab.close()


def test_input_impedance_worker_caps_the_drive():
    cfg = SimpleNamespace(mode=2, freqs=[1e3], amplitude=12.0, rs=1e5, c_in=100e-12,
                          open_cal=None, open_cal_probe=1.0, calibrating=False,
                          probe1=1.0, probe2=1.0, averages=1, resolution=16, mains=50.0,
                          simulate=True, record_length=10000, periods=20)
    w = bt.SweepWorker(cfg)
    w.set_amplitude(12.0)                       # a limit push cannot raise it above the cap
    assert w._new_amp == pytest.approx(bt.INPUT_IMP_MAX_VPK)
    assert w._cap(12.0) == pytest.approx(bt.INPUT_IMP_MAX_VPK)
