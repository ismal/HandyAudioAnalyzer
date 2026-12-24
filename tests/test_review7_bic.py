"""Seventh review findings for the Bias & balance, Output impedance and Crosstalk tabs
(BIC7-1 … BIC7-11).

Simulation only: nothing here opens the HS3.
"""
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import balance_tab as bt  # noqa: E402
import crosstalk_tab as ct  # noqa: E402
import impedance_tab as it  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _no_dialogs(monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))


def wait_until(app, cond, timeout=15.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    app.processEvents()
    return cond()


class FakeSetup:
    def __init__(self, gen=12.0, load=8.0, maxp=15.0, mains=50.0):
        self.gen = gen
        self.load = load
        self.maxp = maxp
        self.mains = mains

    def gen_limit_vpk(self):
        return self.gen

    def load_ohm(self):
        return self.load

    def max_power_w(self):
        return self.maxp

    def mains_hz(self):
        return self.mains


# --------------------------------------------------------------------------- BIC7-1
def test_bic7_1_transformer_scan_covers_resonance_before_full_drive(monkeypatch):
    """n=35 with a Q=8 resonance at 45 kHz: the old 20 Hz probe predicted little and
    drove 43/45 kHz at 12 V pk (336 V pk at the HS3 input) before failing. The low-level
    scan over all frequencies must refuse before any full-level capture."""
    holder = {}
    amps = []

    class ResonantSim(bt.SimBalance):
        def transfer_h(self, f):
            s = 1j * f
            u = f / 45e3
            h = 35.0 / (1 - u * u + 1j * u / 8.0) * (s / 4) / (1 + s / 4)
            return h * self.cfg.probe1 / self.cfg.probe2

    orig_acq = ResonantSim.acquire

    def acquire(self, *a, **k):
        amps.append(self.amp)
        return orig_acq(self, *a, **k)

    monkeypatch.setattr(ResonantSim, "acquire", acquire)
    monkeypatch.setattr(bt, "SimBalance", ResonantSim)
    cfg = SimpleNamespace(run=1, mode=3, freqs=[20.0, 1e3, 43e3, 45e3], amplitude=12.0,
                          rs=100e3, c_in=100e-12, open_cal=None, calibrating=False,
                          probe1=1, probe2=10, averages=1, resolution=12, mains=50.0,
                          simulate=True, record_length=10000, periods=20)
    w = bt.SweepWorker(cfg)
    holder["w"] = w
    failed, pts = [], []
    w.failed.connect(failed.append)
    w.point.connect(pts.append)
    w.run()
    assert failed and not pts
    msg = failed[0]
    assert "336 V at the HS3 input" in msg, msg
    assert "80 V" in msg and "200 V" in msg
    # only the low-level scan ran: never driven at the full 12 V pk
    assert amps and max(amps) <= bt.TRANSFORMER_PROBE_VPK + 1e-9, max(amps)


def test_bic7_1_transformer_clip_in_mode3_is_fatal(monkeypatch):
    """A clipped primary capture (even after the low-level scan passed) stops the
    sweep with an error instead of emitting a clipped point."""
    class ClipFull(bt.SimBalance):
        def transfer_h(self, f):
            h = 25.0
            if self.amp > 1.0:                    # full-level sweep clips the primary
                h = 1000.0
            return h * self.cfg.probe1 / self.cfg.probe2

    monkeypatch.setattr(bt, "SimBalance", ClipFull)
    # 3 V pk: 75 V pk on the primary passes the low-level check (12 V pk is now refused
    # there by the 100 V pk primary limit, review BIC9-2)
    cfg = SimpleNamespace(run=1, mode=3, freqs=[20.0], amplitude=3.0, rs=100e3,
                          c_in=100e-12, open_cal=None, calibrating=False, probe1=1,
                          probe2=10, averages=1, resolution=12, mains=50.0, simulate=True,
                          record_length=10000, periods=20)
    w = bt.SweepWorker(cfg)
    failed, pts = [], []
    w.failed.connect(failed.append)
    w.point.connect(pts.append)
    w.run()
    assert failed and not pts
    assert "clipped" in failed[0].lower(), failed[0]


# --------------------------------------------------------------------------- BIC7-2
def test_bic7_2_untouched_probes_follow_each_modes_defaults(app):
    tab = bt.BalanceTab()
    assert (tab.probe1.currentData(), tab.probe2.currentData()) == (1, 1)
    tab.mode.setCurrentIndex(1)                   # Push-pull balance
    assert (tab.probe1.currentData(), tab.probe2.currentData()) == (10, 10)
    tab.mode.setCurrentIndex(2)                   # Input impedance: 1x, not 10x
    assert (tab.probe1.currentData(), tab.probe2.currentData()) == (1, 1)
    tab.mode.setCurrentIndex(3)                   # Output transformer
    assert (tab.probe1.currentData(), tab.probe2.currentData()) == (1, 10)
    tab.mode.setCurrentIndex(0)                   # Bias: 1x, not 10x
    assert (tab.probe1.currentData(), tab.probe2.currentData()) == (1, 1)
    # a user's probe choice is kept across modes
    tab.mode.setCurrentIndex(1)
    assert (tab.probe1.currentData(), tab.probe2.currentData()) == (10, 10)
    tab.probe1.setCurrentIndex(2)                 # user picks 100x on CH1
    tab.mode.setCurrentIndex(2)
    assert (tab.probe1.currentData(), tab.probe2.currentData()) == (100, 10)
    tab.mode.setCurrentIndex(0)
    assert (tab.probe1.currentData(), tab.probe2.currentData()) == (100, 10)
    tab.close()


# --------------------------------------------------------------------------- BIC7-3
def test_bic7_3_transformer_probe_respects_limit_lowered_while_opening(monkeypatch):
    """BIC7-3: a generator limit lowered while the worker opens must cap the very first
    (low-level probe) start, not start the probe at 0.05 V pk under a 0.01 V pk limit."""
    holder = {}
    starts = []
    amps = []
    orig_acq = bt.SimBalance.acquire

    class OpeningSim(bt.SimBalance):
        def __init__(self, cfg):
            super().__init__(cfg)
            holder["w"].set_amplitude(0.01)

        def acquire(self, *a, **k):
            amps.append(self.amp)
            return orig_acq(self, *a, **k)

    orig_start = bt.SimBalance.start_generator

    def start_generator(self, f, a):
        starts.append(a)
        return orig_start(self, f, a)

    monkeypatch.setattr(bt, "SimBalance", OpeningSim)
    monkeypatch.setattr(bt.SimBalance, "start_generator", start_generator)
    cfg = SimpleNamespace(run=1, mode=3, freqs=[20.0], amplitude=12.0, rs=100e3,
                          c_in=100e-12, open_cal=None, calibrating=False, probe1=1,
                          probe2=10, averages=1, resolution=12, mains=50.0, simulate=True,
                          record_length=10000, periods=20)
    w = bt.SweepWorker(cfg)
    holder["w"] = w
    pts, failed = [], []
    w.point.connect(pts.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed, failed
    assert starts and starts[0] <= 0.01 + 1e-12, starts
    assert amps and max(amps) <= 0.01 + 1e-12, amps
    assert pts and pts[0]["v1"] <= 0.01 * 1.05


def test_bic7_3_mode1_midpoint_limit_restarts_average_at_new_level(monkeypatch):
    """Lowering the limit during a point (16 averages at 20 Hz) applies immediately and
    re-measures the point at the new level; no partial average at the old level."""
    holder = {}
    amps = []
    orig_acq = bt.SimBalance.acquire

    class HookSim(bt.SimBalance):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.n = 0

        def acquire(self, *a, **k):
            amps.append(self.amp)
            self.n += 1
            out = orig_acq(self, *a, **k)
            if self.n == 1:
                holder["w"].set_amplitude(0.1)
            return out

    monkeypatch.setattr(bt, "SimBalance", HookSim)
    cfg = SimpleNamespace(run=1, mode=1, freqs=[20.0], amplitude=0.5, rs=100e3,
                          c_in=100e-12, open_cal=None, calibrating=False, probe1=1,
                          probe2=1, averages=4, resolution=12, mains=50.0, simulate=True,
                          record_length=10000, periods=20)
    w = bt.SweepWorker(cfg)
    holder["w"] = w
    pts, failed = [], []
    w.point.connect(pts.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed, failed
    assert len(pts) == 1
    assert pts[0]["v1"] == pytest.approx(0.1, rel=0.02)
    assert amps[0] == pytest.approx(0.5)
    assert len(amps) >= 5                          # 1 discarded + 4 at the new level
    assert all(a <= 0.1 + 1e-9 for a in amps[1:]), amps
    assert cfg.amplitude == pytest.approx(0.1)


def test_bic7_3_mode1_limit_during_ac_settle_wait_lowers_generator(monkeypatch):
    holder = {}
    set_amps = []
    orig_wait = bt.wait
    orig_set = bt.SimBalance.set_amplitude

    class SettleSim(bt.SimBalance):
        pass

    def set_amplitude(self, a):
        set_amps.append(a)
        return orig_set(self, a)

    calls = []

    def wait_hook(seconds, should_stop=None):
        if not calls:
            calls.append(seconds)
            holder["w"].set_amplitude(0.1)
        return orig_wait(seconds, should_stop)

    monkeypatch.setattr(bt, "wait", wait_hook)
    monkeypatch.setattr(bt.SimBalance, "set_amplitude", set_amplitude)
    monkeypatch.setattr(bt, "SimBalance", SettleSim)
    cfg = SimpleNamespace(run=1, mode=1, freqs=[20.0], amplitude=0.5, rs=100e3,
                          c_in=100e-12, open_cal=None, calibrating=False, probe1=1,
                          probe2=1, averages=1, resolution=12, mains=50.0, simulate=True,
                          record_length=10000, periods=20)
    w = bt.SweepWorker(cfg)
    holder["w"] = w
    pts, failed = [], []
    w.point.connect(pts.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed, failed
    assert 0.1 in [pytest.approx(a) for a in set_amps]
    assert pts and pts[0]["v1"] == pytest.approx(0.1, rel=0.02)


# --------------------------------------------------------------------------- BIC7-4
def test_bic7_4_crosstalk_load_change_stops_sweep_with_message(monkeypatch):
    holder = {}
    orig_set_f = ct.SimCrosstalk.set_frequency
    orig_acq = ct.SimCrosstalk.acquire
    capture_freqs = []

    class HookSim(ct.SimCrosstalk):
        def __init__(self, direction, resolution=12):
            super().__init__(direction, resolution)
            self.triggered = False

        def acquire(self, fs, n):
            capture_freqs.append(self.f)
            out = orig_acq(self, fs, n)
            return out

        def set_frequency(self, f):
            f = orig_set_f(self, f)
            # the 200 Hz point is measured a little beside the mains harmonic (TS19-1)
            if f >= 150.0 and not self.triggered:
                self.triggered = True
                holder["w"].set_load(4.0)
            return f

    monkeypatch.setattr(ct, "SimCrosstalk", HookSim)
    cfg = SimpleNamespace(freqs=[100.0, 200.0, 400.0], direction=0, power=1.0,
                          max_power=100.0, load=8.0, gen_limit=12.0, averages=1,
                          resolution=12, simulate=True, mode="transfer", mains=50.0,
                          record_length=2000, periods=20, run=1)
    w = ct.CrosstalkWorker(cfg)
    holder["w"] = w
    pts, statuses = [], []
    w.point.connect(pts.append)
    w.status.connect(statuses.append)
    w.failed.connect(lambda m: pytest.fail(m))
    w.run()
    assert statuses and "load changed from 8 Ω to 4 Ω" in statuses[-1], statuses
    assert len(pts) == 1                         # only the point measured at 8 Ω
    assert pts[0]["load"] == pytest.approx(8.0)
    assert cfg.load == pytest.approx(8.0)
    # no capture at the sweep frequencies after the load change
    assert capture_freqs and not any(150.0 <= f <= 500.0 for f in capture_freqs), \
        capture_freqs


def test_bic7_4_tab_pushes_load_to_running_worker(app):
    class FakeWorker:
        def __init__(self):
            self.loads = []

        def isRunning(self):
            return True

        def set_load(self, load):
            self.loads.append(load)

    tab = ct.CrosstalkTab()
    setup = FakeSetup(load=8.0)
    tab.setup = setup
    tab.update_from_setup()
    fake = FakeWorker()
    tab.worker = fake
    setup.load = 4.0
    tab.update_from_setup()
    assert fake.loads == [pytest.approx(4.0)]
    tab.worker = None
    tab.setup = None
    tab.close()


def test_bic7_4_csv_header_records_measured_load_not_current_setup(app, monkeypatch,
                                                                  tmp_path):
    tab = ct.CrosstalkTab()
    setup = FakeSetup(load=8.0)
    tab.setup = setup
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.direction.setCurrentIndex(0)
    tab.power.setValue(0.5)
    tab.fstart.setText("1k")
    tab.fstop.setText("2k")
    tab.ppd.setValue(2)
    tab.averages.setValue(1)
    tab.start()
    assert wait_until(app, lambda: not tab.is_running() and len(tab.data[0]) >= 2, 15)
    assert tab.data[0][0]["load"] == pytest.approx(8.0)
    setup.load = 4.0                              # Amplifier tab changed afterwards
    path = str(tmp_path / "crosstalk.csv")
    monkeypatch.setattr(ct.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    tab.save_csv()
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    head = next(ln for ln in lines if ln.startswith("# Crosstalk"))
    assert "load 8 ohm" in head and "load 4 ohm" not in head, head
    tab.close()


# --------------------------------------------------------------------------- BIC7-5
def test_bic7_5_push_pull_balance_level_is_capped(app, monkeypatch):
    msgs = []
    monkeypatch.setattr(bt.QMessageBox, "warning",
                        staticmethod(lambda *a: msgs.append(a[2])))
    tab = bt.BalanceTab()
    tab.mode.setCurrentIndex(1)                   # Push-pull balance
    assert "small signal" in tab.wiring.text().lower()
    assert f"{bt.BALANCE_MAX_VPK:g} V pk" in tab.wiring.text()
    tab.simulate.setChecked(True)
    tab.amplitude.setValue(1.0)                   # decimal slip: too high
    tab.start()
    assert not tab.is_running() and tab.worker is None
    assert msgs and "small-signal" in msgs[0] and f"{bt.BALANCE_MAX_VPK:g} V pk" in msgs[0]
    # worker clamps its own drive to the cap
    cfg = SimpleNamespace(run=1, mode=1, freqs=[1e3], amplitude=12.0, rs=100e3,
                          c_in=100e-12, open_cal=None, calibrating=False, probe1=10,
                          probe2=10, averages=1, resolution=12, mains=50.0, simulate=True,
                          record_length=10000, periods=20)
    w = bt.SweepWorker(cfg)
    w.set_amplitude(12.0)
    assert w._new_amp == pytest.approx(bt.BALANCE_MAX_VPK)
    assert w._cap(12.0) == pytest.approx(bt.BALANCE_MAX_VPK)
    # default 0.1 V pk is accepted
    tab.amplitude.setValue(0.1)
    tab.fstart.setText("1k")
    tab.fstop.setText("2k")
    tab.ppd.setValue(2)
    tab.averages.setValue(1)
    tab.start()
    assert wait_until(app, lambda: not tab.is_running() and tab.points[1], 15), msgs
    assert tab.cfg.amplitude == pytest.approx(0.1)
    tab.close()


# --------------------------------------------------------------------------- BIC7-6
def test_bic7_6_zout_limit_during_capture_restarts_point_at_new_level(monkeypatch):
    holder = {}
    amps = []
    orig_acq = it.SimInjection.acquire

    class HookSim(it.SimInjection):
        def __init__(self, rs, load, channel, resolution=12):
            super().__init__(rs, load, channel, resolution)
            self.n = 0

        def acquire(self, *a, **k):
            amps.append(self.amp)
            self.n += 1
            out = orig_acq(self, *a, **k)
            if self.n == 1:
                holder["w"].set_amplitude(0.1)
            return out

    monkeypatch.setattr(it, "SimInjection", HookSim)
    cfg = SimpleNamespace(
        method=it.INJECTION, r1=8.0, r2=16.0, rs=22.0, load=8.0, channel=0, run=1,
        freqs=[1e3], amplitude=2.0, averages=4, resolution=14, simulate=True,
        mode="transfer", mains=50.0, record_length=10000, periods=20, gen_limit=12.0)
    w = it.ZoutWorker(cfg)
    holder["w"] = w
    pts, failed = [], []
    w.point.connect(pts.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed, failed
    assert len(pts) == 1
    assert pts[0]["v1"] == pytest.approx(0.1, rel=0.03)
    assert amps[0] == pytest.approx(2.0)
    assert len(amps) >= 5                         # 1 discarded + 4 at the new level
    assert all(a <= 0.1 + 1e-9 for a in amps[1:]), amps
    assert cfg.amplitude == pytest.approx(0.1)


def test_bic7_6_zout_limit_during_settle_wait_lowers_generator_at_once(monkeypatch):
    holder = {}
    amps = []
    orig_acq = it.SimInjection.acquire
    orig_set_f = it.SimInjection.set_frequency

    class HookSim(it.SimInjection):
        def __init__(self, rs, load, channel, resolution=12):
            super().__init__(rs, load, channel, resolution)
            self.triggered = False

        def set_frequency(self, f):
            f = orig_set_f(self, f)
            if f >= 200.0 and not self.triggered:
                self.triggered = True
                holder["w"].set_amplitude(0.1)
            return f

        def acquire(self, *a, **k):
            amps.append(self.amp)
            return orig_acq(self, *a, **k)

    monkeypatch.setattr(it, "SimInjection", HookSim)
    cfg = SimpleNamespace(
        method=it.INJECTION, r1=8.0, r2=16.0, rs=22.0, load=8.0, channel=0, run=1,
        freqs=[100.0, 200.0], amplitude=2.0, averages=1, resolution=14, simulate=True,
        mode="transfer", mains=50.0, record_length=10000, periods=20, gen_limit=12.0)
    w = it.ZoutWorker(cfg)
    holder["w"] = w
    pts, failed = [], []
    w.point.connect(pts.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed, failed
    assert len(pts) == 2
    assert pts[0]["v1"] == pytest.approx(2.0, rel=0.03)
    assert pts[1]["v1"] == pytest.approx(0.1, rel=0.03)
    # the 200 Hz point was measured at 0.1, never at the old 2.0 V pk
    assert amps[-1] <= 0.1 + 1e-9, amps
    assert cfg.amplitude == pytest.approx(0.1)


# --------------------------------------------------------------------------- BIC7-7
def test_bic7_7_two_load_r1_minimum_and_derived_cap(app, monkeypatch):
    msgs = []
    monkeypatch.setattr(it.QMessageBox, "warning",
                        staticmethod(lambda *a: msgs.append(a[2])))
    tab = it.ZoutTab()
    setup = FakeSetup(gen=12.0, load=8.0, maxp=15.0)
    tab.setup = setup
    tab.update_from_setup()
    tab.method.setCurrentIndex(it.TWO_LOADS)
    assert tab.r1.minimum() == pytest.approx(it.TWO_LOADS_R1_MIN)
    cap = it.two_load_max_amplitude(8.0, 15.0)
    assert cap < it.TWO_LOADS_MAX_VPK
    assert tab.amplitude.maximum() == pytest.approx(
        it.floor_to_decimals(cap, tab.amplitude.decimals()))
    # the default 0.1 V pk is accepted
    tab.simulate.setChecked(True)
    tab.fstart.setText("1k")
    tab.fstop.setText("2k")
    tab.ppd.setValue(2)
    tab.averages.setValue(1)
    tab.amplitude.setValue(0.1)
    tab._on_swap = lambda r1, r2: tab.worker.proceed()   # accept the load swap
    tab.start()
    assert wait_until(app, lambda: not tab.is_running() and tab.data[0], 15), msgs
    assert tab.cfg.amplitude == pytest.approx(0.1)
    # bypass the box cap: Start refuses 1.0 V pk > derived cap
    tab.amplitude.setMaximum(12.0)
    tab.amplitude.setValue(1.0)
    tab.start()
    assert not tab.is_running()
    assert msgs and "v pk" in msgs[0].lower() and "input" in msgs[0].lower()
    assert "max. output power" in msgs[0].lower()
    # R1 near-short is refused
    msgs.clear()
    tab.r1.setMinimum(0.1)
    tab.r1.setValue(0.5)
    tab.r2.setValue(16.0)
    tab.amplitude.setValue(0.1)
    tab.start()
    assert not tab.is_running()
    assert msgs and "r1" in msgs[0].lower() and "short" in msgs[0].lower()
    tab.close()


def test_bic7_7_two_load_worker_clamps_to_derived_cap():
    cfg = SimpleNamespace(
        method=it.TWO_LOADS, r1=8.0, r2=16.0, freqs=[1e3], channel=0, rs=22.0,
        load=8.0, amplitude=12.0, max_power=15.0, averages=1, resolution=12,
        simulate=True, mode="transfer", mains=50.0, record_length=10000, periods=20,
        run=1, gen_limit=12.0)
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
    cap = it.two_load_max_amplitude(8.0, 15.0)
    assert starts == [pytest.approx(cap)] * 2
    assert cap < it.TWO_LOADS_MAX_VPK
    # the worker itself refuses a near-short R1
    cfg2 = SimpleNamespace(**vars(cfg))
    cfg2.r1 = 0.5
    w2 = it.ZoutWorker(cfg2)
    failed = []
    w2.failed.connect(failed.append)
    w2.run()
    assert failed and "r1" in failed[0].lower() and "short" in failed[0].lower()


# --------------------------------------------------------------------------- BIC7-8
def test_bic7_8_balance_stop_while_opening_does_not_start_generator(monkeypatch):
    holder = {}
    starts = []

    class StopOnOpen(bt.SimBalance):
        def __init__(self, cfg):
            super().__init__(cfg)
            holder["w"].stop()

    orig_start = bt.SimBalance.start_generator

    def start_generator(self, f, a):
        starts.append(a)
        return orig_start(self, f, a)

    monkeypatch.setattr(bt, "SimBalance", StopOnOpen)
    monkeypatch.setattr(bt.SimBalance, "start_generator", start_generator)
    cfg = SimpleNamespace(run=1, mode=1, freqs=[100.0], amplitude=0.1, rs=100e3,
                          c_in=100e-12, open_cal=None, calibrating=False, probe1=10,
                          probe2=10, averages=1, resolution=12, mains=50.0, simulate=True,
                          record_length=10000, periods=20)
    w = bt.SweepWorker(cfg)
    holder["w"] = w
    statuses, pts = [], []
    w.status.connect(statuses.append)
    w.point.connect(pts.append)
    w.run()
    assert starts == [] and pts == []
    assert statuses and statuses[-1] == "Stopped", statuses


def test_bic7_8_zout_stop_while_opening_and_before_sweep2(monkeypatch):
    holder = {}
    starts = []

    class StopOnOpen(it.SimInjection):
        def __init__(self, rs, load, channel, resolution=12):
            super().__init__(rs, load, channel, resolution)
            holder["w"].stop()

    orig_start = it.SimInjection.start_generator

    def start_generator(self, f, a):
        starts.append(a)
        return orig_start(self, f, a)

    monkeypatch.setattr(it, "SimInjection", StopOnOpen)
    monkeypatch.setattr(it.SimInjection, "start_generator", start_generator)
    cfg = SimpleNamespace(
        method=it.INJECTION, r1=8.0, r2=16.0, rs=22.0, load=8.0, channel=0, run=1,
        freqs=[1e3], amplitude=2.0, averages=1, resolution=14, simulate=True,
        mode="transfer", mains=50.0, record_length=10000, periods=20, gen_limit=12.0)
    w = it.ZoutWorker(cfg)
    holder["w"] = w
    statuses, pts = [], []
    w.status.connect(statuses.append)
    w.point.connect(pts.append)
    w.run()
    assert starts == [] and pts == []
    assert statuses and statuses[-1] == "Stopped", statuses

    # two loads: Stop pressed after the load-swap prompt must not restart sweep 2
    starts.clear()

    class StopAtSwap(it.SimTwoLoad):
        pass

    cfg2 = SimpleNamespace(
        method=it.TWO_LOADS, r1=8.0, r2=16.0, freqs=[1e3], channel=0, rs=22.0,
        load=8.0, amplitude=0.1, averages=1, resolution=12, simulate=True,
        mode="transfer", mains=50.0, record_length=10000, periods=20, gen_limit=12.0,
        run=1)
    w2 = it.ZoutWorker(cfg2)
    body = []

    def swap_reply(r1, r2):
        w2.stop()
        w2.proceed()

    orig_start2 = it.SimTwoLoad.start_generator

    def start2(self, f, a):
        starts.append(a)
        return orig_start2(self, f, a)

    monkeypatch.setattr(it, "SimTwoLoad", StopAtSwap)
    monkeypatch.setattr(it.SimTwoLoad, "start_generator", start2)
    w2.swap.connect(swap_reply)
    statuses2 = []
    w2.status.connect(statuses2.append)
    w2.point.connect(body.append)
    w2.run()
    assert len(starts) == 1                       # sweep 1 started, sweep 2 did not
    assert statuses2 and statuses2[-1] == "Stopped", statuses2


def test_bic7_8_crosstalk_stop_while_opening_does_not_start_generator(monkeypatch):
    holder = {}
    starts = []

    class StopOnOpen(ct.SimCrosstalk):
        def __init__(self, direction, resolution=12):
            super().__init__(direction, resolution)
            holder["w"].stop()

    orig_start = ct.SimCrosstalk.start_generator

    def start_generator(self, f, a):
        starts.append(a)
        return orig_start(self, f, a)

    monkeypatch.setattr(ct, "SimCrosstalk", StopOnOpen)
    monkeypatch.setattr(ct.SimCrosstalk, "start_generator", start_generator)
    cfg = SimpleNamespace(freqs=[1e3], direction=0, power=1.0, max_power=100.0,
                          load=8.0, gen_limit=12.0, averages=1, resolution=12,
                          simulate=True, mode="transfer", mains=50.0, record_length=2000,
                          periods=20, run=1)
    w = ct.CrosstalkWorker(cfg)
    holder["w"] = w
    statuses, pts = [], []
    w.status.connect(statuses.append)
    w.point.connect(pts.append)
    w.run()
    assert starts == [] and pts == []
    assert statuses and statuses[-1] == "Stopped", statuses


# --------------------------------------------------------------------------- BIC7-9
def _reading(run, dc, rng, *, zero=False):
    return dict(run=run, t=0.0, zero=zero,
                chans={0: dict(dc=dc, i=dc / 10.0, ripple1=0.0, ripple2=0.0, ripple=0.0,
                               clip=False, range=rng)})


def test_bic7_9_unmatched_zero_after_stop_is_dropped(app):
    tab = bt.BalanceTab()
    tab.cfg = SimpleNamespace(mode=0, r_ohm=[10.0, 10.0])
    tab._run = 5
    tab.smooth.setValue(1)
    tab._zero_next = False
    z = _reading(5, 0.005, 0.8, zero=True)
    tab._on_reading(z)
    assert tab.zero == {0: {}, 1: {}}
    assert len(tab.history) == 0 and tab.last is None
    # a pending zero dropped by Stop is not stored either
    tab._zero_next = True
    tab.stop()
    assert not tab._zero_next
    tab._on_reading(z)
    assert tab.zero == {0: {}, 1: {}}
    assert len(tab.history) == 0 and tab.last is None
    # matched zero still stored normally
    tab._zero_next = True
    tab._on_reading(z)
    assert tab.zero[0][0.8] == pytest.approx(0.005)
    assert len(tab.history) == 0
    tab.close()


# --------------------------------------------------------------------------- BIC7-10
def test_bic7_10_crosstalk_power_update_is_locked():
    class CountingLock:
        def __init__(self):
            self._l = threading.Lock()
            self.entries = 0

        def __enter__(self):
            self.entries += 1
            return self._l.__enter__()

        def __exit__(self, *exc):
            return self._l.__exit__(*exc)

        def acquire(self):
            return self._l.acquire()

        def release(self):
            return self._l.release()

    cfg = SimpleNamespace(power=4.0, max_power=100.0, load=8.0, gen_limit=12.0)
    w = ct.CrosstalkWorker(cfg)
    spy = CountingLock()
    w._lock = spy
    state = {"gain": None, "target": 0.0}
    w.set_max_power(2.0, None)
    assert spy.entries == 1
    w._adopt_power(None, state)
    assert spy.entries == 2
    assert cfg.power == pytest.approx(2.0)

    # a setter waits while the lock is held: no update can slip into the read-clear
    w._lock.acquire()
    done = threading.Event()

    def setter():
        w.set_max_power(1.0, 1.0)
        done.set()

    t = threading.Thread(target=setter)
    t.start()
    assert not done.wait(0.05)
    w._lock.release()
    assert done.wait(2.0)
    t.join(2.0)
    assert w._new_power == (1.0, 1.0)
    w._adopt_power(None, state)
    assert cfg.power == pytest.approx(1.0)


# --------------------------------------------------------------------------- BIC7-11
def test_bic7_11_crosstalk_gain_probe_remeasures_when_level_changes(monkeypatch):
    holder = {}
    amps = []
    orig_acq = ct.SimCrosstalk.acquire

    class HookSim(ct.SimCrosstalk):
        def __init__(self, direction, resolution=12):
            super().__init__(direction, resolution)
            self.triggered = False

        def acquire(self, fs, n):
            amps.append(self._a)
            out = orig_acq(self, fs, n)          # captured at the old generator level
            if not self.triggered:
                self.triggered = True
                holder["w"].set_gen_limit(0.02)
                holder["w"]._adopt_limit(self)   # applied level changes during capture
            return out

    monkeypatch.setattr(ct, "SimCrosstalk", HookSim)
    cfg = SimpleNamespace(freqs=[1e3], direction=0, power=4.0, max_power=100.0,
                          load=8.0, gen_limit=12.0, averages=1, resolution=12,
                          simulate=True, mode="transfer", mains=50.0, record_length=2000,
                          periods=20, run=1)
    w = ct.CrosstalkWorker(cfg)
    holder["w"] = w
    levels, pts, failed = [], [], []
    w.level.connect(lambda v, g, p: levels.append((v, g, p)))
    w.point.connect(pts.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed, failed
    assert levels, "no level emitted"
    vpk, gain, p_act = levels[0]
    true_gain = 20.0 * abs(1 / ((1 + 8.0 / (1j * 1e3)) * (1 + 1j * 1e3 / 50e3)))
    assert gain == pytest.approx(true_gain, rel=0.05)   # not inflated (~50)
    assert vpk == pytest.approx(0.02, rel=1e-6)         # capped to the new limit
    assert p_act == pytest.approx((vpk * gain) ** 2 / 2 / 8.0, rel=1e-6)
    # the old-level capture was discarded and the gain measured again at 0.02 V pk
    assert amps[0] == pytest.approx(0.05)
    assert len([a for a in amps if a <= 0.02 + 1e-9]) >= 2, amps
    assert pts and pts[0]["gen_vpk"] == pytest.approx(0.02, rel=1e-6)
