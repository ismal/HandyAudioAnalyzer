"""Fifth review: a generator limit lowered during a running IMD or Crosstalk measurement
must reach the running worker and lower the generator at once (before the next wait or
capture), so the amplifier is not driven above the new limit.

Simulation only: nothing here opens the HS3. Each test fails on the code before the fix.
"""
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                     # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox           # noqa: E402

import crosstalk_tab                                              # noqa: E402
import imd_tab                                                    # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _no_dialogs(monkeypatch):
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))


def wait_until(app, cond, timeout=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    app.processEvents()
    return cond()


class FakeSetup:
    def __init__(self, limit=12.0):
        self.limit = limit

    def gen_limit_vpk(self):
        return self.limit

    def load_ohm(self):
        return 8.0

    def max_power_w(self):
        return 100.0

    def mains_hz(self):
        return 50.0


class _FakeWorker:
    def __init__(self):
        self.limits = []

    def isRunning(self):
        return True

    def set_gen_limit(self, lim):
        self.limits.append(lim)


# --------------------------------------------------------------------------- wiring
@pytest.mark.parametrize("cls", [imd_tab.ImdTab, crosstalk_tab.CrosstalkTab])
def test_update_from_setup_pushes_limit_to_running_worker(app, cls):
    """update_from_setup() hands the new Amplifier-tab limit to a running worker; another
    worker class without the setter and a missing setup must not raise."""
    tab = cls()
    setup = FakeSetup(12.0)
    tab.setup = setup
    fake = _FakeWorker()
    tab.worker = fake
    setup.limit = 0.3
    tab.update_from_setup()
    assert fake.limits == [pytest.approx(0.3)]

    class OtherWorker:
        def isRunning(self):
            return True

    tab.worker = OtherWorker()          # e.g. a fake in another test: no setter
    tab.update_from_setup()
    tab.worker = None
    tab.setup = None
    tab.update_from_setup()             # no setup: nothing to push, no error
    tab.close()


# --------------------------------------------------------------------------- IMD
def test_imd_lowered_limit_reaches_running_measurement(app, monkeypatch):
    """Simulate, repeat at 4 W (0.4 V pk at the generator): lowering the limit to 0.3 V pk
    mid-run must reach the running worker, cut the generator, and end with the warning."""
    amps = []                           # (entry time, generator V pk used by the capture)
    orig_acquire = imd_tab.SimImd.acquire

    def acquire(self, fs, n):
        amps.append((time.monotonic(), self.amp))
        return orig_acquire(self, fs, n)

    monkeypatch.setattr(imd_tab.SimImd, "acquire", acquire)
    tab = imd_tab.ImdTab()
    tab.setup = FakeSetup(12.0)
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.power.setValue(4.0)
    tab.averages.setValue(1)
    tab.repeat.setChecked(True)
    tab.start()
    assert wait_until(app, lambda: tab.is_running() and tab.last is not None, 15)
    assert tab.worker.cfg.gen_limit == pytest.approx(12.0)
    assert max(a for _, a in amps) > 0.35          # above the new limit below

    tab.setup.limit = 0.3
    t_low = time.monotonic()
    tab.update_from_setup()
    assert wait_until(
        app, lambda: any(t > t_low and a <= 0.3 + 1e-9 for t, a in amps), 10), amps[-5:]
    assert wait_until(
        app, lambda: tab.last is not None and tab.last["point"]["vpk"] <= 0.3 + 1e-9, 10)
    tab.stop()
    assert wait_until(app, lambda: not tab.is_running(), 10)
    for _ in range(20):
        app.processEvents()
        time.sleep(0.005)
    st = tab.status.text()
    assert "⚠ generator limit" in st and "instead of 4 W" in st, st
    assert tab.last["point"]["vpk"] <= 0.3 + 1e-9
    assert tab.last["point"]["p"][0] < 4.0 * 0.9     # measured power reflects the cut
    tab.close()


def test_imd_worker_lowers_generator_before_next_capture(app, monkeypatch):
    """Worker level: a limit set during a capture is adopted before the next capture/wait,
    and the result carries the real cut amplitude and at_limit flag."""
    holder = {}
    amps = []
    orig_acquire = imd_tab.SimImd.acquire

    class HookSim(imd_tab.SimImd):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.triggered = False

        def acquire(self, fs, n):
            amps.append(self.amp)
            if not self.triggered and self.amp > 0.3:
                self.triggered = True
                holder["w"].set_gen_limit(0.3)
            return orig_acquire(self, fs, n)

    monkeypatch.setattr(imd_tab, "SimImd", HookSim)
    cfg = SimpleNamespace(run=1, method="smpte", reference=False, power=4.0, load=8.0,
                          gen_limit=12.0, averages=1, repeat=False, sweep=False,
                          levels=[4.0], mains=50.0, simulate=True)
    w = imd_tab.ImdWorker(cfg)
    holder["w"] = w
    out = {}
    w.result.connect(lambda d: out.setdefault("d", d))
    w.failed.connect(lambda s: out.setdefault("f", s))
    w.run()
    assert "f" not in out, out.get("f")
    assert cfg.gen_limit == pytest.approx(0.3)
    trigger = next(i for i, a in enumerate(amps) if a > 0.3)
    assert all(a <= 0.3 + 1e-9 for a in amps[trigger + 1:]), amps
    d = out["d"]
    assert d["point"]["vpk"] <= 0.3 + 1e-9
    assert d["point"]["at_limit"]
    assert d["point"]["p"][0] < 4.0 * 0.9


# --------------------------------------------------------------------------- crosstalk
def test_crosstalk_lowered_limit_reaches_running_sweep(app, monkeypatch):
    """Simulate, 4 W into 8 ohm (0.4 V pk at the generator): lowering the limit to 0.3 V pk
    mid-sweep must cut the generator, mark the following points with the real amplitude
    and end the sweep with the generator-limit warning."""
    amps = []                           # (entry time, generator V pk used by the capture)
    orig_acquire = crosstalk_tab.SimCrosstalk.acquire

    def acquire(self, fs, n):
        amps.append((time.monotonic(), self._a))
        return orig_acquire(self, fs, n)

    monkeypatch.setattr(crosstalk_tab.SimCrosstalk, "acquire", acquire)
    tab = crosstalk_tab.CrosstalkTab()
    tab.setup = FakeSetup(12.0)
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.direction.setCurrentIndex(0)
    tab.power.setValue(4.0)
    tab.fstart.setText("20")
    tab.fstop.setText("20k")
    tab.ppd.setValue(6)
    tab.averages.setValue(2)
    tab.start()
    assert wait_until(app, lambda: tab.is_running() and len(tab.data[0]) >= 1, 15)
    assert tab.worker.cfg.gen_limit == pytest.approx(12.0)
    assert max(a for _, a in amps) > 0.35          # above the new limit below

    tab.setup.limit = 0.3
    t_low = time.monotonic()
    tab.update_from_setup()
    assert wait_until(
        app, lambda: any(t > t_low and a <= 0.3 + 1e-9 for t, a in amps), 10), amps[-5:]
    assert wait_until(
        app, lambda: any(p.get("gen_vpk", 9) <= 0.3 + 1e-9 for p in tab.data[0]), 10)
    tab.stop()
    assert wait_until(app, lambda: not tab.is_running(), 10)
    for _ in range(20):
        app.processEvents()
        time.sleep(0.005)
    st = tab.status.text()
    assert "⚠ generator limit" in st and "instead of 4 W" in st, st
    pts = [p for p in tab.data[0] if p.get("gen_vpk", 9) <= 0.3 + 1e-9]
    assert pts and all(p["power"] < 4.0 * 0.9 for p in pts)
    tab.close()


def test_crosstalk_worker_lowers_generator_before_next_capture(app, monkeypatch):
    """Worker level: a limit set during a capture is adopted before the very next capture
    inside measure_point (through dev.should_stop) and the point reports the real level."""
    holder = {}
    amps = []
    pts = []
    orig_acquire = crosstalk_tab.SimCrosstalk.acquire
    OrigSim = crosstalk_tab.SimCrosstalk

    class HookSim(OrigSim):
        def __init__(self, direction, resolution=12):
            super().__init__(direction, resolution)
            self.triggered = False

        def acquire(self, fs, n):
            amps.append(self._a)
            if not self.triggered and self._a > 0.3:
                self.triggered = True
                holder["w"].set_gen_limit(0.3)
            return orig_acquire(self, fs, n)

    monkeypatch.setattr(crosstalk_tab, "SimCrosstalk", HookSim)
    cfg = SimpleNamespace(freqs=[100.0, 200.0, 400.0], direction=0, power=4.0, load=8.0,
                          max_power=15.0, gen_limit=12.0, averages=1, resolution=12, simulate=True,
                          mode="transfer", mains=50.0, record_length=2000, periods=20,
                          run=1)
    w = crosstalk_tab.CrosstalkWorker(cfg)
    holder["w"] = w
    out = {}
    w.point.connect(pts.append)
    w.failed.connect(lambda s: out.setdefault("f", s))
    w.run()
    assert "f" not in out, out.get("f")
    assert cfg.gen_limit == pytest.approx(0.3)
    trigger = next(i for i, a in enumerate(amps) if a > 0.3)
    assert all(a <= 0.3 + 1e-9 for a in amps[trigger + 1:]), amps
    assert pts and pts[-1]["gen_vpk"] <= 0.3 + 1e-9
    assert pts[-1]["power"] < 4.0 * 0.9
