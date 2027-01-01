"""Fifth review (2026-12): a generator limit lowered on the Amplifier tab during a running
measurement must reach the running worker at once (Output impedance, Square & stability,
XY transfer).

Simulation only: nothing here opens the HS3. Each test fails on the code before the fix.
"""
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                     # noqa: E402
from PySide6.QtWidgets import QApplication                        # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _wait(app, cond, timeout=15):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert cond(), "condition not reached in time"


class FakeSetup:
    """What a tab reads from the Amplifier tab; the limit can be changed mid-run."""

    def __init__(self, gen=12.0, load=8.0, maxp=15.0):
        self._gen, self._load, self._maxp = gen, load, maxp

    def load_ohm(self):
        return self._load

    def max_power_w(self):
        return self._maxp

    def gen_limit_vpk(self):
        return self._gen

    def mains_hz(self):
        return 50.0


# --------------------------------------------------------------------------- #
# Output impedance
# --------------------------------------------------------------------------- #
def test_zout_lowered_limit_reaches_running_worker_and_sweep2(app, monkeypatch):
    import impedance_tab as it
    tab = it.ZoutTab()
    setup = FakeSetup(gen=12.0)
    tab.setup = setup
    tab.update_from_setup()
    tab.method.setCurrentIndex(it.INJECTION)
    tab.simulate.setChecked(True)
    tab.fstart.setText("20")
    tab.fstop.setText("20k")
    tab.ppd.setValue(10)
    tab.averages.setValue(1)
    tab.amplitude.setValue(2.0)

    acq_amps, set_amps = [], []
    orig_acq = it.SimInjection.acquire
    orig_set = it.SimInjection.set_amplitude

    def acquire(self, *a, **k):
        acq_amps.append(self.amp)
        return orig_acq(self, *a, **k)

    def set_amplitude(self, a):
        set_amps.append(a)
        return orig_set(self, a)

    monkeypatch.setattr(it.SimInjection, "acquire", acquire)
    monkeypatch.setattr(it.SimInjection, "set_amplitude", set_amplitude)

    points = []
    tab.start()
    try:
        tab.worker.point.connect(points.append)
        _wait(app, lambda: len(points) >= 1)
        first = len(points)
        assert tab.is_running()
        assert points[0]["v1"] == pytest.approx(2.0, rel=1e-3)

        setup._gen = 0.3
        tab.update_from_setup()
        assert tab.amplitude.value() == pytest.approx(0.3)
        _wait(app, lambda: len(points) >= first + 3 or not tab.is_running())
        tab.stop()
        _wait(app, lambda: not tab.is_running())
        app.processEvents()

        after = points[first:]
        assert after and any(p["v1"] <= 0.3 + 1e-3 for p in after)
        assert all(p["v1"] <= 0.3 + 1e-3 for p in after[1:])
        assert set_amps and set_amps[-1] == pytest.approx(tab.amplitude.value())
        assert max(acq_amps[-3:]) <= 0.3 + 1e-9
    finally:
        tab.stop()
        _wait(app, lambda: not tab.is_running())
        tab.close()


def test_zout_two_load_sweep2_uses_the_lowered_amplitude(monkeypatch):
    """Two loads: the generator goes off while the load is swapped and restarts for sweep 2
    at the amplitude lowered in the meantime."""
    import impedance_tab as it
    cfg = SimpleNamespace(
        method=it.TWO_LOADS, r1=8.0, r2=16.0, freqs=[100.0, 200.0], channel=0, rs=22.0,
        load=8.0, amplitude=0.1, averages=1, resolution=12, simulate=True, mode="transfer",
        mains=50.0, record_length=10000, periods=20, run=1)
    w = it.ZoutWorker(cfg)
    starts, sets = [], []
    orig_start = it.SimTwoLoad.start_generator
    orig_set = it.SimTwoLoad.set_amplitude

    def start_generator(self, f, a):
        starts.append(a)
        return orig_start(self, f, a)

    def set_amplitude(self, a):
        sets.append(a)
        return orig_set(self, a)

    monkeypatch.setattr(it.SimTwoLoad, "start_generator", start_generator)
    monkeypatch.setattr(it.SimTwoLoad, "set_amplitude", set_amplitude)
    measured = []
    orig_measure = it.bode_hs3.measure_point

    def measure_point(dev, f, args, rng_state):
        out = orig_measure(dev, f, args, rng_state)
        measured.append(out)
        if len(measured) == 1 and hasattr(w, "set_amplitude"):
            w.set_amplitude(0.05)                     # what the clamped box sends
        return out

    monkeypatch.setattr(it.bode_hs3, "measure_point", measure_point)
    w.swap.connect(lambda r1, r2: w.proceed())
    w.run()
    # 2 points per sweep, plus the point in hand when the limit was lowered (BIC7-6)
    assert len(measured) == 5
    assert len(starts) == 2
    assert starts[0] == pytest.approx(0.1)
    assert starts[1] == pytest.approx(0.05)           # sweep 2 restarts at the new limit
    assert sets and all(a <= 0.05 + 1e-9 for a in sets)
    assert cfg.amplitude == pytest.approx(0.05)


# --------------------------------------------------------------------------- #
# Square & stability / XY shared worker
# --------------------------------------------------------------------------- #
def test_step_lowered_limit_reaches_running_worker(app, monkeypatch):
    import step_tab as st
    tab = st.StepTab()
    setup = FakeSetup(gen=12.0)
    tab.setup = setup
    tab.update_from_setup()
    tab.mode.setCurrentIndex(0)                       # square wave
    tab.simulate.setChecked(True)
    tab.freq.setCurrentText("1k")
    tab.level.setValue(8.0)
    tab.averages.setValue(1)
    tab.repeat.setChecked(True)

    acq_amps = []
    orig_acq = st.SimStep.acquire

    def acquire(self, fs, n):
        acq_amps.append(self.amp)
        return orig_acq(self, fs, n)

    monkeypatch.setattr(st.SimStep, "acquire", acquire)

    results = []
    tab.start()
    tab.worker.result.connect(results.append)
    _wait(app, lambda: len(results) >= 1)
    first = len(results)
    assert tab.is_running()
    # the output is the 8 V asked for (SQ24-1); 0.4 V with the probe's gain gave 7 V
    assert results[0]["chans"][0]["metrics"]["edge_pp"] / 2 == pytest.approx(8.0, rel=0.02)
    assert 0.4 < results[0]["amp"] < 0.52

    setup._gen = 0.3
    tab.update_from_setup()
    _wait(app, lambda: len(results) >= first + 4 or not tab.is_running())
    tab.stop()
    _wait(app, lambda: not tab.is_running())
    app.processEvents()

    assert results[-1]["amp"] <= 0.3 + 1e-9
    assert "(generator limit)" in tab.level_label.text()
    assert max(acq_amps[-3:]) <= 0.3 + 1e-9
    tab.close()


def test_xy_lowered_limit_cuts_power_and_warns(app, monkeypatch):
    import xy_tab
    tab = xy_tab.XYTab()
    setup = FakeSetup(gen=12.0)
    tab.setup = setup
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.averages.setValue(8)
    tab.mode.setCurrentIndex(0)
    tab.freq.setText("1k")
    tab.power.setValue(4.0)
    tab.repeat.setChecked(False)

    acq_amps = []
    orig_acq = xy_tab.SimXY.acquire

    def acquire(self, fs, n):
        acq_amps.append(self.amp)
        return orig_acq(self, fs, n)

    monkeypatch.setattr(xy_tab.SimXY, "acquire", acquire)

    tab.start()
    _wait(app, lambda: len(acq_amps) >= 1 and tab.is_running())
    setup._gen = 0.3
    tab.update_from_setup()
    _wait(app, lambda: not tab.is_running(), timeout=15)
    app.processEvents()

    r = tab.result
    assert r is not None
    assert r["amp"] <= 0.3 + 1e-9
    assert r["power_achieved"] < 0.999 * r["power"]
    assert "⚠ generator limit" in tab.status.text()
    assert "instead of 4 W" in tab.status.text()
    assert "⚠ generator limit" in tab.summary.text()
    assert "instead of 4 W" in tab.summary.text()
    assert max(acq_amps[-4:]) <= 0.3 + 1e-9
    tab.close()


# --------------------------------------------------------------------------- #
# Direct worker checks
# --------------------------------------------------------------------------- #
def test_overload_burst_check_uses_a_lowered_limit():
    """The burst amplitude (and its +6 dB check) must follow a limit lowered between the
    gain probe and the quiet tone."""
    import step_tab as st
    cfg = SimpleNamespace(run=1, mode=2, simulate=True, gen_limit=12.0, channels=[0],
                          level=2.0, burst_ms=50, rec_freq=1000.0, max_power=15.0, load=8.0,
                          overdrive=6, averages=1, load_note="")
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    drives = []
    orig = dev.arbitrary

    def arbitrary(buf, fa, amplitude):
        drives.append(amplitude)
        out = orig(buf, fa, amplitude)
        if len(drives) == 2 and hasattr(w, "set_gen_limit"):
            w.set_gen_limit(0.1)                      # too low for +6 dB: must be refused
        return out

    dev.arbitrary = arbitrary
    with pytest.raises(RuntimeError, match="puts the burst at"):
        w._recovery(dev)
    assert len(drives) == 2                           # the burst was never driven
    assert cfg.gen_limit == pytest.approx(0.1)
