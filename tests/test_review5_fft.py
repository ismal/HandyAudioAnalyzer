"""Fifth review (2026-12), FFT finding FFT5-1: a lowered generator limit during a running
FFT measurement reached the spin box only, not the generator.

Simulation only: nothing here opens the HS3. Each test fails on the code before the fix.
"""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                     # noqa: E402
from PySide6.QtWidgets import QApplication                        # noqa: E402

import thd_tab                                                     # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _wait(app, cond, timeout=60):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert cond(), "condition not reached in time"


class _FakeFftWorker:
    def __init__(self):
        self.amps = []

    def isRunning(self):
        return True

    def set_amplitude(self, a):
        self.amps.append(a)


def test_fft5_1_lowered_limit_reaches_the_running_worker(app):
    """The Amplifier tab's limit clamps the amplitude box (setMaximum); the running
    generator must follow, as on the Bode and Balance tabs (BOD4-2)."""
    tab = thd_tab.ThdTab()
    tab.amplitude.setValue(4.0)
    tab.amplitude.setEnabled(False)                    # disabled while a measurement runs
    fake = _FakeFftWorker()
    tab.worker = fake
    tab.amplitude.setMaximum(0.5)                      # what _apply_setup does
    assert tab.amplitude.value() == pytest.approx(0.5)
    assert fake.amps == [pytest.approx(0.5)]
    tab.amplitude.setMaximum(12.0)                     # raised again: the value stays 0.5
    assert fake.amps == [pytest.approx(0.5)]
    tab.worker = None
    tab.close()


def test_fft5_1_generator_follows_in_a_continuous_run(app, monkeypatch):
    """Simulate: a continuous run at 4.0 V, lowered to 0.5 V mid-run; the captures after
    it are made with the generator at 0.5 V and the result carries 0.5 V."""
    amps = []
    orig_start, orig_cap = thd_tab.SimBackend.start_gen, thd_tab.SimBackend.capture

    def start_gen(self, kind, f, amplitude):
        amps.append(amplitude)
        return orig_start(self, kind, f, amplitude)

    def capture(self, should_stop=None):
        amps.append(self.amp)
        return orig_cap(self, should_stop)

    monkeypatch.setattr(thd_tab.SimBackend, "start_gen", start_gen)
    monkeypatch.setattr(thd_tab.SimBackend, "capture", capture)
    tab = thd_tab.ThdTab()
    tab.simulate.setChecked(True)
    tab.amplitude.setValue(4.0)
    tab.n_avg.setValue(1)
    tab.start(True)                                    # continuous
    _wait(app, lambda: tab.last is not None)
    assert tab.worker.cfg.amplitude == pytest.approx(4.0)
    seen = len(amps)
    tab.worker.set_amplitude(0.5)                      # what the clamped box sends
    _wait(app, lambda: len(amps) > seen)
    assert amps[-1] == pytest.approx(0.5)
    assert tab.worker.cfg.amplitude == pytest.approx(0.5)
    assert tab.last["cfg"].amplitude == pytest.approx(0.5)
    tab.stop()
    _wait(app, lambda: not tab.is_running())
    tab.close()
