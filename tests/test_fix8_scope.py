"""Regressions for the eighth-review Oscilloscope findings (BOD8-1 … BOD8-3).
Simulation and fake workers/generators only; the HS3 is never opened."""
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                     # noqa: E402
from PySide6.QtWidgets import QApplication                        # noqa: E402

import scope_tab                                                  # noqa: E402
import tiepie_gui                                                 # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _no_dialogs(monkeypatch):
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(tiepie_gui.QMessageBox, name, staticmethod(lambda *a, **k: None))
        monkeypatch.setattr(scope_tab.QMessageBox, name, staticmethod(lambda *a, **k: None))


def wait_until(app, cond, timeout=15.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    app.processEvents()
    return cond()


class _FakeScopeWorker:
    def __init__(self):
        self.settings = []

    def isRunning(self):
        return True

    def update_settings(self, s):
        self.settings.append(s)


def _peak(s):
    return abs(s.gen_offset) if s.gen_wave == "DC" else s.gen_amp + abs(s.gen_offset)


def _running_tab(amp, offset, wave="Sine"):
    tab = scope_tab.ScopeTab()
    tab.set_gen_amp_limit(5.0)
    tab.gen_wave.setCurrentText(wave)
    tab.gen_amp.setValue(amp)
    tab.gen_offset.setValue(offset)
    tab._set_gen_button(True)
    tab._last_settings = tab.settings()
    fake = _FakeScopeWorker()
    tab.worker = fake
    return tab, fake


# --------------------------------------------------------------------------- BOD8-1
def test_bod8_1_lowered_limit_judged_on_worker_amplitude(app):
    """Worker runs Sine 3 V + 2 V; the UI amplitude was lowered to 1 V while the span
    is invalid (not pushed). Lowering the limit to 4 V must still reach the worker."""
    tab, fake = _running_tab(3.0, 2.0)
    try:
        tab.span.setCurrentText("abc")
        tab.gen_amp.setValue(1.0)                 # push fails: span invalid
        n = len(fake.settings)
        tab.set_gen_amp_limit(4.0)
        assert len(fake.settings) > n
        last = fake.settings[-1]
        assert last.gen_wave == "Sine"
        assert _peak(last) <= 4.0 + 1e-9
        assert tab._last_settings is last
    finally:
        tab.worker = None
        tab.close()


def test_bod8_1_fallback_clamps_with_worker_waveform(app):
    """Worker runs Sine 1.5 V + 3 V; the UI wave was switched to DC (not pushed).
    The fallback for a 2 V limit must use the Sine rule (amp + |offset|), not DC's."""
    tab, fake = _running_tab(1.5, 3.0)
    try:
        tab.span.setCurrentText("abc")
        tab.gen_wave.setCurrentText("DC")         # push fails
        tab.set_gen_amp_limit(2.0)
        last = fake.settings[-1]
        assert last.gen_wave == "Sine"
        assert _peak(last) <= 2.0 + 1e-9
    finally:
        tab.worker = None
        tab.close()


def test_bod8_1_no_push_when_worker_within_limit(app):
    tab, fake = _running_tab(1.0, 0.5)
    try:
        tab.span.setCurrentText("abc")
        tab.set_gen_amp_limit(4.0)
        assert fake.settings == []
    finally:
        tab.worker = None
        tab.close()


# --------------------------------------------------------------------------- BOD8-2
class _Gen:
    """Fake running generator: logs amplitude + |offset| after every write."""
    is_running = True
    has_frequency = has_amplitude = has_offset = True
    frequency_min, frequency_max = 1e-3, 2e6
    amplitude_min, amplitude_max = 0.0, 12.0
    offset_min, offset_max = -12.0, 12.0

    def __init__(self, amp, off):
        self.__dict__["log"] = []
        self.__dict__["v"] = dict(amplitude=amp, offset=off, signal_type=1,
                                  frequency=1e3, output_enable=True)

    def __getattr__(self, k):
        try:
            return self.__dict__["v"][k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, val):
        v = self.__dict__["v"]
        v[k] = val
        self.__dict__["log"].append((k, v["amplitude"] + abs(v["offset"])))

    def start(self):
        pass

    def stop(self):
        pass


def _hw(gen):
    hw = scope_tab.HwScope.__new__(scope_tab.HwScope)
    hw.lt = SimpleNamespace(ST_SINE=1, ST_SQUARE=4, ST_TRIANGLE=2, ST_DC=8, ST_NOISE=16)
    hw.gen = gen
    return hw


@pytest.mark.parametrize("old,new", [((0.5, 1.5), (1.5, 0.5)),    # amp up, offset down
                                     ((1.0, 1.0), (1.0, -0.5)),   # offset shrinks
                                     ((1.0, 1.0), (0.5, 0.5)),    # both shrink
                                     ((0.5, 0.5), (1.0, 1.0))])   # both rise
def test_bod8_2_running_generator_never_exceeds_the_larger_peak(old, new):
    gen = _Gen(*old)
    s = scope_tab.ScopeSettings(gen_on=True, gen_wave="Sine", gen_freq=1e3,
                                gen_amp=new[0], gen_offset=new[1])
    _hw(gen).set_generator(s)
    bound = max(old[0] + abs(old[1]), new[0] + abs(new[1]))
    peaks = [p for k, p in gen.log if k in ("amplitude", "offset")]
    assert max(peaks) <= bound + 1e-9, gen.log
    assert gen.amplitude == new[0] and gen.offset == new[1]


# --------------------------------------------------------------------------- BOD8-3
def test_bod8_3_old_worker_signals_ignored_after_synchronous_stop(app):
    tab = scope_tab.ScopeTab()
    try:
        tab.simulate.setChecked(True)
        tab.start_acquisition()
        assert wait_until(app, lambda: tab.last_frame is not None)
        tab.gen_btn.setChecked(True)
        time.sleep(0.5)                     # worker applies it; GUI processes no events
        tab.stop_acquisition(wait=True)
        assert not tab.is_running()
        for _ in range(50):
            app.processEvents()
            time.sleep(0.005)
        assert tab.gen_actual.text() == ""
        assert not tab.status.text().startswith("Running")
        assert tab.gen_btn.text() == "Start Generator"
    finally:
        tab.stop_acquisition(wait=True)
        tab.close()


def test_bod8_3_current_worker_signals_still_shown(app):
    tab = scope_tab.ScopeTab()
    try:
        tab.simulate.setChecked(True)
        tab.start_acquisition()
        assert wait_until(app, lambda: tab.last_frame is not None)
        tab.gen_btn.setChecked(True)
        assert wait_until(app, lambda: tab.gen_actual.text().startswith("Output:"))
        assert tab.rate_label.text()                 # _on_configured ran
    finally:
        tab.stop_acquisition(wait=True)
        tab.close()


def test_bod8_3_direct_call_without_sender_still_works(app):
    tab = scope_tab.ScopeTab()
    try:
        tab.worker = _FakeScopeWorker()          # a direct call while a worker runs
        tab._on_worker_status("Running…")
        assert tab.status.text().startswith("Running")
        tab._on_gen_state(dict(on=True, wave="Sine", freq=1e3, amp=1.0, offset=0.0))
        assert tab.gen_actual.text().startswith("Output: Sine")
    finally:
        tab.worker = None
        tab.close()
