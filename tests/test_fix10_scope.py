"""Tenth-review findings for the Oscilloscope tab and the shared generator ramp
(BOD10-2, BOD10-3, BOD10-4, BOD10-7).

Simulation, fake generators and fake drivers only: nothing here opens the HS3 (a fake
libtiepie module with the ST_* constants only is put in place for hs3_common.ramp_down).
"""
import math
import os
import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hs3_common  # noqa: E402
import scope_tab  # noqa: E402
import settings_store  # noqa: E402
from si_units import parse_freq  # noqa: E402

LT = SimpleNamespace(ST_SINE=1, ST_SQUARE=4, ST_TRIANGLE=2, ST_DC=8, ST_NOISE=16)


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


class _FakeClock:
    """hs3_common's clock in the tests: time passes only by its own sleep(), so a ramp
    never falls behind its schedule (and never skips a step) however loaded the machine
    is. The tests that time the ramp put the real clock back (`real_clock`)."""

    def __init__(self):
        self._t, self._lock = 1000.0, threading.Lock()

    def monotonic(self):
        with self._lock:
            return self._t

    def sleep(self, dt):
        with self._lock:
            self._t += max(0.0, dt)
        time.sleep(0)                                   # let other threads run


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """No dialogs, nothing written into the user's Documents, a constants-only libtiepie,
    and a fake clock for the ramps (tests that time the ramp use `real_clock`)."""
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(scope_tab.QMessageBox, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setitem(sys.modules, "libtiepie", LT)
    monkeypatch.setattr(hs3_common, "time", _FakeClock())
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.3)


@pytest.fixture
def real_clock(monkeypatch):
    monkeypatch.setattr(hs3_common, "time", time)


def wait_until(app, cond, timeout=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    app.processEvents()
    return cond()


class _Gen:
    """Fake HS3 generator: logs every write, start() and stop() (with the output values at
    that moment). `delay`: seconds each write takes (a slow USB); `on_write(k, v)`: hook."""
    has_frequency = has_amplitude = has_offset = True
    frequency_min, frequency_max = 1e-3, 2e6
    amplitude_min, amplitude_max = 0.0, 12.0
    offset_min, offset_max = -12.0, 12.0

    def __init__(self, running=False, amplitude=0.0, offset=0.0, signal_type=1, delay=0.0,
                 on_write=None):
        d = self.__dict__
        d["log"], d["delay"], d["on_write"] = [], delay, on_write
        d["v"] = dict(amplitude=amplitude, offset=offset, signal_type=signal_type,
                      frequency=1e3, output_enable=running, is_running=running)

    def __getattr__(self, k):
        try:
            return self.__dict__["v"][k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, val):
        d = self.__dict__
        if d["delay"]:
            time.sleep(d["delay"])
        d["v"][k] = val
        d["log"].append((k, val))
        if d["on_write"] is not None:
            d["on_write"](k, val)

    def start(self):
        self.__dict__["v"]["is_running"] = True
        self.__dict__["log"].append(("start", None))

    def stop(self):
        v = self.__dict__["v"]
        self.__dict__["log"].append(("stop", dict(offset=v["offset"], amplitude=v["amplitude"],
                                                  output=v["output_enable"])))
        v["is_running"] = False


def _writes(log, name, upto=None, after=None):
    """Values written to `name`, optionally only before the event `upto` / after `after`."""
    names = [k for k, _ in log]
    i0 = names.index(after) + 1 if after else 0
    i1 = names.index(upto, i0) if upto else len(log)
    return [v for k, v in log[i0:i1] if k == name]


def _stop_state(log):
    return [v for k, v in log if k == "stop"][0]


def _max_step(values, start):
    seq = [start] + list(values)
    return max(abs(b - a) for a, b in zip(seq, seq[1:]))


def _hw(gen):
    hw = scope_tab.HwScope.__new__(scope_tab.HwScope)
    hw.lt, hw.gen = LT, gen
    return hw


def _gen_settings(on=True, wave="Sine", amp=1.0, offset=0.0, freq=1e3):
    return scope_tab.ScopeSettings(gen_on=on, gen_wave=wave, gen_freq=freq, gen_amp=amp,
                                   gen_offset=offset)


# --------------------------------------------------------------------------- BOD10-2
def test_bod10_2_generator_off_ramps_offset_to_zero_with_the_amplitude():
    """Sine 1 V pk + 5 V: before the fix only the amplitude was ramped and stop() cut 5 V."""
    gen = _Gen(running=True, amplitude=1.0, offset=5.0)
    hs3_common.generator_off(gen)
    st = _stop_state(gen.log)
    assert st["offset"] == 0.0, gen.log                  # no DC step at the stop
    assert st["amplitude"] <= 0.0101                     # amplitude ramp kept
    offs = _writes(gen.log, "offset", upto="stop")
    assert offs == sorted(offs, reverse=True) and offs[-1] == 0.0
    assert _max_step(offs, 5.0) <= hs3_common.OFFSET_STEP + 1e-9
    assert len(offs) == 25                               # 5 V in 0.2 V steps
    amps = _writes(gen.log, "amplitude", upto="stop")
    assert amps == sorted(amps, reverse=True) and amps[-1] == pytest.approx(0.01)
    assert gen.log[-1] == ("output_enable", False)


@pytest.mark.parametrize("has_amplitude", [True, False])
@pytest.mark.parametrize("off", [10.0, -12.0])
def test_bod10_2_dc_offset_ramped_alone(has_amplitude, off):
    """The DC waveform (+10 V, -12 V) was cut in one step: ramp_down returned for ST_DC."""
    gen = _Gen(running=True, amplitude=1.0, offset=off, signal_type=LT.ST_DC)
    gen.__dict__["v"]["has_amplitude"] = has_amplitude
    hs3_common.generator_off(gen)
    assert _stop_state(gen.log)["offset"] == 0.0, gen.log
    assert _writes(gen.log, "amplitude") == []           # DC: the offset alone
    offs = _writes(gen.log, "offset", upto="stop")
    assert len(offs) == round(abs(off) / hs3_common.OFFSET_STEP) <= hs3_common.RAMP_STEPS_MAX
    assert _max_step(offs, off) <= hs3_common.OFFSET_STEP + 1e-9


def test_bod10_2_no_offset_keeps_the_old_amplitude_ramp():
    """Tabs with no offset (all but the Oscilloscope): no offset write, the same 15
    logarithmic amplitude steps as before."""
    gen = _Gen(running=True, amplitude=2.0, offset=0.0)
    hs3_common.generator_off(gen)
    assert _writes(gen.log, "offset") == []
    n = hs3_common.RAMP_STEPS
    assert _writes(gen.log, "amplitude") == pytest.approx(
        [2.0 * 0.01 ** (k / n) for k in range(1, n + 1)])
    assert [k for k, _ in gen.log][-2:] == ["stop", "output_enable"]


class _NoOffsetAttr(_Gen):
    @property
    def has_offset(self):
        raise AttributeError("has_offset")          # as a mock without it (DiAna's)


class _NoOffset(_Gen):
    has_offset = False


@pytest.mark.parametrize("cls", [_NoOffsetAttr, _NoOffset])
def test_bod10_2_generator_without_offset_still_ramps(cls):
    """A generator (or a mock) without an offset: the amplitude ramp as before."""
    gen = cls(running=True, amplitude=1.0, offset=3.0)
    hs3_common.generator_off(gen)
    assert _writes(gen.log, "offset") == []
    assert _writes(gen.log, "amplitude")[-1] == pytest.approx(0.01)
    assert gen.log[-1] == ("output_enable", False)


def test_bod10_2_ramp_time_stays_bounded_with_slow_writes(monkeypatch, real_clock):
    """60 offset steps with 20 ms per USB write would take 1.2 s; the ramp skips steps
    instead and keeps about RAMP_SECONDS."""
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.3)
    gen = _Gen(running=True, amplitude=0.0, offset=12.0, signal_type=LT.ST_DC)
    gen.__dict__["delay"] = 0.02
    t0 = time.monotonic()
    hs3_common.ramp_down(gen)
    dt = time.monotonic() - t0
    assert gen.offset == 0.0
    assert 0.25 <= dt < 0.7, dt


def test_bod10_2_ramp_takes_the_ramp_time(monkeypatch, real_clock):
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.2)
    gen = _Gen(running=True, amplitude=1.0, offset=-6.0)
    t0 = time.monotonic()
    hs3_common.ramp_down(gen)
    assert 0.18 <= time.monotonic() - t0 < 0.5
    assert gen.offset == 0.0 and gen.amplitude == pytest.approx(0.01)


def test_bod10_2_scope_stop_generator_ramps_offset():
    """Stop Generator (set_generator with gen_on=False) on Sine 1 V + 5 V."""
    gen = _Gen()
    hw = _hw(gen)
    hw.set_generator(_gen_settings(offset=5.0))
    assert gen.offset == 5.0
    gen.log.clear()
    assert hw.set_generator(_gen_settings(on=False, offset=5.0)) == dict(on=False)
    assert _stop_state(gen.log)["offset"] == 0.0, gen.log
    assert _max_step(_writes(gen.log, "offset", upto="stop"), 5.0) <= 0.2 + 1e-9
    assert len(_writes(gen.log, "offset", upto="stop")) == 25
    assert gen.output_enable is False


def test_bod10_2_scope_close_ramps_offset():
    """Stop, Stop all, a tab change and closing end the worker: HwScope.close()."""
    gen = _Gen()
    hw = _hw(gen)
    hw.scp, hw.serial = None, None
    hw.set_generator(_gen_settings(wave="DC", offset=10.0))
    gen.log.clear()
    hw.close()
    assert _stop_state(gen.log)["offset"] == 0.0, gen.log
    assert _max_step(_writes(gen.log, "offset", upto="stop"), 10.0) <= 0.2 + 1e-9
    assert len(_writes(gen.log, "offset", upto="stop")) == 50


def test_bod10_2_switch_on_ramps_the_offset_up():
    """Switching on DC +10 V: the offset starts at 0 V and is ramped up after the start."""
    gen = _Gen()
    g = _hw(gen).set_generator(_gen_settings(wave="DC", offset=10.0))
    assert _writes(gen.log, "offset", upto="start") == [0.0]
    up = _writes(gen.log, "offset", after="start")
    assert up == sorted(up) and up[-1] == 10.0
    assert _max_step(up, 0.0) <= 0.2 + 1e-9 and len(up) == 50
    assert g["offset"] == 10.0 and gen.offset == 10.0


def test_bod10_2_switch_on_without_offset_unchanged():
    gen = _Gen()
    g = _hw(gen).set_generator(_gen_settings(amp=2.0))
    assert [k for k, _ in gen.log][-1] == "start"
    assert _writes(gen.log, "offset") == [0.0]
    assert g["amp"] == 2.0 and g["offset"] == 0.0


def test_bod10_2_waveform_change_ramps_offset_down_and_up_again():
    """Sine 1 V + 5 V -> Square: the stop happens at 0 V offset, the restart ramps up."""
    gen = _Gen()
    hw = _hw(gen)
    hw.set_generator(_gen_settings(offset=5.0))
    gen.log.clear()
    hw.set_generator(_gen_settings(wave="Square", offset=5.0))
    assert _stop_state(gen.log)["offset"] == 0.0, gen.log
    assert _max_step(_writes(gen.log, "offset", upto="stop"), 5.0) <= 0.2 + 1e-9
    up = _writes(gen.log, "offset", after="start")
    assert up and up[-1] == 5.0 and _max_step(up, 0.0) <= 0.2 + 1e-9
    assert gen.signal_type == LT.ST_SQUARE and gen.amplitude == 1.0


def test_bod10_2_running_offset_change_unchanged():
    """Moving the offset of a running generator writes it as before (BOD8-2 order)."""
    gen = _Gen()
    hw = _hw(gen)
    hw.set_generator(_gen_settings(amp=1.0, offset=2.0))
    gen.log.clear()
    hw.set_generator(_gen_settings(amp=1.0, offset=1.5))
    names = [k for k, _ in gen.log]
    assert _writes(gen.log, "offset") == [1.5] and "stop" not in names
    assert names.index("offset") < names.index("amplitude")      # shrinking offset first


def test_bod10_2_ramp_offset_stops_on_request_and_without_ramp_time(monkeypatch):
    gen = _Gen(running=True, offset=0.0, signal_type=LT.ST_DC)
    calls = []
    hs3_common.ramp_offset(gen, 10.0, should_stop=lambda: calls.append(1) or len(calls) > 3)
    assert _writes(gen.log, "offset") == pytest.approx([0.2, 0.4, 0.6])   # stopped after 3
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)  # ramp time 0: at once
    gen.log.clear()
    hs3_common.ramp_offset(gen, -4.0)
    assert gen.log == [("offset", -4.0)]


# the worker paths: a fake HwScope that only replaces the instrument handling
class _FakeHw(scope_tab.HwScope):
    make_gen = None

    def __init__(self):
        self.lt, self.scp, self.serial = LT, None, None
        self.gen = type(self).make_gen()
        self.s, self.pre_ratio, self.trig_on, self.k = None, 0.0, False, (1.0, 1.0)
        self.stop_requested = None

    def open(self):
        return dict(name="Fake HS3", ranges=list(scope_tab.DEFAULT_RANGES), resolutions=[12],
                    waveforms=[w[0] for w in scope_tab.WAVEFORMS], ac=True,
                    **scope_tab.GEN_DEFAULT_LIMITS)

    def configure(self, s):
        self.s = s
        return dict(fs=2e6, n=10000, ranges=list(s.ranges), resolution=12, sr_max=10e6,
                    rl_max=131072)

    def capture(self, abort):
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.01:
            if abort():
                return None
            time.sleep(0.002)
        return None


def test_bod10_2_worker_stop_ramps_offset(app, monkeypatch):
    gens = []
    monkeypatch.setattr(_FakeHw, "make_gen", lambda: gens.append(_Gen()) or gens[-1])
    monkeypatch.setattr(scope_tab, "HwScope", _FakeHw)
    w = scope_tab.ScopeWorker(scope_tab.ScopeSettings(
        simulate=False, gen_on=True, gen_wave="DC", gen_offset=10.0))
    w.start()
    try:
        assert wait_until(app, lambda: gens and gens[0].offset == 10.0)
    finally:
        w.stop()
        assert w.wait(5000)
    log = gens[0].log
    assert _stop_state(log)["offset"] == 0.0, log
    assert _max_step(_writes(log, "offset", after="start", upto="stop"), 0.0) <= 0.2 + 1e-9
    assert len(_writes(log, "offset", after="start", upto="stop")) == 100   # 50 up, 50 down


def test_bod10_2_stop_during_the_ramp_up_ends_it(app, monkeypatch):
    """Stop while the offset is still ramping up: the ramp-up ends at once (the close
    then ramps down from there), so Stop all / closing is not held up by it."""
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.2)
    holder = {}

    def on_write(k, v):
        if k == "offset" and v > 0 and "w" in holder:
            holder["w"].stop()                     # Stop at the first step up

    gens = []
    monkeypatch.setattr(_FakeHw, "make_gen",
                        lambda: gens.append(_Gen(on_write=on_write)) or gens[-1])
    monkeypatch.setattr(scope_tab, "HwScope", _FakeHw)
    w = scope_tab.ScopeWorker(scope_tab.ScopeSettings(
        simulate=False, gen_on=True, gen_wave="DC", gen_offset=10.0))
    holder["w"] = w
    w.start()
    assert w.wait(5000)
    log = gens[0].log
    assert max(_writes(log, "offset")) < 1.0, log          # not ramped on to 10 V
    assert _stop_state(log)["offset"] == 0.0


def test_bod10_2_tab_stop_generator_and_stop_ramp_offset(app, monkeypatch):
    """Through the tab: Stop Generator (the scope keeps running), then Stop."""
    gens = []
    monkeypatch.setattr(_FakeHw, "make_gen", lambda: gens.append(_Gen()) or gens[-1])
    monkeypatch.setattr(scope_tab, "HwScope", _FakeHw)
    tab = scope_tab.ScopeTab()
    try:
        tab.simulate.setChecked(False)
        tab.gen_wave.setCurrentText("Sine")
        tab.gen_amp.setValue(1.0)
        tab.gen_offset.setValue(5.0)
        tab.gen_btn.setChecked(True)                      # opens the (fake) HS3 and runs
        assert wait_until(app, lambda: gens and gens[0].offset == 5.0)
        gen = gens[0]
        gen.log.clear()
        tab.gen_btn.setChecked(False)                     # Stop Generator
        assert wait_until(app, lambda: "stop" in [k for k, _ in gen.log])
        assert tab.is_running()
        assert _stop_state(gen.log)["offset"] == 0.0, gen.log
        tab.gen_btn.setChecked(True)                      # on again: ramps up
        assert wait_until(app, lambda: gen.is_running and gen.offset == 5.0)
        gen.log.clear()
        tab.stop_acquisition(wait=True)                   # Stop / Stop all / tab change
        assert _stop_state(gen.log)["offset"] == 0.0, gen.log
        assert not tab.is_running()
    finally:
        tab.stop_acquisition(wait=True)
        tab.close()


# --------------------------------------------------------------------------- BOD10-3
def test_bod10_3_waiting_for_trigger_comes_back_after_a_change(app):
    tab = scope_tab.ScopeTab()
    try:
        tab.simulate.setChecked(True)
        tab.trig_mode.setCurrentIndex(1)              # Normal
        tab.trig_level.setValue(5.0)                  # above the 1 V pk sine: no trigger
        tab.gen_btn.setChecked(True)                  # starts the scope with the generator
        assert wait_until(app, lambda: tab.status.text() == "Waiting for trigger…")
        statuses = []
        tab.worker.status.connect(statuses.append)
        tab.trig_level.setValue(4.0)                  # still above the signal
        assert wait_until(app, lambda: "Running…" in statuses, 5)
        # before the fix: "Running…" stayed, although nothing triggered
        assert wait_until(app, lambda: statuses[-1] == "Waiting for trigger…", 5), statuses
        assert tab.status.text() == "Waiting for trigger…"
        assert tab.trig_state.toPlainText() == "Waiting for trigger"
        assert tab.last_frame is None
        # a level the signal crosses: frames again, the status and indicator follow
        tab.trig_level.setValue(0.2)
        assert wait_until(app, lambda: tab.last_frame is not None)
        assert wait_until(app, lambda: tab.status.text() == "Running")
        assert tab.trig_state.toPlainText() == "Trig'd"
    finally:
        tab.stop_acquisition(wait=True)
        tab.close()


def test_bod10_3_auto_mode_never_waits(app):
    tab = scope_tab.ScopeTab()
    try:
        tab.simulate.setChecked(True)
        tab.trig_level.setValue(5.0)                  # Auto: free-runs without a trigger
        tab.gen_btn.setChecked(True)
        statuses = []
        tab.worker.status.connect(statuses.append)
        assert wait_until(app, lambda: tab.last_frame is not None)
        tab.trig_level.setValue(4.0)
        t0 = time.monotonic()
        wait_until(app, lambda: time.monotonic() - t0 > 1.0, 2)
        assert "Waiting for trigger…" not in statuses
        assert tab.trig_state.toPlainText().startswith("Auto")
    finally:
        tab.stop_acquisition(wait=True)
        tab.close()


def _run_normal(app, tab, level, span):
    tab.simulate.setChecked(True)
    tab.trig_mode.setCurrentIndex(1)                  # Normal
    tab.trig_level.setValue(level)
    tab.span.setCurrentText(span)
    tab._on_span_edited()
    tab.gen_btn.setChecked(True)
    assert wait_until(app, lambda: tab.worker is not None)
    statuses, states = [], []
    tab.worker.status.connect(statuses.append)
    tab.worker.status.connect(lambda _t: states.append(tab.trig_state.toPlainText()))
    tab.worker.frame.connect(lambda _f: states.append(tab.trig_state.toPlainText()))
    return statuses, states


def test_bod10_3_long_record_that_triggers_never_shows_waiting(app):
    """Normal, level 0.2 V on the 1 V sine, span 2 s: every capture triggers but lasts
    longer than 0.5 s. The status and the indicator flickered to "Waiting for trigger"
    during each capture (verifier of BOD10-3)."""
    tab = scope_tab.ScopeTab()
    try:
        statuses, states = _run_normal(app, tab, 0.2, "2 s")
        frames = []
        tab.worker.frame.connect(frames.append)
        assert wait_until(app, lambda: len(frames) >= 3, 15)
        assert "Waiting for trigger…" not in statuses, statuses
        assert "Waiting for trigger" not in states, states
        assert tab.trig_state.toPlainText() == "Trig'd"
    finally:
        tab.stop_acquisition(wait=True)
        tab.close()


def test_bod10_3_long_record_without_trigger_still_waits(app):
    """Span 0.5 s, nothing triggers: "Waiting for trigger…" still comes (after 1.5 × the
    record time), so the longer timeout does not hide a missing trigger."""
    tab = scope_tab.ScopeTab()
    try:
        statuses, _states = _run_normal(app, tab, 5.0, "500 ms")
        assert wait_until(app, lambda: tab.status.text() == "Waiting for trigger…", 10)
        assert tab.trig_state.toPlainText() == "Waiting for trigger"
        assert tab.last_frame is None
    finally:
        tab.stop_acquisition(wait=True)
        tab.close()


def test_bod10_3_stop_clears_waiting_indicator(app):
    """Normal, 0.2 V (Trig'd frames), then 5 V (Waiting for trigger), then Stop: the
    stopped scope showed "Stopped" while the indicator still said "Waiting for trigger"
    over the last, triggered frame (verifier of BOD10-3). It goes back to that frame's
    "Trig'd"."""
    tab = scope_tab.ScopeTab()
    try:
        tab.simulate.setChecked(True)
        tab.trig_mode.setCurrentIndex(1)              # Normal
        tab.trig_level.setValue(0.2)
        tab.gen_btn.setChecked(True)
        assert wait_until(app, lambda: tab.trig_state.toPlainText() == "Trig'd")
        tab.trig_level.setValue(5.0)                  # nothing triggers any more
        assert wait_until(app, lambda: tab.trig_state.toPlainText() == "Waiting for trigger", 5)
        assert tab.last_frame is not None and tab.last_frame["mode"] == "trig"
        tab.stop_acquisition(wait=True)
        app.processEvents()
        assert not tab.is_running()
        assert tab.status.text() == "Stopped"
        assert tab.trig_state.toPlainText() == "Trig'd"
    finally:
        tab.stop_acquisition(wait=True)
        tab.close()


def test_bod10_3_stop_without_a_frame_clears_the_indicator(app):
    """No frame at all in this run (Normal, level above the signal), then Stop: no
    "Waiting for trigger" is left on a stopped scope."""
    tab = scope_tab.ScopeTab()
    try:
        tab.simulate.setChecked(True)
        tab.trig_mode.setCurrentIndex(1)
        tab.trig_level.setValue(5.0)
        tab.gen_btn.setChecked(True)
        assert wait_until(app, lambda: tab.trig_state.toPlainText() == "Waiting for trigger", 5)
        tab.stop_acquisition(wait=True)
        app.processEvents()
        assert tab.status.text() == "Stopped"
        assert tab.trig_state.toPlainText() == ""
    finally:
        tab.stop_acquisition(wait=True)
        tab.close()


def test_bod10_3_stop_keeps_a_frame_indicator(app):
    """Stop while frames come (Auto): the indicator of the frame on screen stays."""
    tab = scope_tab.ScopeTab()
    try:
        tab.simulate.setChecked(True)
        tab.trig_level.setValue(5.0)                  # Auto, no trigger: Auto frames
        tab.gen_btn.setChecked(True)
        assert wait_until(app, lambda: tab.trig_state.toPlainText().startswith("Auto"))
        tab.stop_acquisition(wait=True)
        app.processEvents()
        assert tab.trig_state.toPlainText() == "Auto (no trigger)"
    finally:
        tab.stop_acquisition(wait=True)
        tab.close()


# --------------------------------------------------------------------------- BOD10-4
def _xrange(tab):
    return tab.plot.getViewBox().viewRange()[0]


def test_bod10_4_configured_keeps_zoom_unless_the_time_on_screen_changes(app):
    tab = scope_tab.ScopeTab()
    try:
        tab.worker = SimpleNamespace(isRunning=lambda: True)     # a running worker
        vb = tab.plot.getViewBox()
        vb.setXRange(-2e-4, 2e-4, padding=0)                     # the user's zoom
        # trigger / range / coupling change: same 5 ms on screen
        tab._on_configured(dict(fs=2e6, n=10000, sr_max=10e6))
        assert _xrange(tab) == pytest.approx([-2e-4, 2e-4])
        # record length 20 000: other rate, same time on screen
        tab._on_configured(dict(fs=4e6, n=20000, sr_max=10e6))
        assert _xrange(tab) == pytest.approx([-2e-4, 2e-4])
        # 16 bit: n rounded, 5.0022 ms, no new time on screen
        fs16 = scope_tab.SIM_SR_MAX[16]
        tab._on_configured(dict(fs=fs16, n=round(5e-3 * fs16), sr_max=fs16))
        assert _xrange(tab) == pytest.approx([-2e-4, 2e-4])
        # the rate cap gives another time on screen: the axis follows it
        tab._on_configured(dict(fs=fs16, n=16, sr_max=fs16))
        assert _xrange(tab) == pytest.approx([-8 / fs16, 8 / fs16])
    finally:
        tab.worker = None
        tab.close()


def test_bod10_4_live_trigger_change_keeps_zoom_span_change_resets(app):
    tab = scope_tab.ScopeTab()
    try:
        tab.simulate.setChecked(True)
        tab.start_acquisition()
        assert wait_until(app, lambda: tab.last_frame is not None)
        configured = []
        tab.worker.configured.connect(configured.append)
        tab.plot.getViewBox().setXRange(-2e-4, 2e-4, padding=0)
        tab.trig_level.setValue(0.2)                              # also a dragged line
        tab.trig_edge.setCurrentIndex(1)
        tab.ch_coupling[1].setCurrentIndex(1)
        tab.ch_range[0].setCurrentIndex(tab.ch_range[0].currentIndex() - 1)
        assert wait_until(app, lambda: len(configured) >= 1)
        n = len(configured)
        assert wait_until(app, lambda: tab.last_frame is not None and len(configured) == n)
        for _ in range(20):
            app.processEvents()
            time.sleep(0.01)
        assert _xrange(tab) == pytest.approx([-2e-4, 2e-4])         # zoom kept
        tab.span.setCurrentText("2 ms")
        tab._on_span_edited()                                       # a new span: reset
        assert _xrange(tab) == pytest.approx([-1e-3, 1e-3])
        assert wait_until(app, lambda: configured and
                          configured[-1]["n"] / configured[-1]["fs"] == pytest.approx(2e-3))
        app.processEvents()
        assert _xrange(tab) == pytest.approx([-1e-3, 1e-3])
    finally:
        tab.stop_acquisition(wait=True)
        tab.close()


# --------------------------------------------------------------------------- BOD10-7
@pytest.mark.parametrize("typed,text,hz", [
    ("10001", "10.001 kHz", 10001.0),
    ("1000.5", "1.0005 kHz", 1000.5),
    ("1.0005k", "1.0005 kHz", 1000.5),
    ("12345", "12.345 kHz", 12345.0),
    ("100.25", "100.25 Hz", 100.25),
    ("19.995k", "19.995 kHz", 19995.0),
    ("1k", "1 kHz", 1000.0),                    # round values look as before
    ("440", "440 Hz", 440.0),
    ("1.5M", "1.5 MHz", 1.5e6),
])
def test_bod10_7_generator_frequency_keeps_the_typed_digits(app, typed, text, hz):
    tab = scope_tab.ScopeTab()
    try:
        tab.gen_freq.setText(typed)
        tab.gen_freq.editingFinished.emit()
        assert tab.gen_freq.text() == text
        s = tab.settings()
        assert s.gen_freq == hz
        gen = _Gen()
        _hw(gen).set_generator(replace(s, gen_on=True))  # what the generator gets
        assert gen.frequency == hz
    finally:
        tab.close()


def test_bod10_7_limits_and_output_line(app):
    tab = scope_tab.ScopeTab()
    try:
        tab.gen_freq.setText("3M")
        tab._on_gen_freq_edited()
        assert tab.gen_freq.text() == "2 MHz" and "limited to 2 MHz" in tab.status.text()
        tab.gen_freq.setText("0.5")
        tab._on_gen_freq_edited()
        assert tab.gen_freq.text() == "1 Hz" and tab.settings().gen_freq == 1.0
        tab.worker = SimpleNamespace(isRunning=lambda: True)
        tab._on_gen_state(dict(on=True, wave="Sine", freq=10001.0, amp=1.0, offset=0.0))
        assert "10.001 kHz" in tab.gen_actual.text()
        tab._on_gen_state(dict(on=True, wave="Sine", freq=999.99994, amp=1.0, offset=0.0))
        assert "1 kHz" in tab.gen_actual.text()          # read-back noise not shown
    finally:
        tab.worker = None
        tab.close()


@pytest.mark.parametrize("f", [1.0, 1.5, 999.9995, 1000.0, 10001.0, 123456.789, 999999.9,
                               1999999.5, 2e6])
def test_bod10_7_fmt_gen_freq_round_trips(f):
    assert math.isclose(parse_freq(scope_tab.fmt_gen_freq(f)), f, rel_tol=1e-9)
