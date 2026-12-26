"""Nineteenth review, test sequence, Oscilloscope, settings and documents (SH19-1 to SH19-8).

Fake tabs, a recording generator or Simulate: the HS3 is never opened. Documents and QSettings
go to a temporary folder and no message box is shown. Nothing waits for a time to pass: the
sequence's ticks are given by hand and the ramps run on a clock of their own. Tests marked
"guard" also pass on the program before the fixes; those marked "repair" are for side effects
of the first fix and fail with it."""

import builtins
import csv
import datetime
import errno
import io
import math
import os
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import replace
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PySide6.QtCore import QSettings                              # noqa: E402
from PySide6.QtGui import QTextDocumentFragment                   # noqa: E402
from PySide6.QtWidgets import (                                   # noqa: E402
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QLabel, QMessageBox, QTableWidget,
    QWidget,
)

import bode_cal                                                   # noqa: E402
import hs3_common                                                 # noqa: E402
import scope_tab                                                  # noqa: E402
import sequence_tab as st                                         # noqa: E402
import settings_store                                             # noqa: E402
import thd_tab                                                    # noqa: E402
import theme                                                      # noqa: E402
import tiepie_gui                                                 # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def _mp():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="module", autouse=True)
def dialogs(_mp, tmp_path_factory):
    """Everything redirected for the whole module; the list of the message boxes asked for."""
    tmp = tmp_path_factory.mktemp("fix19shell")
    shown = []
    _mp.setattr(settings_store, "_documents", lambda: str(tmp))
    _mp.setattr(settings_store, "default_folder", lambda: str(tmp / "HAA"))
    for mod in (tiepie_gui, theme):
        _mp.setattr(mod, "QSettings",
                    lambda *a, **k: QSettings(str(tmp / "q.ini"), QSettings.IniFormat))
    for name in ("warning", "critical", "information", "question"):
        _mp.setattr(QMessageBox, name, staticmethod(
            lambda *a, _n=name, **k: shown.append((_n, *(str(x) for x in a[1:3])))
            or QMessageBox.Ok))
    return shown


@pytest.fixture(scope="module")
def win(app, dialogs):
    w = tiepie_gui.MainWindow()
    w._offer_save = lambda *a: True
    for t in w._measuring_tabs():
        if hasattr(t, "simulate"):
            t.simulate.setChecked(True)
    yield w
    w.stop_all()
    w.close()


def until(app, cond, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.002)
    return cond()


# =========================================================================== SH19-1
class _Tab(QWidget):
    """A tab whose worker has stopped before its last signals are handled: `finished` is
    what the queued signals do."""

    def __init__(self, final="Done"):
        super().__init__()
        self.simulate, self.at_1w = QCheckBox(self), QCheckBox(self)
        self.status = QLabel("Ready", self)
        self.summary, self.note = QLabel("", self), QLabel("", self)
        self.table = QTableWidget(0, 1, self)
        self.results = []
        self.running, self.started, self.final = False, 0, final

    def start(self):
        self.started += 1
        self.running = True
        self.status.setText("Measuring…")

    start_sweep = start

    def is_running(self):
        return self.running

    def request_stop(self):
        self.running, self.final = False, "Stopped"

    def finished(self):
        self.status.setText(self.final)


class _Setup:
    """What the sequence reads from the Amplifier tab."""

    def __init__(self, maxp=15.0, load=8.0, lim=12.0, name=""):
        self.maxp, self.load, self.lim, self.name = maxp, load, lim, name

    def load_ohm(self):
        return self.load

    def rated_w(self):
        return 10.0

    def mains_hz(self):
        return 50.0

    def max_power_w(self):
        return self.maxp

    def gen_limit_vpk(self):
        return self.lim

    def dut_name(self):
        return self.name

    def dut_notes(self):
        return ""


def _sequence(steps, folder, **tabs):
    main = SimpleNamespace(
        tabs=SimpleNamespace(setCurrentWidget=lambda w: None),
        statusBar=lambda: SimpleNamespace(showMessage=lambda *a: None),
        _measuring_tabs=lambda: list(tabs.values()), **{"bode": None, **tabs})
    s = st.SequenceTab(main)
    s.setup = _Setup()
    s._write_report = lambda: None
    s._configure = lambda key, tab: ""
    s.folder, s._sim, s._test_power, s._gain = str(folder), True, 1.0, None
    s._active, s._stopping = True, False
    s._queue, s._i, s._records, s._restore = list(steps), 0, [], []
    s._group = steps[0][2]
    s._ask_wiring = lambda *a: "continue"
    s._poll.setInterval(10 ** 7)                 # the ticks are given by the test
    return s


def _tick(s):
    s._poll.timeout.emit()


@pytest.mark.parametrize("step", st.STEPS, ids=[x[0] for x in st.STEPS])
def test_sh19_1_step_recorded_after_its_last_signals(app, tmp_path, step):
    """The worker has stopped, the tab has not handled its last signals yet: the tick in
    that gap recorded 'Measuring…' as done, without the clipping warning (up to 1 in 10 Bode
    steps). The same for every step."""
    tab = _Tab("Done  ⚠ 2 point(s) clipped (orange ×): not valid.")
    s = _sequence([step], tmp_path, **{step[3]: tab})
    try:
        s._next()
        _tick(s)
        assert tab.started == 1 and s._records == []
        tab.running = False
        _tick(s)                                  # in the gap
        assert s._records == [], s._records[0]["status"]
        tab.finished()
        _tick(s)
        assert [r["state"] for r in s._records] == ["check"]
        assert "2 point(s) clipped" in s._records[0]["status"]
        assert not s._poll.isActive()             # the last step: nothing left to poll
        assert until(app, lambda: not s._active), "the sequence did not end"
        assert s.status.text().startswith("Done"), s.status.text()
    finally:
        s._poll.stop()
        s.deleteLater()


def test_sh19_1_no_signal_added_at_the_end_still_halts(app, tmp_path):
    """The lost warning may be the one that must stop the sequence: 'no signal at CH1'."""
    bode, freq = _Tab("Done  ⚠ no signal at CH1 at 3 point(s): not valid."), _Tab()
    s = _sequence([st.STEPS[1], st.STEPS[2]], tmp_path, bode=bode, freq=freq)
    try:
        s._next()
        bode.running = False
        _tick(s)
        bode.finished()
        if s._poll.isActive():
            _tick(s)
        assert until(app, lambda: not s._active or freq.started), "nothing happened"
        assert freq.started == 0, "the amplifier was driven on"
        assert [r["state"] for r in s._records] == ["check"]
        assert s.status.text().startswith("Stopped")
    finally:
        s._poll.stop()
        s.deleteLater()


def test_sh19_1_real_bode_tab_in_the_gap(app, win, monkeypatch):
    """The real Bode tab and worker (Simulate, every point clipped), with no event handled
    between the thread's end and the tick: the record held a status from before the end."""
    import bode_hs3
    monkeypatch.setattr(bode_hs3, "print", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(bode_hs3.Simulated, "transfer_h", lambda self, f: 60 + 0j)
    b, s = win.bode, win.seq
    b.fstart.setText("1k")
    b.fstop.setText("2k")
    b.points.setValue(2)
    b.amplitude.setValue(5.0)
    recs = []
    monkeypatch.setattr(s, "_record", lambda step, state, status, dt, tab=None: recs.append(
        (state, status)), raising=False)
    monkeypatch.setattr(s, "_ask_wiring", lambda *a: "continue", raising=False)
    monkeypatch.setattr(s, "_write_report", lambda: None, raising=False)
    for step, cb in zip(st.STEPS, s.steps):
        cb.setChecked(step[0] == "bode")
    s._poll.setInterval(10 ** 7)
    try:
        s.simulate.setChecked(True)
        s.start()
        assert until(app, b.is_running), "the Bode step did not start"
        assert b.worker.wait(30000)
        _tick(s)
        assert recs == [], recs
        app.processEvents()
        _tick(s)
        assert len(recs) == 1 and recs[0][0] == "check", recs
        assert "clipped" in recs[0][1], recs
    finally:
        s.stop()
        until(app, lambda: not s.is_running())
        s._poll.setInterval(200)
        b.amplitude.setValue(1.0)


def test_sh19_1_guard_stop_and_a_second_run(app, tmp_path):
    """guard: Stop marks the running step 'stopped' and ends the sequence; a tab that starts
    a second run from its last signals is not recorded in between."""
    bode, freq = _Tab(), _Tab()
    s = _sequence([st.STEPS[1], st.STEPS[2]], tmp_path, bode=bode, freq=freq)
    try:
        s._next()
        bode.running = False
        _tick(s)
        if s._poll.isActive():                    # (the program before the fix records here)
            bode.start()
            _tick(s)
            assert s._records == []
        s.stop()
        bode.running = False
        bode.finished()
        for _ in range(2):
            if s._poll.isActive():
                _tick(s)
        assert until(app, lambda: not s._active)
        assert len(s._records) == 1 and freq.started == 0
        assert s.status.text().startswith("Stopped")
    finally:
        s._poll.stop()
        s.deleteLater()


def test_sh19_1_guard_stop_while_running(app, tmp_path):
    """guard: Stop during a step stops its tab, records it 'stopped' and ends there."""
    bode, freq = _Tab(), _Tab()
    s = _sequence([st.STEPS[1], st.STEPS[2]], tmp_path, bode=bode, freq=freq)
    try:
        s._next()
        s.stop()
        assert not bode.running and s._poll.isActive()
        bode.finished()
        for _ in range(2):
            if s._poll.isActive():
                _tick(s)
        assert until(app, lambda: not s._active)
        assert [r["state"] for r in s._records] == ["stopped"] and freq.started == 0
    finally:
        s._poll.stop()
        s.deleteLater()


def test_sh19_1_guard_step_that_never_starts(app, tmp_path):
    """guard: a step whose tab does not start is recorded 'failed' at once, with no tick."""
    tab = _Tab()
    tab.start = lambda: tab.status.setText("Instrument busy")
    s = _sequence([st.STEPS[2]], tmp_path, freq=tab)
    try:
        s._next()
        assert len(s._records) == 1
        assert (s._records[0]["state"], s._records[0]["status"]) == ("failed", "Instrument busy")
        assert not s._active and not s._poll.isActive()
    finally:
        s._poll.stop()
        s.deleteLater()


# =========================================================================== SH19-2
class _Clock:
    """hs3_common's clock: a sleep takes no time but moves it."""

    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, s)


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(hs3_common, "time", c)
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.3)
    return c


LT = SimpleNamespace(ST_SINE=1, ST_TRIANGLE=2, ST_SQUARE=4, ST_DC=8, ST_NOISE=16,
                     ST_ARBITRARY=32)


class _Gen:
    """Records (what, offset, peak level at the output) at every write; `hook(self)` runs
    after each offset or amplitude write on a running output."""
    has_frequency = has_amplitude = has_offset = True
    frequency_min, frequency_max = 1e-3, 2e6
    amplitude_min, amplitude_max = 0.0, 12.0
    offset_min, offset_max = -12.0, 12.0

    def __init__(self):
        self.log, self.hook = [], None
        self._amp = self._off = 0.0
        self.frequency, self.signal_type = 1e3, LT.ST_SINE
        self.output_enable = self.is_running = False

    @property
    def level(self):
        if not (self.is_running and self.output_enable):
            return 0.0
        return abs(self._off) + (0.0 if self.signal_type == LT.ST_DC else self._amp)

    def _wrote(self, what):
        self.log.append((what, self._off, self.level))
        if self.hook is not None and self.is_running and what in ("offset", "amplitude"):
            self.hook(self)

    @property
    def amplitude(self):
        return self._amp

    @amplitude.setter
    def amplitude(self, v):
        self._amp = float(v)
        self._wrote("amplitude")

    @property
    def offset(self):
        return self._off

    @offset.setter
    def offset(self, v):
        self._off = float(v)
        self._wrote("offset")

    def start(self):
        self.is_running = True
        self._wrote("start")

    def stop(self):
        self.is_running = False
        self._wrote("stop")

    def offsets(self, i0=0, i1=None):
        return [o for what, o, _ in self.log[i0:i1] if what == "offset"]


class _Hw(scope_tab.HwScope):
    """The real generator handling on a recording generator; no scope."""
    gen0 = None

    def __init__(self):                           # (not super's: it imports libtiepie)
        self.lt, self.scp, self.serial = LT, None, None
        self.gen = type(self).gen0
        self.s, self.pre_ratio, self.trig_on, self.k = None, 0.0, False, (1.0, 1.0)

    def open(self):
        return dict(name="Fake HS3", ranges=list(scope_tab.DEFAULT_RANGES), resolutions=[12],
                    waveforms=[w[0] for w in scope_tab.WAVEFORMS], ac=True,
                    **scope_tab.GEN_DEFAULT_LIMITS)

    def configure(self, s):
        self.s = s
        return dict(fs=2e6, n=10000, ranges=list(s.ranges), resolution=12, sr_max=10e6,
                    rl_max=131072)

    def capture(self, abort):
        for _ in range(5):
            if abort():
                return None
            time.sleep(0.001)
        return None


def _settings(wave="DC", offset=8.0, amp=0.5, on=True, limit=12.0, **kw):
    s = scope_tab.ScopeSettings(gen_on=on, gen_wave=wave, gen_amp=amp, gen_offset=offset, **kw)
    # (the program before the fix has no such field)
    return replace(s, gen_limit=limit) if hasattr(s, "gen_limit") else s


@pytest.fixture
def ramped(app, clock, monkeypatch):
    """run(first, at, newer): the real worker applies `first`, and the settings `newer` come
    when the offset gets to `at`. Returns the generator, where in its log they came and where
    `done` was seen (after that: the ramp-down of the stop)."""
    workers = []

    def run(first, at, newer, done, hw=_Hw):
        gen = _Gen()
        monkeypatch.setattr(hw, "gen0", gen)
        monkeypatch.setattr(scope_tab, "HwScope", hw)
        w = scope_tab.ScopeWorker(first)
        workers.append(w)
        mark = []

        def hook(g):
            if not mark and g.offset >= at - 1e-9:
                mark.append(len(g.log))
                w.update_settings(newer)
        gen.hook = hook
        w.start()
        assert until(app, lambda: mark and done(gen)), (mark, gen.log[-5:])
        n = len(gen.log)
        w.stop()
        assert w.wait(10000)
        return gen, mark[0], n
    yield run
    for w in workers:
        w.stop()
        w.wait(10000)


def _max_step(values):
    return max(abs(b - a) for a, b in zip(values, values[1:]))


def test_sh19_2_lowered_limit_ends_the_ramp_at_once(ramped):
    """DC 8 V, the limit lowered to 1 V when the ramp is at 3 V: the output went on to 8 V
    and came under the limit only after the ramp (2.6 s at 3 s ramp time)."""
    gen, i, n = ramped(_settings(offset=8.0), 3.0, _settings(offset=1.0, limit=1.0),
                       done=lambda g: g.offset == 1.0)
    assert [lv for _, _, lv in gen.log[i:n]] and max(lv for *_, lv in gen.log[i:n]) <= 1.0
    assert gen.log[n - 1][1] == 1.0
    assert max(gen.offsets()) == pytest.approx(3.0, abs=0.21)     # never higher than there


def test_sh19_2_lowered_limit_with_a_waveform(ramped):
    """Amplitude + |offset| keeps to the new limit from the first write on, also when the
    amplitude rises at the same time."""
    gen, i, n = ramped(_settings("Sine", offset=6.0, amp=0.5), 3.0,
                       _settings("Sine", offset=0.4, amp=0.8, limit=1.2),
                       done=lambda g: g.offset == 0.4 and g.amplitude == 0.8)
    assert max(lv for *_, lv in gen.log[i:n]) <= 1.2 + 1e-9, gen.log[i:n]


def test_sh19_2_generator_off_ends_the_ramp(ramped):
    """Stop Generator at 1 V: down from there (it rose to 8 V first)."""
    gen, i, n = ramped(_settings(offset=8.0), 1.0, _settings(offset=8.0, on=False),
                       done=lambda g: not g.is_running and g.log[-1][0] == "stop")
    off = [gen.log[i - 1][1]] + gen.offsets(i, n)
    assert off == sorted(off, reverse=True) and off[-1] == 0.0, off
    assert _max_step(off) <= hs3_common.OFFSET_STEP + 1e-9          # no thump at the stop


@pytest.mark.parametrize("target", [5.0, 0.0, -4.0, 2.0])
@pytest.mark.parametrize("wave", ["DC", "Sine"])
def test_sh19_2_new_offset_goes_on_from_the_present_level(ramped, wave, target):
    """A new offset at 3 V of a ramp to 8 V: the ramp turns to it from 3 V, without a step
    (it went to 8 V and jumped from there to the new value)."""
    gen, i, n = ramped(_settings(wave, offset=8.0), 3.0, _settings(wave, offset=target),
                       done=lambda g: g.offset == target)
    off = [gen.log[i - 1][1]] + gen.offsets(i, n)
    assert off[-1] == target
    assert _max_step(off) <= hs3_common.OFFSET_STEP + 1e-9, off
    up = target > off[0]
    assert off == sorted(off, reverse=not up), off


def test_sh19_2_waveform_change_does_not_restart_above_a_lowered_limit(ramped):
    """The limit is lowered while a waveform change ramps the running generator down: it
    started again at the old 6 V pk, and only then came down."""
    first = _settings("Sine", offset=0.0, amp=6.0)
    gen = _Gen()
    hw = _Hw.__new__(_Hw)
    hw.lt, hw.gen = LT, gen
    hw.set_generator(first)
    newer = []
    hw.stop_requested = lambda: bool(newer)
    gen.hook = lambda g: g.amplitude < 1.0 and newer.append(1)
    i = len(gen.log)
    hw.set_generator(replace(first, gen_wave="Square"))
    newer, gen.hook = [], None
    hw.stop_requested = lambda: False
    hw.set_generator(_settings("Square", offset=0.0, amp=1.0, limit=1.0))
    k = [what for what, *_ in gen.log].index("start", i)
    assert max(lv for *_, lv in gen.log[k:]) <= 1.0, gen.log[k:]
    assert gen.is_running and gen.signal_type == LT.ST_SQUARE and gen.amplitude == 1.0


def test_sh19_2_guard_there_and_back(ramped, monkeypatch):
    """guard: a change taken back before the worker gets to it. An ended ramp must not count
    as done, or the offset would stay at 3 V while the tab shows 8 V."""
    first = _settings(offset=8.0)
    workers, back = [], []
    real = scope_tab.ScopeWorker.update_settings
    monkeypatch.setattr(scope_tab.ScopeWorker, "update_settings",
                        lambda w, s: (workers.append(w), real(w, s))[1])

    class Hw(_Hw):
        def set_generator(self, s):
            g = super().set_generator(s)
            if workers and not back:              # once, right after the ramp it came in
                back.append(real(workers[0], first))
            return g
    gen, i, n = ramped(first, 3.0, _settings(offset=2.0), hw=Hw,
                       done=lambda g: back and g.offset == 8.0)
    assert gen.log[n - 1][1] == 8.0
    assert _max_step(gen.offsets(0, n)) <= hs3_common.OFFSET_STEP + 1e-9


def test_sh19_2_guard_other_settings_leave_the_ramp_alone(ramped):
    """guard: a new time span during the ramp is no reason to end it."""
    first = _settings(offset=8.0)
    gen, i, n = ramped(first, 3.0, replace(first, span=2e-3), done=lambda g: g.offset == 8.0)
    k = [what for what, *_ in gen.log].index("start")
    up = gen.offsets(k, n)
    assert up == sorted(up) and len(up) == 40, up                   # one ramp, 0.2 V steps


def test_sh19_2_through_the_tab(app, clock, monkeypatch):
    """The Amplifier tab's limit lowered to 1 V while the tab's DC 8 V ramps up."""
    gen, reached, go = _Gen(), threading.Event(), threading.Event()

    def hook(g):
        if g.offset >= 3.0 and not reached.is_set():
            reached.set()
            go.wait(20)
    gen.hook = hook
    monkeypatch.setattr(_Hw, "gen0", gen)
    monkeypatch.setattr(scope_tab, "HwScope", _Hw)
    tab = scope_tab.ScopeTab()
    try:
        tab.gen_wave.setCurrentText("DC")
        tab.gen_offset.setValue(8.0)
        tab.gen_btn.setChecked(True)                  # opens the (fake) HS3 and runs
        assert until(app, reached.is_set)
        i = len(gen.log)
        tab.set_gen_amp_limit(1.0)
        assert tab.gen_offset.value() == 1.0
        go.set()
        assert until(app, lambda: gen.offset == 1.0)
        assert max(lv for *_, lv in gen.log[i:]) <= 1.0, gen.log[i:]
        assert until(app, lambda: "offset +1 V" in tab.gen_actual.text())
    finally:
        go.set()
        tab.stop_acquisition(wait=True)
        tab.close()
    assert gen.offset == 0.0 and not gen.is_running


@pytest.fixture
def held(app, clock, monkeypatch):
    """The Oscilloscope tab on a recording generator whose worker is held at given writes:
    wait(condition on the generator) returns while the worker stands there, and the next
    wait() or free() lets it go on. Changes between the two all come within one ramp."""
    gen, at, go, want = _Gen(), threading.Event(), threading.Event(), [None]

    def hook(g):
        if want[0] is not None and want[0](g):
            want[0] = None
            at.set()
            go.wait(20)
            go.clear()
    gen.hook = hook
    monkeypatch.setattr(_Hw, "gen0", gen)
    monkeypatch.setattr(scope_tab, "HwScope", _Hw)
    tab, standing = scope_tab.ScopeTab(), []

    def free():
        if standing:
            standing.clear()
            go.set()

    def wait(cond):
        want[0] = cond
        free()
        assert until(app, at.is_set), gen.log[-5:]
        at.clear()
        standing.append(1)

    def begin(wave, amp, offset):
        tab.gen_wave.setCurrentText(wave)
        tab.gen_amp.setValue(amp)
        tab.gen_offset.setValue(offset)
        want[0] = lambda g: abs(g.offset) >= 0.8 * abs(offset)
        tab.gen_btn.setChecked(True)
        wait(want[0])
    yield SimpleNamespace(tab=tab, gen=gen, begin=begin, wait=wait, free=free)
    want[0] = None
    go.set()
    tab.stop_acquisition(wait=True)
    tab.close()


@pytest.mark.parametrize("wave, amp, offset, new, limit, field", [
    ("DC", 1.0, 9.0, 2.0, 4.0, "1k"),
    ("DC", 1.0, -9.0, -2.0, 4.0, "1k"),
    ("Sine", 1.0, 8.0, 1.0, 3.0, "1k"),
    ("Sine", 1.0, 8.0, 1.0, 3.0, "abc"),            # (a field that can't be read)
])
def test_sh19_2_repair_limit_lowered_on_the_way_down(app, held, wave, amp, offset, new, limit,
                                                     field):
    """repair: a lower offset during the ramp-up, then a limit that allows the new offset but
    not yet the output on its way down: nothing told the ramp, and the output stayed above
    the limit for up to 1.7 s of a 3 s ramp."""
    tab, gen = held.tab, held.gen
    held.begin(wave, amp, offset)
    tab.gen_offset.setValue(new)
    held.wait(lambda g: abs(g.offset) <= 0.7 * abs(offset))
    assert gen.level > limit + 1.0
    tab.gen_freq.setText(field)
    i = len(gen.log)
    tab.set_gen_amp_limit(limit)
    assert tab.gen_offset.value() == new and tab.gen_amp.value() == amp      # both allowed
    held.free()
    assert until(app, lambda: gen.offset == new)
    assert max(lv for *_, lv in gen.log[i:]) <= limit + 1e-9, gen.log[i:i + 5]
    off = [abs(o) for o in gen.offsets(i)]
    assert off == sorted(off, reverse=True)                     # and by a ramp from there on
    assert _max_step(off) <= hs3_common.OFFSET_STEP + 1e-9


def test_sh19_2_repair_two_lower_limits_in_one_ramp(app, held):
    """repair: each further limit acts at once too, also after the limit was raised in
    between (which alone is not sent to the worker)."""
    tab, gen = held.tab, held.gen
    held.begin("DC", 1.0, 9.0)
    tab.gen_offset.setValue(1.0)
    held.wait(lambda g: g.offset <= 6.5)
    for limit, then in ((5.0, 4.0), (3.0, 2.5)):
        i = len(gen.log)
        tab.set_gen_amp_limit(limit)
        held.wait(lambda g: g.offset <= then)
        assert max(lv for *_, lv in gen.log[i:]) <= limit, gen.log[i:]
        tab.set_gen_amp_limit(12.0)
    i = len(gen.log)
    tab.set_gen_amp_limit(2.0)
    held.free()
    assert until(app, lambda: gen.offset == 1.0)
    assert max(lv for *_, lv in gen.log[i:]) <= 2.0, gen.log[i:]


def test_sh19_2_repair_no_wait_before_the_next_change(ramped, monkeypatch):
    """repair: after a ramp cut short the worker waited 0.05 s for a generator to start that
    runs already, and a lower limit right behind it waited as well."""
    slept = []
    monkeypatch.setattr(scope_tab, "time", SimpleNamespace(
        monotonic=time.monotonic, sleep=lambda s: (slept.append(s), time.sleep(s))[1]))
    ramped(_settings(offset=8.0), 3.0, _settings(offset=1.0, limit=1.0),
           done=lambda g: g.offset == 1.0)                      # (it waits for the thread)
    assert 0.05 not in slept, slept


def test_sh19_2_guard_limit_that_changes_nothing(app, held):
    """guard: a limit lowered but still above a steady output, or raised during a ramp,
    writes nothing to the generator and ends no ramp and no capture."""
    tab, gen = held.tab, held.gen
    tab.set_gen_amp_limit(10.0)
    held.begin("DC", 1.0, 8.0)
    tab.set_gen_amp_limit(12.0)
    held.free()
    assert until(app, lambda: gen.offset == 8.0 and "offset +8 V" in tab.gen_actual.text())
    up = gen.offsets([what for what, *_ in gen.log].index("start"))
    assert up == sorted(up) and len(up) == 40, up                   # one ramp, 0.2 V steps
    i, version = len(gen.log), tab.worker._version
    tab.set_gen_amp_limit(9.0)
    assert tab.worker._version == version
    tab.stop_acquisition(wait=True)                             # (applied, or not, by then)
    off = gen.offsets(i)
    assert off[-1] == 0.0 and off == sorted(off, reverse=True) and len(off) == 40, off


def test_sh19_2_long_steps_are_interrupted_too(clock):
    """A 2 V ramp over 3 s writes every 0.2 s: asked in between, not only at a write. The
    result says whether the target was reached."""
    gen = _Gen()
    gen.is_running = gen.output_enable = True
    assert hs3_common.ramp_offset(gen, 2.0, 3.0, should_stop=lambda: clock.t >= 0.5) is False
    assert 0.5 <= clock.t <= 0.5 + 0.021 and 0.0 < gen.offset < 0.5
    assert hs3_common.ramp_offset(gen, 2.0, 3.0, should_stop=lambda: False) is True
    assert gen.offset == 2.0
    assert hs3_common.ramp_offset(gen, 1.0, 0.0) is True and gen.offset == 1.0


# =========================================================================== SH19-3
@pytest.fixture
def saved(win, tmp_path, dialogs):
    """A settings file with the limits 1 V pk / 5 W; the window then holds 2 V pk / 6 W."""
    path = str(tmp_path / "s.xml")
    win.amp.gen_limit.setValue(1.0)
    win.amp.max_power.setValue(5.0)
    settings_store.save(win, path)
    win.amp.gen_limit.setValue(2.0)
    win.amp.max_power.setValue(6.0)
    dialogs.clear()
    yield path
    win.amp.gen_limit.setValue(12.0)
    win.amp.max_power.setValue(15.0)


def _limit_in(path):
    return [p.text for p in ET.parse(path).iter("param") if p.get("name") == "gen_limit"]


def test_sh19_3_failed_save_keeps_the_old_file(win, saved, dialogs, monkeypatch):
    """A full disk after a third of the bytes: the good file was cut off, and at the next
    start the limits were back at 12 V pk / 15 W."""
    old = open(saved, "rb").read()
    real = ET.ElementTree.write

    def part(self, f, **k):
        b = io.BytesIO()
        real(self, b, **k)
        with open(f, "wb") as fh:
            fh.write(b.getvalue()[:len(old) // 3])
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(ET.ElementTree, "write", part)
    assert win._write(saved) is False
    assert dialogs == [("critical", "Can't save settings",
                        "[Errno 28] No space left on device")]
    assert open(saved, "rb").read() == old
    assert os.listdir(os.path.dirname(saved)) == ["s.xml"]            # nothing left behind
    monkeypatch.undo()
    assert win.load_settings_file(saved, quiet=True)
    assert (win.amp.gen_limit.value(), win.amp.max_power.value()) == (1.0, 5.0)


def test_sh19_3_repair_message_names_the_users_file(win, saved, dialogs, monkeypatch):
    """repair: an error with a file name in it named the temporary file beside the user's."""
    def refused(self, f, **k):
        raise OSError(errno.ENOSPC, "No space left on device", str(f))
    old = open(saved, "rb").read()
    monkeypatch.setattr(ET.ElementTree, "write", refused)
    assert win._write(saved) is False
    assert dialogs == [("critical", "Can't save settings",
                        str(OSError(errno.ENOSPC, "No space left on device", saved)))]
    assert open(saved, "rb").read() == old
    assert os.listdir(os.path.dirname(saved)) == ["s.xml"]


def test_sh19_3_file_is_replaced_by_a_complete_one(win, saved, monkeypatch):
    """The old file goes only once the new content is written completely."""
    seen = []
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (seen.append((_limit_in(a), _limit_in(b))),
                                                     real(a, b))[1])
    settings_store.save(win, saved)
    assert seen == [(["2.0"], ["1.0"])]
    assert _limit_in(saved) == ["2.0"] and os.listdir(os.path.dirname(saved)) == ["s.xml"]


def test_sh19_3_guard_replace_refused(win, saved, dialogs, monkeypatch):
    """guard: a file a sync program holds open cannot be replaced, but still be written."""
    def refused(a, b):
        raise PermissionError(errno.EACCES, "Access is denied", a, 5, b)
    monkeypatch.setattr(os, "replace", refused)
    assert win._write(saved) is True and dialogs == []
    assert _limit_in(saved) == ["2.0"] and os.listdir(os.path.dirname(saved)) == ["s.xml"]


def test_sh19_3_guard_folder_that_takes_no_new_file(win, saved, dialogs, monkeypatch):
    """guard: no file may be created beside the old one: it is written as before."""
    def no_new(f, *a, **k):
        if str(f).endswith(".tmp"):
            raise PermissionError(errno.EACCES, "Permission denied", f)
        return builtins.open(f, *a, **k)
    monkeypatch.setattr(settings_store, "open", no_new, raising=False)
    assert win._write(saved) is True and dialogs == []
    assert _limit_in(saved) == ["2.0"]


def test_sh19_3_guard_message_names_the_users_file(win, saved, dialogs):
    """guard: a read-only file is refused with the message it always had."""
    os.chmod(saved, 0o444)
    try:
        assert win._write(saved) is False
        assert dialogs == [("critical", "Can't save settings",
                            str(PermissionError(errno.EACCES, "Permission denied", saved)))]
        assert _limit_in(saved) == ["1.0"]
        assert os.listdir(os.path.dirname(saved)) == ["s.xml"]
    finally:
        os.chmod(saved, 0o644)


def _calibration(resolution):
    return bode_cal.Calibration(
        "transfer", [dict(freq_hz=f, gain_db=g, phase_deg=-g) for f, g in
                     ((10.0, 0.0), (1e3, 0.25), (1e5, -0.5))],
        2.0, resolution, created=datetime.datetime(2026, 12, 24, 10, 30), probes=(1.0, 10.0))


CAL_FILE = (b"# HandyAudioAnalyzer Bode loop-back calibration; mode=transfer; amplitude=2; "
            b"resolution=14; created=2026-12-24T10:30:00; probe1=1; probe2=10\n"
            b"freq_hz,gain_db,phase_deg\r\n10.0,0.0,-0.0\r\n1000.0,0.25,-0.25\r\n"
            b"100000.0,-0.5,0.5\r\n")


@pytest.mark.parametrize("named", [False, True])
def test_sh19_3_repair_failed_save_keeps_the_old_calibration(tmp_path, monkeypatch, named):
    """repair: the same for the Bode calibration, written straight onto the old file: a full
    disk after two of its points left a shorter calibration that loads without a word. The
    message is the same, and one with a file name in it names the calibration file."""
    path = str(tmp_path / "bode_calibration_transfer.csv")
    _calibration(14).save(path)
    told = (errno.ENOSPC, "No space left on device")

    class Writer(csv.DictWriter):
        def writerows(self, rows):
            super().writerows(list(rows)[:2])
            raise OSError(*told, *([files[-1]] if named else []))
    files = []
    monkeypatch.setattr(bode_cal, "open", lambda f, *a, **k: (
        files.append(str(f)), builtins.open(f, *a, **k))[1], raising=False)
    monkeypatch.setattr(bode_cal.csv, "DictWriter", Writer)
    with pytest.raises(OSError) as e:
        _calibration(16).save(path)
    assert str(e.value) == str(OSError(*told, *([path] if named else [])))
    assert open(path, "rb").read() == CAL_FILE
    assert os.listdir(tmp_path) == ["bode_calibration_transfer.csv"]
    monkeypatch.undo()
    back = bode_cal.Calibration.load(path)
    assert (len(back.points), back.resolution) == (3, 14)


def test_sh19_3_guard_calibration_file_as_before(tmp_path):
    """guard: the bytes written (new folder, new file, over an old one) and the message of a
    read-only file are what they were."""
    path = str(tmp_path / "new" / "c.csv")
    for _ in range(2):
        _calibration(14).save(path)
        assert open(path, "rb").read() == CAL_FILE
    os.chmod(path, 0o444)
    try:
        with pytest.raises(PermissionError) as e:
            _calibration(16).save(path)
        assert str(e.value) == str(PermissionError(errno.EACCES, "Permission denied", path))
        assert open(path, "rb").read() == CAL_FILE and os.listdir(tmp_path / "new") == ["c.csv"]
    finally:
        os.chmod(path, 0o644)


# ==================================================== the unit of a voltage (FFT, Hum, Taps)
@pytest.mark.parametrize("v, text", [
    (0.99996, "1 V"), (-0.99996, "-1 V"), (9.9996e-4, "1 mV"), (9.9996e-7, "1 µV")])
def test_repair_unit_from_the_rounded_voltage(v, text):
    """repair: 0.99996 V was '1000 mV'."""
    assert thd_tab.fmt_volt(v) == text


@pytest.mark.parametrize("v, text", [
    (1.0, "1 V"), (0.9999, "999.9 mV"), (-0.0123456, "-12.35 mV"), (28.284, "28.28 V"),
    (1234.5, "1234 V"), (2.5e-6, "2.5 µV"), (3e-8, "30 nV"), (0.0, "0 nV"),
    (float("nan"), "–")])
def test_guard_other_voltages_as_before(v, text):
    """guard: every other value reads as it did."""
    assert thd_tab.fmt_volt(v) == text


# =========================================================================== SH19-4
class _Bode(QWidget):
    """Runs until finish(); its amplitude box follows the generator limit like the real one."""

    def __init__(self):
        super().__init__()
        self.simulate = QCheckBox()
        self.mode = QComboBox()
        self.mode.addItems([tiepie_gui.MODE_STEREO])
        self.amplitude = QDoubleSpinBox()
        self.amplitude.setDecimals(3)
        self.amplitude.setRange(0.01, 12.0)
        self.amplitude.setValue(0.5)
        self.status, self.summary = QLabel("Ready"), QLabel("")
        self.results, self.running = [], False

    def start_sweep(self):
        self.running = True
        self.status.setText("Sweeping…")

    def stop_sweep(self):
        self.status.setText("Stopped")

    def is_running(self):
        return self.running


class _BodeStep:
    """The sequence's Bode step at 1 W into 8 Ω, with the gain (or without one) measured."""

    def __init__(self, folder, gain):
        self.bode, self.setup = _Bode(), _Setup()
        self.s = _sequence([st.STEPS[1]], folder, bode=self.bode)
        del self.s._configure
        self.s.setup, self.s._gain = self.setup, gain
        self.s._next()
        assert self.bode.running

    def limit(self, v):                           # as MainWindow._apply_setup does it
        self.setup.lim = v
        self.bode.amplitude.setMaximum(v)
        self.s.update_from_setup()

    def max_power(self, v):
        self.setup.maxp = v
        self.s.update_from_setup()

    def load(self, v):
        self.setup.load = v
        self.s.update_from_setup()

    def end(self):
        self.bode.running = False
        self.bode.status.setText("Done")
        for _ in range(2):
            if self.s._poll.isActive():
                _tick(self.s)
        return self.s._records[-1]


@pytest.fixture
def bode_step(app, tmp_path):
    made = []

    def make(gain=20.0):
        made.append(_BodeStep(tmp_path, gain))
        return made[-1]
    yield make
    for x in made:
        x.s._poll.stop()
        x.s._active = False
        x.s.deleteLater()


def test_sh19_4_lowered_generator_limit_is_in_the_report(bode_step):
    """x20 at 1 W: 0.2 V pk. The limit lowered to 0.02 V pk: the drive followed, the report
    said 'done' and '0.2 V pk for 1 W'."""
    b = bode_step()
    assert b.bode.amplitude.value() == 0.2
    b.limit(0.02)
    r = b.end()
    assert r["state"] == "check"
    assert r["note"] == (
        "⚠ generator 0.2 V pk for 1 W; lowered to 0.02 V pk during the sweep "
        "(Amplifier tab: generator limit 0.02 V pk): about 10 mW from then on")


def test_sh19_4_limit_and_power_in_either_order(bode_step):
    """The note names every level in order, whichever limit gave it."""
    b = bode_step()
    b.limit(0.02)
    b.max_power(0.5)                              # 0.141 V pk: no lower than it runs already
    assert b.bode.amplitude.value() == 0.02
    assert "lowered to 0.02 V pk during the sweep (Amplifier tab: generator limit 0.02 V pk)" \
        in b.end()["note"]
    b = bode_step()
    b.max_power(0.5)
    assert b.bode.amplitude.value() == 0.141      # rounded down
    b.limit(0.02)
    b.max_power(0.001)                            # 6.3 mV: below the box's 0.01 V pk
    r = b.end()
    assert r["state"] == "check"
    note = r["note"]
    # each with its own cause (review R25-07)
    assert ("lowered to 0.141 V pk (max. output power 0.5 W, load 8 Ω), then 0.02 V pk "
            "(generator limit 0.02 V pk), then 0.01 V pk (max. output power 0.001 W, load 8 Ω) "
            "during the sweep") in note, note
    assert "max. output power 0.001 W, load 8 Ω" in note
    # no level low enough: the sweep ends (review R27-03)
    assert "; stopped: the lowest level" in note


def test_sh19_4_without_a_measured_gain(bode_step):
    """The level set on the Bode tab is cut by the generator limit too: no power can be
    given, but the level is. Max. output power does not touch it."""
    b = bode_step(None)
    b.max_power(0.01)
    assert b.bode.amplitude.value() == 0.5
    b.limit(0.05)
    r = b.end()
    assert r["state"] == "check"
    assert r["note"] == (
        "⚠ generator 0.5 V pk as set on the Bode tab (no gain measured in this sequence); "
        "lowered to 0.05 V pk during the sweep (Amplifier tab: generator limit 0.05 V pk)")


@pytest.mark.parametrize("change", ["nothing", "limit above", "a name typed", "after the end",
                                    "raised"])
def test_sh19_4_guard_no_false_change(bode_step, change):
    """guard: only a level that really fell during the sweep changes the note."""
    b = bode_step(23.0)                           # 0.1739 V pk: the box shows 0.174, above it
    if change == "limit above":
        b.limit(0.18)
    elif change == "a name typed":
        for name in ("x", "xy"):
            b.setup.name = name
            b.s.update_from_setup()
    elif change == "after the end":
        b.bode.running = False                    # the tick that records it is still to come
        b.limit(0.02)
    elif change == "raised":
        b.limit(5.0)
        b.max_power(10.0)
        b.limit(12.0)
        b.max_power(15.0)
    r = b.end()
    assert (r["state"], r["note"]) == ("done", "generator 0.174 V pk for 1 W")


def test_sh19_4_through_the_main_window(app, win, monkeypatch):
    """The real order: the main window has lowered the Bode tab's box before the sequence
    hears of the new limit."""
    s, b = win.seq, win.bode
    monkeypatch.setattr(b, "is_running", lambda: True, raising=False)
    s._sim, s._test_power, s._gain, s._active = True, 1.0, 20.0, True
    try:
        s._note = s._configure_step("bode", b)
        level = b.amplitude.value()
        win.amp.gen_limit.setValue(0.02)
        assert b.amplitude.value() == 0.02 < level
        assert s._note.startswith(
            f"⚠ generator {level:.3g} V pk for 1 W; lowered to 0.02 V pk")
    finally:
        s._active, s._gain, s._note = False, None, ""
        s._restore_settings()
        win.amp.gen_limit.setValue(12.0)
        b.amplitude.setValue(1.0)


# =========================================================================== SH19-5
def _channels(win, ch1, ch2):
    a, b = win.scope.ch_en
    a.setChecked(True)
    b.setChecked(True)
    a.setChecked(ch1)
    b.setChecked(ch2)


@pytest.mark.parametrize("before", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("stored", [(False, True), (True, False), (True, True)])
def test_sh19_5_channel_boxes_load_as_saved(win, tmp_path, stored, before):
    """Only [CH1 off, CH2 on] over [on, off] failed: both channels stayed on."""
    path = str(tmp_path / "s.xml")
    try:
        _channels(win, *stored)
        settings_store.save(win, path)
        _channels(win, *before)
        assert settings_store.load(win, path) == []
        assert tuple(c.isChecked() for c in win.scope.ch_en) == stored
        assert [c.isVisible() for c in win.scope.curves] == list(stored)
    finally:
        _channels(win, True, True)


def test_sh19_5_guard_other_boxes_are_set_once(win, tmp_path, monkeypatch):
    """guard: a box that took its value is not touched again, on any tab."""
    path = str(tmp_path / "s.xml")
    settings_store.save(win, path)
    seen = []
    real = settings_store._set
    monkeypatch.setattr(settings_store, "_set", lambda w, kind, text: (
        seen.append(id(w)) if kind == "bool" else None, real(w, kind, text))[1])
    settings_store.load(win, path)
    assert len(seen) > 20 and len(seen) == len(set(seen))


# =========================================================================== SH19-6
@pytest.mark.parametrize("text", ["0", "0 ms", "0,0", "1e-30", "20", "abc"])
def test_sh19_6_refused_time_span_left_in_the_box(app, dialogs, text):
    """'0' and Enter is refused but stays in the box: the next change of any setting divided
    by it (an error box from the .pyw launcher each time)."""
    tab = scope_tab.ScopeTab()
    try:
        tab.simulate.setChecked(True)
        shown = tab.rate_label.text()
        tab.span.setCurrentText(text)
        tab._on_span_edited()
        assert "ime" in tab.status.text() and tab._status_is_error()
        tab._update_rate_estimate()                   # what every change calls
        assert tab.rate_label.text() == shown         # no rate made up from it either
        assert tab._push() is False and tab._span_value() == 5e-3
        dialogs.clear()
        tab.start_acquisition()                       # Run refuses it, as before
        assert tab.worker is None and dialogs[0][:2] == ("warning", "Invalid settings")
        tab.span.setCurrentText("2 ms")               # and a good value works again
        tab._on_span_edited()
        assert not tab._status_is_error() and "5 MSa/s" in tab.rate_label.text()
    finally:
        tab.close()


# =========================================================================== SH19-7
@pytest.mark.parametrize("name", ["Amp <V2> R&D", "KT88 <br> test", "R&D <b>EL84</b>",
                                  "x < y"])
def test_sh19_7_device_name_is_shown_as_typed(app, name):
    """'<V2>' was missing on the Sequence tab, '<br>' broke the line."""
    s = st.SequenceTab(SimpleNamespace())
    try:
        s.setup = _Setup(name=name)
        s.update_from_setup()
        text = QTextDocumentFragment.fromHtml(s.dut_label.text()).toPlainText()
        assert text.splitlines()[0] == f"Device: {name}"
    finally:
        s.deleteLater()


def test_sh19_7_guard_no_name(app):
    """guard: without a name the label says so, in italics."""
    s = st.SequenceTab(SimpleNamespace())
    try:
        s.setup = _Setup(name="")
        s.update_from_setup()
        assert "<b>Device</b>: <i>no name</i><br>" in s.dut_label.text()
    finally:
        s.deleteLater()


# =========================================================================== SH19-8
def test_sh19_8_readme_lists_every_tab():
    """sequence_tab.py, a whole tab, was missing; the small modules are in the manual."""
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as fh:
        text = fh.read()
    layout = text[text.index("## Project layout"):text.index("## Credits")]
    tabs = [f for f in os.listdir(ROOT) if f.endswith("_tab.py")]
    assert len(tabs) > 10 and [f for f in tabs if f"`{f}`" not in layout] == []
    assert "docs/MANUAL.md#26-project-structure" in layout


def test_sh19_guard_level_for_the_power():
    """guard: the numbers used above."""
    assert math.sqrt(2 * 1.0 * 8) / 20 == pytest.approx(0.2)
    assert math.sqrt(2 * 0.5 * 8) / 20 == pytest.approx(0.1414, abs=1e-4)
