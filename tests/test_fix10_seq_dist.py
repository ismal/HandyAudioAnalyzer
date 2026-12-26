"""Fixes from the tenth review, Sequence / Distortion: a step that ends because a channel has
no signal is marked check and halts the sequence (FFT10-1, contract C3), the sequence's
running Bode step follows a lowered Max. output power (AMP10-6), and the Distortion tab
lowers the generator during the capture in flight, not after it (AMP10-5).

Fake tabs, fake scopes or Simulate: the HS3 is never opened; Documents and QSettings go to a
temporary folder."""

import math
import os
import sys
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """Documents in a temporary folder, no message box ever shown."""
    import settings_store
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path / "docs"))
    shown = []
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(
            lambda *a, _n=name, **k: shown.append((_n, a[2] if len(a) > 2 else ""))
            or QMessageBox.Ok))
    return shown


def pump(app, seconds, until):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return False


class _Setup:
    """What the sequence reads from the Amplifier tab; max. power and load can change."""

    def __init__(self, maxp=15.0, load=8.0):
        self.maxp, self.load = maxp, load

    def load_ohm(self):
        return self.load

    def max_power_w(self):
        return self.maxp

    def rated_w(self):
        return 10.0

    def dut_name(self):
        return "Test amp"

    def dut_notes(self):
        return ""

    def mains_hz(self):
        return 50.0

    def gen_limit_vpk(self):
        return 12.0


class _FakeTabs:
    def setCurrentWidget(self, w):
        pass


class _FakeSB:
    def showMessage(self, *a):
        pass


def _main(**tabs):
    tabs.setdefault("bode", object())                 # _next compares with main.bode
    return SimpleNamespace(tabs=_FakeTabs(), statusBar=lambda: _FakeSB(),
                           _measuring_tabs=lambda: [], **tabs)


def _seq(tmp_path, queue, test_power=1.0, setup=None, **tabs):
    import sequence_tab as st
    s = st.SequenceTab(_main(**tabs))
    s._write_report = lambda: None
    s.setup = setup or _Setup()
    s.folder = str(tmp_path)
    s._sim, s._test_power, s._gain = False, test_power, None
    s._active, s._stopping, s._group = True, False, "stereo"
    s._queue, s._i, s._records, s._restore = list(queue), 0, [], []
    s._stamp = __import__("datetime").datetime.now()
    return s


# =========================================================================== FFT10-1
NO_SIGNAL_ENDINGS = [
    # freq_tab's fixed-power returns before the fix (no '⚠') and after it
    "Done — 1.002 kHz: No signal on CH2 (check the wiring)",
    "Done — ⚠ 1.002 kHz: No signal on CH2 (check the wiring)",
    "Done — 20.4 Hz: No signal on CH1 and CH2 (check the wiring)",
    # THD vs power and Power bandwidth carried a '⚠' already, but did not halt
    "Done — 997 Hz: ⚠ No signal on CH1 (check the wiring)",
    "Done — ⚠ 3 frequencies, 1 kHz: No signal on CH1 (check the wiring)",
]


@pytest.mark.parametrize("status", NO_SIGNAL_ENDINGS)
def test_fft10_1_no_signal_is_check_and_halts(status):
    from sequence_tab import step_halts, step_ok
    assert not step_ok(status), status
    assert step_halts(status), status


@pytest.mark.parametrize("status, ok, halts", [
    ("Done — 37 points", True, False),
    ("Done", True, False),
    ("Done — 1 kHz: THD limit reached", True, False),
    ("Not measured at 1 W: needs 4 V pk from the generator, above the limit of 2 V pk.",
     False, False),
    ("Done · ⚠ generator limit: 0.25 W instead of 1 W", False, False),
])
def test_fft10_1_other_endings_unchanged(status, ok, halts):
    """No false halt: the benign endings keep their verdict."""
    from sequence_tab import step_halts, step_ok
    assert step_ok(status) == ok
    assert step_halts(status) == halts


class _FixedTab:
    """A tab that ends at once with `status` and no points (the THD vs frequency step)."""

    def __init__(self, status):
        from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QLabel
        self.simulate = QCheckBox()
        self.mode = QComboBox()
        self.mode.addItems(["Fixed power", "Fixed level", "Power bandwidth"])
        self.power = QDoubleSpinBox()
        self.power.setRange(0.01, 100)
        self.status = QLabel("Ready")
        self.summary = QLabel("")
        self.points = []
        self.started = 0
        self._left = 0
        self._end = status

    def start(self):
        self.started += 1
        self.status.setText(self._end)
        self._left = 1

    def is_running(self):
        if self._left:
            self._left -= 1
            return True
        return False


def test_fft10_1_sequence_halts_after_a_no_signal_step(app, tmp_path):
    """The reviewers' run: THD vs frequency ends 'Done — 1.002 kHz: No signal on CH2 (check
    the wiring)' with no point. It was recorded ✓ done and THD vs power started next."""
    import sequence_tab as st
    freq = _FixedTab("Done — 1.002 kHz: No signal on CH2 (check the wiring)")
    power = _FixedTab("Done")
    s = _seq(tmp_path, [st.STEPS[2], st.STEPS[3]], freq=freq, power=power)
    try:
        s._next()
        assert pump(app, 10, lambda: not s._active), "the sequence did not end"
        assert freq.started == 1
        assert [r["state"] for r in s._records] == ["check"]
        assert "no signal on ch2" in s._records[0]["status"].lower()
        assert power.started == 0                      # the amplifier is not driven on
        assert s.status.text().startswith("Stopped"), s.status.text()
        assert "Sequence stopped" in s.log.toPlainText()
    finally:
        s._poll.stop()
        s.deleteLater()


def test_fft10_1_real_freq_tab_with_a_dead_channel(app, tmp_path, monkeypatch):
    """The real THD vs frequency tab in Simulate with CH2 dead (lead off): the step is
    'check' and the sequence stops before THD vs power."""
    import amp_tab
    import freq_tab
    import power_tab
    import sequence_tab as st
    import thd_tab
    clock = SimpleNamespace(sleep=lambda s: None, monotonic=time.monotonic, time=time.time,
                            strftime=time.strftime)
    monkeypatch.setattr(power_tab, "time", clock)
    monkeypatch.setattr(thd_tab, "time", clock)
    for mod in (power_tab, freq_tab, thd_tab):
        monkeypatch.setattr(mod, "wait", lambda *a, **k: None)

    class DeadCH2(power_tab.SimAmp):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.noise = np.random.default_rng(1)

        def capture(self, should_stop=None):
            xs = super().capture(should_stop)
            return [self.noise.normal(0, 0.3e-3, len(x)) if ch == 1 else x
                    for x, ch in zip(xs, self.chs)]

    monkeypatch.setattr(freq_tab, "SimAmp", DeadCH2)
    amp = amp_tab.AmpTab()
    ft = freq_tab.FreqTab()
    ft.setup = amp
    ft.update_from_setup()
    power = _FixedTab("Done")
    s = _seq(tmp_path, [st.STEPS[2], st.STEPS[3]], freq=ft, power=power)
    s.setup = amp
    s._sim = True
    try:
        s._next()
        assert pump(app, 120, lambda: not s._active), "the sequence did not end"
        assert len(s._records) == 1, s._records
        rec = s._records[0]
        assert "no signal on ch2" in rec["status"].lower(), rec["status"]
        assert rec["state"] == "check"
        assert power.started == 0
        assert s.status.text().startswith("Stopped"), s.status.text()
    finally:
        s._poll.stop()
        s.deleteLater()
        ft.deleteLater()
        amp.deleteLater()


# =========================================================================== AMP10-6
def _gain_tab(gain):
    from PySide6.QtWidgets import QCheckBox, QLabel, QTableWidget, QWidget

    class GainTab(QWidget):
        def __init__(self):
            super().__init__()
            self.simulate = QCheckBox(self)
            self.at_1w = QCheckBox(self)
            self.status = QLabel("Ready", self)
            self.note = QLabel("", self)
            self.table = QTableWidget(0, 1, self)
            self.results = []
            self._left = 0

        def start(self):
            self.results = [dict(gain=[gain, gain])]
            self.status.setText("Done")
            self._left = 1

        def is_running(self):
            if self._left:
                self._left -= 1
                return True
            return False
    return GainTab()


class _BodeTab:
    """Runs until finish(); amplitude changes while it runs are what its worker adopts."""

    def __init__(self):
        from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QLabel
        self.simulate = QCheckBox()
        self.mode = QComboBox()
        self.mode.addItems(["Transfer", "Stereo: CH1 and CH2 vs generator"])
        self.amplitude = QDoubleSpinBox()
        self.amplitude.setDecimals(3)
        self.amplitude.setRange(0.01, 12.0)
        self.amplitude.setValue(1.0)
        self.status = QLabel("Ready")
        self.summary = QLabel("")
        self.results = []                    # no result: the record keeps no screenshot
        self.running = False
        self.adopted = []                    # levels handed to the running sweep
        self.amplitude.valueChanged.connect(
            lambda v: self.running and self.adopted.append(v))

    def start_sweep(self):
        self.running = True
        self.status.setText("Sweeping…")

    def finish(self):
        self.status.setText("Done")
        self.running = False

    def is_running(self):
        return self.running


def _start_bode_step(app, tmp_path, setup, gain=20.0, test_power=10.0):
    import sequence_tab as st
    amp, bode = _gain_tab(gain), _BodeTab()
    s = _seq(tmp_path, [st.STEPS[0], st.STEPS[1]], test_power=test_power, setup=setup,
             amp=amp, bode=bode)
    s._next()
    assert pump(app, 10, lambda: bode.running), "the Bode step did not start"
    return s, bode


def test_amp10_6_running_bode_step_follows_a_lowered_max_power(app, tmp_path):
    """x20 into 8 Ω at 10 W: 0.632 V pk. Max. output power lowered to 1 W while the sweep
    runs: the sweep goes on at 0.2 V pk (was: 0.632 V pk, ~10 W, against a 1 W limit)."""
    setup = _Setup(maxp=15.0)
    s, bode = _start_bode_step(app, tmp_path, setup)
    try:
        assert bode.amplitude.value() == pytest.approx(math.sqrt(160) / 20, abs=1e-3)
        setup.maxp = 1.0
        s.update_from_setup()
        assert s._test_power == 1.0
        assert bode.amplitude.value() == pytest.approx(0.2)
        assert bode.adopted == [pytest.approx(0.2)]
        # never raised again: Max. output power back up
        setup.maxp = 15.0
        s.update_from_setup()
        assert bode.amplitude.value() == pytest.approx(0.2)
        # a lower load needs a lower level for the same power: 1 W into 4 Ω at x20
        setup.load = 4.0
        s.update_from_setup()
        assert bode.amplitude.value() == pytest.approx(0.141)        # rounded down
        assert (0.141 * 20) ** 2 / 8 <= 1.0
        bode.finish()
        assert pump(app, 10, lambda: not s._active), "the sequence did not end"
        rec = s._records[-1]
        assert rec["key"] == "bode"
        assert rec["state"] == "check"                # two levels in one sweep
        note = rec["note"]
        assert note.startswith("⚠ generator 0.632 V pk for 10 W; lowered to 0.2, then 0.141 "
                               "V pk during the sweep"), note
        assert "max. output power 15 W, load 4 Ω" in note and "about 994 mW from then on" in note, note
        # the step's settings are put back, and the level follows nothing any more
        assert bode.amplitude.value() == pytest.approx(1.0)
        setup.maxp = 0.1
        s.update_from_setup()
        assert bode.amplitude.value() == pytest.approx(1.0)
    finally:
        s._poll.stop()
        s.deleteLater()


def test_amp10_6_limit_above_the_test_power_changes_nothing(app, tmp_path):
    """No false change: a Max. output power lowered but still above the test power."""
    setup = _Setup(maxp=15.0)
    s, bode = _start_bode_step(app, tmp_path, setup, test_power=1.0)
    try:
        assert bode.amplitude.value() == pytest.approx(0.2)
        setup.maxp = 5.0
        s.update_from_setup()
        assert bode.amplitude.value() == pytest.approx(0.2) and bode.adopted == []
        bode.finish()
        assert pump(app, 10, lambda: not s._active)
        rec = s._records[-1]
        assert rec["state"] == "done" and rec["note"] == "generator 0.2 V pk for 1 W"
    finally:
        s._poll.stop()
        s.deleteLater()


def test_amp10_6_bode_level_set_on_its_tab_is_left_alone(app, tmp_path):
    """Without a gain measured in this sequence the Bode tab's own amplitude is used: the
    Bode tab is not power-aware by design, so the sequence does not touch it."""
    import sequence_tab as st
    setup = _Setup(maxp=15.0)
    bode = _BodeTab()
    s = _seq(tmp_path, [st.STEPS[1]], test_power=10.0, setup=setup, bode=bode)
    try:
        s._next()
        assert pump(app, 10, lambda: bode.running)
        setup.maxp = 0.5
        s.update_from_setup()
        assert bode.amplitude.value() == pytest.approx(1.0) and bode.adopted == []
        bode.finish()
        assert pump(app, 10, lambda: not s._active)
    finally:
        s._poll.stop()
        s.deleteLater()


def test_amp10_6_level_at_the_box_minimum(app, tmp_path):
    """x20 at 1 W (0.2 V pk), Max. output power lowered to 0.1 mW: 2 mV pk is below the
    box's 0.01 V pk minimum; the level goes to 0.01 V pk, the note says so and the sweep is
    stopped, as that is 2.5 mW still (review R27-03)."""
    setup = _Setup(maxp=15.0)
    s, bode = _start_bode_step(app, tmp_path, setup, test_power=1.0)
    stopped = []
    bode.stop_sweep = lambda: stopped.append(1)
    try:
        assert bode.amplitude.value() == pytest.approx(0.2)
        setup.maxp = 1e-4
        s.update_from_setup()
        assert stopped
        assert bode.amplitude.value() == pytest.approx(0.01)
        bode.finish()
        assert pump(app, 10, lambda: not s._active)
        rec = s._records[-1]
        assert rec["state"] == "check"
        assert "lowered to 0.01 V pk" in rec["note"], rec["note"]
        assert "the Bode amplitude box cannot set 0.002 V pk" in rec["note"], rec["note"]
    finally:
        s._poll.stop()
        s.deleteLater()


@pytest.fixture(scope="module")
def win(app, tmp_path_factory):
    """The main window, with settings, reports and QSettings in a temporary folder and no
    message box ever shown."""
    import settings_store
    import tiepie_gui
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox
    tmp = tmp_path_factory.mktemp("win")
    mp = pytest.MonkeyPatch()
    mp.setattr(settings_store, "_documents", lambda: str(tmp))
    mp.setattr(tiepie_gui, "QSettings",
               lambda *a, **k: QSettings(str(tmp / "q.ini"), QSettings.IniFormat))
    for name in ("warning", "critical", "information"):
        mp.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
    mp.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    w = tiepie_gui.MainWindow()
    w._offer_save = lambda *a: True
    yield w
    w.stop_all()
    pump(app, 20, lambda: not w._busy())
    mp.undo()


def test_amp10_6_real_bode_sweep_adopts_the_lower_level(app, win):
    """The reviewer's run in the main window (Simulate, gain ~x20, 8 Ω): the Bode step at
    10 W, Max. output power lowered to 1 W after two points; the Bode worker goes on at
    ~0.2 V pk, and the step is 'check' with a note saying so."""
    import sequence_tab
    a, b, s = win.amp, win.bode, win.seq
    old = (a.max_power.value(), b.fstop.text(), b.points.value(), b.amplitude.value())
    a.max_power.setValue(15.0)
    b.fstop.setText("20k")
    b.points.setValue(40)
    try:
        for cb, step in zip(s.steps, sequence_tab.STEPS):
            cb.setChecked(step[0] in ("gain", "bode"))
        s.simulate.setChecked(True)
        s._ask_wiring = lambda *a: "continue"
        s._write_report = lambda: None
        s.power.setValue(10.0)
        s.start()
        assert pump(app, 120, lambda: b.is_running() and len(b.results) >= 2)
        g = s._gain
        assert g == pytest.approx(20, rel=0.1)
        assert b.worker.cfg.amplitude == pytest.approx(math.sqrt(160) / g, abs=2e-3)
        a.max_power.setValue(1.0)                      # the user lowers Max. output power
        want = math.floor(math.sqrt(16) / g * 1000 + 1e-6) / 1000
        assert b.amplitude.value() == pytest.approx(want)
        assert pump(app, 5, lambda: not b.is_running()
                    or b.worker.cfg.amplitude == pytest.approx(want))
        assert b.worker.cfg.amplitude == pytest.approx(want)
        assert (b.worker.cfg.amplitude * g) ** 2 / 16 <= 1.0 + 1e-9
        assert pump(app, 120, lambda: not s.is_running())
        rec = [r for r in s._records if r["key"] == "bode"][0]
        assert rec["state"] == "check"
        assert f"lowered to {want:.3g} V pk during the sweep" in rec["note"], rec["note"]
        assert s._test_power == 1.0
        assert b.amplitude.value() == pytest.approx(old[3])      # put back after the step
    finally:
        s.stop()
        pump(app, 30, lambda: not s.is_running())
        a.max_power.setValue(old[0])
        b.fstop.setText(old[1])
        b.points.setValue(old[2])


# =========================================================================== AMP10-5
class _LogScope:
    """Mixed into FakeScope: logs configure / start / fetch / lower_drive (with whether a
    capture was in flight) and calls on_start(scope) at each start and on_lower(scope)
    after a lowering."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.log = []
        self.on_start = self.on_lower = None

    def configure(self, s):
        self.log.append(("configure", s.gen_amp if s.gen_on else 0.0))
        return super().configure(s)

    def start(self):
        super().start()
        self.log.append(("start", self.cur["amp"] if self.cur["on"] else 0.0))
        if self.on_start is not None:
            self.on_start(self)

    def lower_drive(self, amp, on=True):
        in_flight = time.time() < self._t_ready
        done = super().lower_drive(amp, on)
        if done:
            self.log.append(("lower", amp if on else 0.0, in_flight))
            if self.on_lower is not None:
                self.on_lower(self)
        return done

    def fetch(self, stop_flag=lambda: False):
        fr = super().fetch(stop_flag)
        self.log.append(("fetch", fr is not None))
        return fr


def _settings(**k):
    from diana.runner import AnaSettings
    d = dict(gen_freq=1000.0, gen_amp=4.0, K=5, N=16384, captures=3, measure_gains=False)
    d.update(k)
    return AnaSettings(**d)


def _run_worker(monkeypatch, settings, on_start=None, on_lower=None, sim_device=None):
    """Runs a DianaWorker in this thread (no timing races) with a logging FakeScope.
    on_start(w, scope, measuring) / on_lower(w, scope). Returns (scope, statuses, updates)."""
    from diana import distortion_tab as dt
    from diana.scope import FakeScope

    class Scope(_LogScope, FakeScope):
        pass

    made, st, upd = [], [], []
    holder = {}

    def factory(*a, **k):
        sc = Scope(*a, **k)
        w = holder["w"]
        if on_start is not None:
            sc.on_start = lambda sc: on_start(w, sc, any(t.endswith("measuring") for t in st))
        if on_lower is not None:
            sc.on_lower = lambda sc: on_lower(w, sc)
        made.append(sc)
        return sc

    monkeypatch.setattr(dt, "FakeScope", factory)
    w = holder["w"] = dt.DianaWorker(settings, simulate=True, sim_device=sim_device)
    w.status.connect(st.append)
    w.update.connect(upd.append)
    w.failed.connect(lambda m: st.append("FAILED " + m))
    w.run()
    assert not any(t.startswith("FAILED") for t in st), st
    return made[0], st, upd


def _once(fn):
    """on_start that calls fn(w, scope) at the first start for which it returns True."""
    done = []

    def cb(w, sc, measuring):
        if not done and fn(w, sc, measuring):
            done.append(True)
    return cb


def _first_lower(log, value):
    i = next(i for i, e in enumerate(log) if e[0] == "lower" and e[1] == pytest.approx(value))
    assert log[i][2] is True, log[i]                   # the capture was still in flight
    return i


def test_amp10_5_lowered_limit_reaches_the_generator_during_the_capture(monkeypatch):
    """The generator limit lowered from 4 to 0.5 V pk right after a capture of the
    measuring loop started: the generator follows during that capture (was: only after
    it, 2.7 s at 5 Hz); the capture is left out, the run is set up again at 0.5 V pk and
    nothing after it plays above 0.5 V pk."""
    s = _settings()

    def lower(w, sc, measuring):
        if measuring:
            w.set_settings(replace(s, gen_amp=0.5))
        return measuring
    scope, st, upd = _run_worker(monkeypatch, s, on_start=_once(lower))
    log = scope.log
    i = _first_lower(log, 0.5)
    assert [e for e in log[:i] if e[0] == "configure"][-1][1] == pytest.approx(4.0)
    assert log[i - 1] == ("start", 4.0)                # the capture it came in
    assert log[i + 1] == ("fetch", True)               # ... came in after the lowering
    assert log[i + 2] == ("configure", 0.5)            # set up again before the next one
    assert all(e[1] <= 0.5 + 1e-12 for e in log[i:] if e[0] in ("configure", "start"))
    assert upd and upd[-1]["settings"].gen_amp == pytest.approx(0.5)
    assert any("done (3 captures)" in t for t in st), st


def test_amp10_5_unticking_the_generator_ramps_it_down_during_the_capture(monkeypatch):
    s = _settings(captures=2)
    n = {"sent": 0}

    def off(w, sc, measuring):
        # with the generator off no capture is usable: Stop after a few more
        if n["sent"]:
            n["sent"] += 1
            if n["sent"] > 3:
                w.stop()
        elif measuring:
            w.set_settings(replace(s, gen_on=False))
            n["sent"] = 1
    scope, st, upd = _run_worker(monkeypatch, s, on_start=off)
    log = scope.log
    i = _first_lower(log, 0.0)
    assert log[i + 1] == ("fetch", True)
    assert log[i + 2] == ("configure", 0.0)            # stopped once the capture is in
    assert all(e[1] == 0.0 for e in log[i:] if e[0] in ("configure", "start"))


def test_amp10_5_raised_amplitude_waits_for_the_capture(monkeypatch):
    """Never raised during a capture: a higher amplitude is set when the capture is in."""
    s = _settings(captures=2)

    def up(w, sc, measuring):
        if measuring:
            w.set_settings(replace(s, gen_amp=6.0))
        return measuring
    scope, st, upd = _run_worker(monkeypatch, s, on_start=_once(up))
    log = scope.log
    assert not any(e[0] == "lower" for e in log)
    k = log.index(("configure", 6.0))
    assert log[k - 1] == ("fetch", True)
    assert upd[-1]["settings"].gen_amp == pytest.approx(6.0)


def test_amp10_5_no_change_no_lowering(monkeypatch):
    """No false action: a run without settings changes never touches the generator in
    flight and ends normally."""
    scope, st, upd = _run_worker(monkeypatch, _settings(captures=3))
    assert not any(e[0] == "lower" for e in scope.log)
    assert not scope.drive_lowered
    assert any("done (3 captures)" in t for t in st), st


def test_amp10_5_change_taken_back_during_the_capture(monkeypatch):
    """Lowered to 0.5 V pk and set back to 4 V pk before the capture was in: the
    generator, lowered at once, is set up at 4 V pk again (it stayed at 0.5 V pk with the
    run believing 4 V pk), and the capture taken at the lower level is left out."""
    s = _settings(captures=2)

    def lower(w, sc, measuring):
        if measuring:
            w.set_settings(replace(s, gen_amp=0.5))
        return measuring

    def back(w, sc):
        w.set_settings(s)
    scope, st, upd = _run_worker(monkeypatch, s, on_start=_once(lower), on_lower=back)
    log = scope.log
    i = _first_lower(log, 0.5)
    assert log[i + 1] == ("fetch", True)
    assert log[i + 2] == ("configure", 4.0)            # the generator plays 4 V pk again
    assert upd[-1]["settings"].gen_amp == pytest.approx(4.0)
    assert any("done (2 captures)" in t for t in st), st


@pytest.mark.parametrize("new, lowered", [(0.5, True), (2.0, False)])
def test_amp10_5_lowered_during_the_gain_steps(monkeypatch, new, lowered):
    """Reference mode with the device gain measured at the harmonics: the steps play a
    quarter of the amplitude (1 V pk of 4). A limit lowered to 0.5 V pk during a step
    lowers the generator in flight; 2 V pk is above the step level and changes nothing
    there. Either way the setup starts again, and nothing plays above the new limit."""
    s = _settings(reference=True, measure_gains=True, captures=2)

    def during_step(w, sc, measuring):
        if sc.cur["amp"] == pytest.approx(1.0) and sc.cur["on"]:
            w.set_settings(replace(s, gen_amp=new))
            sc.log.append(("sent", new))
            return True
        return False
    scope, st, upd = _run_worker(monkeypatch, s, on_start=_once(during_step),
                                 sim_device=dict(G=1.5))
    log = scope.log
    k = log.index(("sent", new))
    assert any(e[0] == "lower" for e in log) == lowered
    if lowered:
        i = _first_lower(log, new)
        assert i == k + 1                               # at the first poll of the capture
    assert all(e[1] <= new + 1e-12 for e in log[k:] if e[0] in ("configure", "start"))
    assert upd and upd[-1]["settings"].gen_amp == pytest.approx(new)


def test_amp10_5_gain_step_change_taken_back(monkeypatch):
    """Lowered and set back during a gain step: the step is not measured on at the
    lowered level; the setup starts again at the set amplitude."""
    s = _settings(reference=True, measure_gains=True, captures=2)

    def during_step(w, sc, measuring):
        if sc.cur["amp"] == pytest.approx(1.0) and sc.cur["on"]:
            w.set_settings(replace(s, gen_amp=0.5))
            return True
        return False

    def back(w, sc):
        w.set_settings(s)
    scope, st, upd = _run_worker(monkeypatch, s, on_start=_once(during_step),
                                 on_lower=back, sim_device=dict(G=1.5))
    log = scope.log
    i = _first_lower(log, 0.5)
    assert log[i + 1] == ("fetch", True)
    assert log[i + 2] == ("configure", 4.0)            # begin() again, at 4 V pk
    assert upd and upd[-1]["settings"].gen_amp == pytest.approx(4.0)


def test_amp10_5_hs3_lower_drive(monkeypatch):
    """HS3Scope.lower_drive on a stand-in generator (no hardware): lowers the amplitude,
    never raises it, ramps down for off, and does nothing with the generator off."""
    from diana import scope as sc

    class Gen:
        amplitude = 4.0

    ramps = []
    monkeypatch.setattr(sc, "ramp_down", lambda g: ramps.append(g))
    hs = sc.HS3Scope.__new__(sc.HS3Scope)              # no libtiepie, no device
    hs.gen, hs._amp_on = Gen(), 4.0
    assert not hs.drive_lowered
    assert not hs.lower_drive(6.0) and hs.gen.amplitude == 4.0 and not hs.drive_lowered
    assert hs.lower_drive(0.5)
    assert hs.gen.amplitude == 0.5 and hs._amp_on == 0.5 and hs.drive_lowered
    assert not hs.lower_drive(0.5) and not hs.lower_drive(1.0)
    assert hs.lower_drive(0.5, on=False) and ramps == [hs.gen] and hs._amp_on == 0.0
    assert not hs.lower_drive(0.5, on=False) and len(ramps) == 1
    hs._amp_on = None                                  # generator off
    assert not hs.lower_drive(0.1) and not hs.lower_drive(0.1, on=False)
    hs.gen = None
    hs._amp_on = 4.0
    assert not hs.lower_drive(0.1)


def test_amp10_5_distortion_tab_lowers_through_the_worker(app, monkeypatch):
    """The tab's path: the Amplifier tab's generator limit (setMaximum on the amplitude)
    reaches a running worker's pending settings, which the capture poll applies."""
    from diana import distortion_tab as dt
    tab = dt.DistortionTab()
    sent = []

    class W:
        def isRunning(self):
            return True

        def set_settings(self, s):
            sent.append(s)

    try:
        tab.amp.setValue(4.0)
        tab.worker = W()
        tab.amp.setMaximum(0.5)
        assert sent and sent[-1].gen_amp == pytest.approx(0.5)
        tab.worker = None
    finally:
        tab.timer.stop()
        tab.deleteLater()


# ------------------------------------------- AMP10-5 (verifier): begin() no longer polling
def _many_changes(monkeypatch, s, amps, off_at=None, back_at=None, sim_device=None,
                  stop_after=None):
    """Sends amps[i] (None: nothing) at the i-th capture start, more changes than
    MAX_SETUP_RESTARTS, so begin() stops polling (as when the generator-limit box's down
    arrow is held during auto range / the gain steps). off_at: from that send on the
    generator is unticked; back_at: that send sets the run's own settings again. Logs
    ('sent', limit, poll_enabled) with the limit in force from then on."""
    from diana import distortion_tab as dt
    runners = []

    class R(dt.Runner):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            runners.append(self)
    monkeypatch.setattr(dt, "Runner", R)
    state = {"i": 0, "limit": s.gen_amp}

    def on_start(w, sc, measuring):
        i = state["i"]
        state["i"] += 1
        if stop_after is not None and i >= stop_after:
            w.stop()
            return
        if i >= len(amps) or amps[i] is None:
            return
        if back_at is not None and i == back_at:
            w.set_settings(s)
            state["limit"] = s.gen_amp
        else:
            off = off_at is not None and i >= off_at
            w.set_settings(replace(s, gen_amp=amps[i], gen_on=not off))
            state["limit"] = 0.0 if off else min(state["limit"], amps[i])
        sc.log.append(("sent", state["limit"], runners[0]._poll_enabled))
    scope, st, upd = _run_worker(monkeypatch, s, on_start=on_start, sim_device=sim_device)
    return scope, st, upd


def _never_above_the_limit(log):
    lim = None
    for k, e in enumerate(log):
        if e[0] == "sent":
            lim = e[1]
        elif lim is not None and e[0] in ("configure", "start", "lower"):
            assert e[1] <= lim + 1e-12, (k, e, lim, log[max(0, k - 8):k + 2])


_DOWN = [None, 3.0, 2.0, 1.5, 1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]


@pytest.mark.parametrize("ref", [False, True])
def test_amp10_5_many_lowerings_in_the_setup_never_raise_the_generator(monkeypatch, ref):
    """Eleven lowered limits during auto range (and the gain steps in reference mode):
    after MAX_SETUP_RESTARTS begin() no longer polls, and each further lowering, applied
    in flight, was undone by the next configure of the setup (0.2 lowered, then 0.3 V pk
    configured and started again). Now nothing plays above the limit in force, and the
    run ends measuring at the last one."""
    from diana.runner import MAX_SETUP_RESTARTS
    s = _settings(reference=ref, measure_gains=ref, captures=3)
    scope, st, upd = _many_changes(monkeypatch, s, _DOWN,
                                   sim_device=dict(G=1.5) if ref else None)
    log = scope.log
    sent = [e for e in log if e[0] == "sent"]
    assert len(sent) > MAX_SETUP_RESTARTS
    assert any(e[2] is False for e in sent)            # some came with polling off
    _never_above_the_limit(log)
    assert any("done (3 captures)" in t for t in st), st
    assert upd[-1]["settings"].gen_amp == pytest.approx(0.1)
    assert all(e[1] == pytest.approx(0.1) for e in log[-4:] if e[0] in ("configure", "start"))


def test_amp10_5_generator_unticked_after_polling_stopped(monkeypatch):
    """Many lowerings, then the generator switched off while begin() no longer polls: it
    stays off for the rest of the setup (it was switched on again at the setup's level)."""
    s = _settings(captures=3)
    scope, st, upd = _many_changes(monkeypatch, s, _DOWN, off_at=10, stop_after=40)
    log = scope.log
    k = next(i for i, e in enumerate(log) if e[0] == "sent" and e[1] == 0.0)
    assert log[k][2] is False                          # sent while polling was off
    _never_above_the_limit(log)
    assert any(e[0] == "lower" and e[1] == 0.0 for e in log[k:])


def test_amp10_5_taken_back_after_polling_stopped(monkeypatch):
    """No false lowering: many lowerings, then the run's own 4 V pk set again while
    begin() no longer polls. The setup kept the generator at the lowered level meanwhile;
    it is set up at 4 V pk again before a capture is used, and the run ends at 4 V pk."""
    s = _settings(captures=3)
    amps = _DOWN[:10] + [4.0]
    scope, st, upd = _many_changes(monkeypatch, s, amps, back_at=10)
    log = scope.log
    k = [i for i, e in enumerate(log) if e[0] == "sent"][-1]
    assert log[k][1] == pytest.approx(4.0) and log[k][2] is False
    assert any("done (3 captures)" in t for t in st), st
    assert upd[-1]["settings"].gen_amp == pytest.approx(4.0)
    # the captures used were taken at 4 V pk: the last configure and starts play 4 V pk
    tail = [e for e in log[k:] if e[0] in ("configure", "start")]
    assert tail[-1][1] == pytest.approx(4.0)
    last_cfg = [e for e in log if e[0] == "configure"][-1]
    assert last_cfg[1] == pytest.approx(4.0)


def test_amp10_5_runner_cfg_caps_the_setup_configures():
    """Runner._cfg passes settings through without a cap or below it, caps to a lowered
    level (or turns the generator off for 0) and then marks the drive lowered, so the run
    sets up again before it measures."""
    from diana.runner import Runner
    from diana.scope import HwSettings

    calls = []

    class Sc:
        drive_lowered = False

        def configure(self, hw):
            calls.append(hw)
            self.drive_lowered = False
            return {}
    r = Runner(Sc())
    hw = HwSettings(resolution=16, fs=48828.125, N=4096, ranges=(8.0, 8.0), gen_on=True,
                    gen_freq=1000.0, gen_amp=2.0, coherent=False)
    r._cfg(hw)
    assert calls[-1] == hw and not r.scope.drive_lowered
    r._drive_cap = 3.0                                  # above: unchanged
    r._cfg(hw)
    assert calls[-1] == hw and not r.scope.drive_lowered
    r._drive_cap = 0.5
    r._cfg(hw)
    assert calls[-1].gen_amp == 0.5 and calls[-1].gen_on and r.scope.drive_lowered
    r._drive_cap = 0.0
    r._cfg(hw)
    assert calls[-1].gen_on is False and r.scope.drive_lowered
    r._cfg(replace(hw, gen_on=False))                   # off stays off, nothing to cap
    assert calls[-1].gen_on is False and not r.scope.drive_lowered


# ------------------------------------------- AMP10-6 (verifier): the box's rounding
@pytest.mark.parametrize("gain", [19.99, 23.7, 7.13, 31.4])
def test_amp10_6_rounded_box_value_is_not_a_lowering(app, tmp_path, gain):
    """The box shows round(vin, 3), which can be above vin (x19.99 at 10 W into 8 Ω: vin
    0.63277, shown 0.633). An Amplifier-tab change that lowers nothing (a keystroke in the
    device name, a Max. output power still above the test power) left the level alone
    before; it was lowered to 0.632 and the step marked check. A real lowering still
    acts."""
    setup = _Setup(maxp=15.0)
    s, bode = _start_bode_step(app, tmp_path, setup, gain=gain)
    try:
        vin = math.sqrt(2 * 10.0 * 8.0) / gain
        shown = bode.amplitude.value()
        assert shown == pytest.approx(round(vin, 3))
        for maxp in (15.0, 15.0, 12.0, 10.0):
            setup.maxp = maxp
            s.update_from_setup()
        assert bode.amplitude.value() == shown and bode.adopted == []
        bode.finish()
        assert pump(app, 10, lambda: not s._active)
        rec = s._records[-1]
        assert rec["state"] == "done", rec
        assert rec["note"] == f"generator {shown:.3g} V pk for 10 W", rec["note"]
    finally:
        s._poll.stop()
        s.deleteLater()


def test_amp10_6_rounded_box_value_then_a_real_lowering(app, tmp_path):
    """x19.99: no change first, then Max. output power 1 W: the level goes down to
    0.2 V pk (vin 0.2001, rounded down), once; a repeated call changes nothing more."""
    setup = _Setup(maxp=15.0)
    s, bode = _start_bode_step(app, tmp_path, setup, gain=19.99)
    try:
        s.update_from_setup()
        assert bode.adopted == []
        setup.maxp = 1.0
        s.update_from_setup()
        s.update_from_setup()
        assert bode.adopted == [pytest.approx(0.2)]
        assert (0.2 * 19.99) ** 2 / 16 <= 1.0
        bode.finish()
        assert pump(app, 10, lambda: not s._active)
        rec = s._records[-1]
        assert rec["state"] == "check"
        assert "lowered to 0.2 V pk during the sweep" in rec["note"], rec["note"]
    finally:
        s._poll.stop()
        s.deleteLater()


# --------------------------------- AMP10-5 (verifier): a limit above the gain-step level
def test_amp10_5_limit_during_the_gain_steps_after_polling_stopped(monkeypatch):
    """More changes than MAX_SETUP_RESTARTS, then the limit lowered to 2.0 V pk while a
    gain step plays at a quarter of 3.9 V pk: lower_drive() has nothing to lower (2.0 is
    above 0.975), and begin() no longer polls. The setup's last configure raised the
    generator back to ~3.8 V pk against the 2.0 V pk limit; now it stays at or below
    2.0 V pk, and the run ends measuring at 2.0 V pk."""
    from diana import distortion_tab as dt
    s = _settings(reference=True, measure_gains=True, captures=2, gen_amp=3.9)
    runners = []

    class R(dt.Runner):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            runners.append(self)
    monkeypatch.setattr(dt, "Runner", R)
    state = {"n": 0, "limit": s.gen_amp, "done": False}

    def on_start(w, sc, measuring):
        r = runners[0]
        if state["done"]:
            return
        if r._poll_enabled:
            state["n"] += 1
            amp = s.gen_amp - 0.01 * state["n"]
            w.set_settings(replace(s, gen_amp=amp))
            state["limit"] = amp
            sc.log.append(("sent", amp, True))
        elif sc.cur["on"] and sc.cur["amp"] < 0.3 * state["limit"]:
            w.set_settings(replace(s, gen_amp=2.0))
            state["limit"], state["done"] = 2.0, True
            sc.log.append(("sent", 2.0, False))
    scope, st, upd = _run_worker(monkeypatch, s, on_start=on_start, sim_device=dict(G=1.5))
    log = scope.log
    assert state["done"], log
    k = log.index(("sent", 2.0, False))
    assert not any(e[0] == "lower" for e in log[k:])   # nothing to lower in flight
    _never_above_the_limit(log)
    assert upd and upd[-1]["settings"].gen_amp == pytest.approx(2.0)


def test_amp10_5_runner_cfg_caps_to_a_pending_level():
    """Runner._cfg with polling off: a lower level still pending caps the configure (off
    for a pending generator off); a higher one, or polling on, changes nothing."""
    from diana.runner import Runner
    from diana.scope import HwSettings

    calls = []

    class Sc:
        drive_lowered = False

        def configure(self, hw):
            calls.append(hw)
            self.drive_lowered = False
            return {}
    r = Runner(Sc())
    r.s = _settings(gen_amp=3.9)
    pend = {"p": None}
    r.peek_pending = lambda: pend["p"]
    hw = HwSettings(resolution=16, fs=48828.125, N=4096, ranges=(8.0, 8.0), gen_on=True,
                    gen_freq=1000.0, gen_amp=3.9, coherent=False)
    pend["p"] = replace(r.s, gen_amp=2.0)
    r._cfg(hw)                                          # polling on: begin() restarts instead
    assert calls[-1] == hw and r._drive_cap is None
    r._poll_enabled = False
    r._cfg(replace(hw, gen_amp=0.975))                  # gain step below: unchanged
    assert calls[-1].gen_amp == 0.975 and not r.scope.drive_lowered
    r._cfg(hw)
    assert calls[-1].gen_amp == 2.0 and r.scope.drive_lowered
    pend["p"] = replace(r.s, gen_amp=5.0)               # taken back: the cap stays
    r._cfg(hw)
    assert calls[-1].gen_amp == 2.0
    pend["p"] = replace(r.s, gen_on=False)
    r._cfg(hw)
    assert calls[-1].gen_on is False
    r2 = Runner(Sc())
    r2.s, r2._poll_enabled = r.s, False
    r2.peek_pending = lambda: replace(r.s, gen_amp=5.0)
    r2._cfg(hw)
    assert calls[-1] == hw and r2._drive_cap is None


# ------------------------- AMP10-5 (verifier): generator off during a later gain step
def test_amp10_5_generator_off_in_the_gain_steps_after_polling_stopped(monkeypatch):
    """Reference mode: more changes than MAX_SETUP_RESTARTS, so begin() no longer polls,
    then the generator unticked as gain step H3 starts. The next step's configure is capped
    to off, which crashed the run (FAILED TypeError in _step_N with no generator
    frequency). Now the steps stop, the generator stays off and the run goes on."""
    from diana import distortion_tab as dt
    s = _settings(reference=True, measure_gains=True, captures=2, gen_amp=3.9)
    runners = []

    class R(dt.Runner):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            runners.append(self)
    monkeypatch.setattr(dt, "Runner", R)
    state = {"n": 0, "done": False, "after": 0}

    def on_start(w, sc, measuring):
        r = runners[0]
        if state["done"]:
            state["after"] += 1
            if state["after"] >= 30:
                w.stop()
            return
        if r._poll_enabled:
            state["n"] += 1
            amp = s.gen_amp - 0.01 * state["n"]
            w.set_settings(replace(s, gen_amp=amp))
            sc.log.append(("sent", amp, True))
        elif (sc.cur["on"] and sc.cur["amp"] < 1.5
              and sc.cur["gf"] > 2.5 * s.gen_freq):     # first start of gain step H3
            w.set_settings(replace(s, gen_on=False))
            state["done"] = True
            sc.log.append(("sent", 0.0, False))
    scope, st, upd = _run_worker(monkeypatch, s, on_start=on_start, sim_device=dict(G=1.5))
    log = scope.log
    assert state["done"], log
    k = log.index(("sent", 0.0, False))
    assert any(e[0] == "lower" and e[1] == 0.0 for e in log[k:])   # off in flight
    _never_above_the_limit(log)                         # nothing above, nothing on again
    assert all(e[1] == 0.0 for e in log[k + 1:] if e[0] in ("configure", "start"))
    assert runners[0].s.gen_on is False                # the change was taken
    # the run went on capturing with the generator off (no tone: nothing usable) until Stop
    assert "no usable capture yet" in st[-2] and st[-1] == "Stopped", st[-4:]


@pytest.mark.parametrize("ntrig", [1, 3, 5, 7])
def test_amp10_5_runner_gain_steps_end_when_capped_to_off(ntrig):
    """Runner level: polling off and the generator lowered to off during the n-th gain-step
    capture. measure_gains() stops the steps (no TypeError), leaves the generator off with
    drive_lowered set, and reports the flat-gain model."""
    from diana.runner import Runner, AnaSettings
    from diana.scope import FakeScope
    s = AnaSettings(gen_freq=1000.0, gen_amp=3.9, K=5, N=16384, captures=2, reference=True,
                    measure_gains=True)
    sc = FakeScope(device=dict(G=1.5))
    sc.open()
    try:
        r = Runner(sc)
        r.stop_flag = lambda: False
        r.begin(s)
        assert r.gains is not None
        r._poll_enabled = False
        n = {"n": 0}
        grab = r._grab

        def grab_lowering():
            n["n"] += 1
            if n["n"] == ntrig:
                sc.lower_drive(0.0, on=False)
            return grab()
        r._grab = grab_lowering
        assert r.measure_gains() is None
        assert r.gains is None and not r.gain_info["ok"]
        assert "switched off" in r.gain_info["msg"]
        assert r.cur.get("gf") is None and sc.cur["on"] is False and sc.drive_lowered
    finally:
        sc.close()
