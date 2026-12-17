"""Ninth review, Amplifier tab (amp_tab.py):
AMP9-1: a gain test that sees hardly any output stops with "Hardly any signal at the
output" (the sequence halts on it) instead of a benign "Not measured at 1 W";
AMP9-2: a point lowered for the power limit is the target point only within the target's
tolerance (1.27 W was labelled "1 W");
AMP9-3: the "compresses/clips" power-exponent test is not judged over a step of a few %
(±1 % gain noise stopped a linear amplifier);
AMP9-5: the first attempt at the target is predicted to stay below Max. output power;
AMP9-6: Stop while the instrument opens never starts the generator;
AMP9-7: a previous worker's queued signals do not touch a new run;
FFT9-1: typed limits and Load reach the other tabs on Enter / leaving the field only.

Synthetic measure_point models, Simulate and fake workers only: the HS3 is never opened.
"""

import math
import os
import random
import sys
import threading
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def pump(app, seconds, until=lambda: False):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return False


def _cfg(**kw):
    cfg = SimpleNamespace(freq=1000.0, level_rms=0.01, at_1w=True, load=8.0,
                          max_power=15.0, gen_limit=12.0, mains=50.0, simulate=True,
                          sim_gain=20.0, f_act=1000.0, resolution=16)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _setup(monkeypatch, cfg, model, cap=60):
    """GainWorker with a synthetic measure_point: model(pk, n) -> a gain (both channels)
    or a dict of overrides. Records every drive measured and every amplitude set."""
    import amp_tab
    w = amp_tab.GainWorker(cfg)
    monkeypatch.setattr(amp_tab, "wait", lambda *a, **k: None)
    drives, amps = [], []

    def measure(dev, f, args, rng):
        drives.append(args.amplitude)
        if len(drives) > cap:
            raise AssertionError("the gain test did not terminate")
        out = model(args.amplitude, len(drives))
        if not isinstance(out, dict):
            db = 20.0 * math.log10(out) if out > 0 else float("nan")
            out = dict(gain_db=db, gain2_db=db)
        r = dict(phase_deg=0.0, phase2_deg=0.0, clip_ch1=False, clip_ch2=False, freq_hz=f)
        r.update(out)
        return r

    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point", measure)
    orig_set = amp_tab.bode_hs3.Simulated.set_amplitude

    def set_amplitude(self, a):
        amps.append(a)
        return orig_set(self, a)

    monkeypatch.setattr(amp_tab.bode_hs3.Simulated, "set_amplitude", set_amplitude)
    steps, statuses, failed = [], [], []
    w.step.connect(steps.append)
    w.status.connect(statuses.append)
    w.failed.connect(failed.append)
    return w, SimpleNamespace(drives=drives, amps=amps, steps=steps, statuses=statuses,
                              failed=failed)


def _true_power(model, pk, load=8.0):
    """Output power (W) the model gives at `pk` V pk drive (sine)."""
    return (model(pk, 0) * pk) ** 2 / 2.0 / load


# --------------------------------------------------------------------------- #
# AMP9-1
# --------------------------------------------------------------------------- #
def test_amp9_1_min_gain_matches_power_tab():
    import amp_tab
    import power_tab
    assert amp_tab.MIN_GAIN == power_tab.MIN_GAIN


@pytest.mark.parametrize("level", [0.01, 0.5])
@pytest.mark.parametrize("at_1w", [True, False])
def test_amp9_1_dead_output_stops_with_hardly_any_signal(monkeypatch, level, at_1w):
    """Lead off / volume at zero / standby: a noise gain of 0.02. The test ended "Not
    measured at 1 W: needs 200 V pk" (a 'check'), and the sequence then ran Bode at the
    generator limit. It must stop at the first, 10 mV point with "Hardly any signal at
    the output", which halts the sequence, and never raise the generator."""
    import amp_tab
    import sequence_tab
    w, rec = _setup(monkeypatch, _cfg(level_rms=level, at_1w=at_1w), lambda pk, n: 0.02)
    w.run()
    assert not rec.failed, rec.failed
    st = rec.statuses[-1]
    assert st.startswith("Hardly any signal at the output"), st
    assert sequence_tab.step_halts(st) and not sequence_tab.step_ok(st)
    first = amp_tab.SAFE_FIRST_RMS * math.sqrt(2)
    assert rec.drives == [pytest.approx(first)]            # one capture, no raise
    assert all(a <= first * (1 + 1e-9) for a in rec.amps)
    assert [s["label"] for s in rec.steps] == ["small signal"]
    assert "Done" not in rec.statuses


def test_amp9_1_low_but_real_gain_is_still_measured(monkeypatch):
    """A real amplifier at a low volume setting (gain 0.5) is not 'no signal'."""
    w, rec = _setup(monkeypatch, _cfg(), lambda pk, n: 0.5)
    w.run()
    assert not rec.failed, rec.failed
    assert rec.statuses[-1] == "Done", rec.statuses
    assert rec.steps[-1]["label"] == "1 W"


# --------------------------------------------------------------------------- #
# AMP9-2
# --------------------------------------------------------------------------- #
def test_amp9_2_point_lowered_for_the_limit_is_not_labelled_above_target(monkeypatch):
    """Max. 1.3 W, a gain that steps up from 20 to 26 above 0.1 V pk drive: the 1 W
    attempt gave 1.69 W, _measure lowered it to 1.27 W and that was accepted and labelled
    "1 W". It must be re-levelled to the 1 W tolerance."""
    import amp_tab

    def model(pk, n):
        return 26.0 if pk >= 0.1 else 20.0

    w, rec = _setup(monkeypatch, _cfg(max_power=1.3), model)
    w.run()
    assert not rec.failed, rec.failed
    # the 1.69 W capture is named in the final status (review AMP10-1)
    assert rec.statuses[-1].startswith("Done"), rec.statuses
    hit = [s for s in rec.steps if s["label"] == "1 W"]
    assert hit, [s["label"] for s in rec.steps]
    p = max(hit[-1]["power"])
    assert 1.0 * (1 - amp_tab.LIMIT_TOL) <= p <= 1.0 * (1 + amp_tab.TARGET_TOL), p
    assert all(max(s["power"]) <= 1.3 * (1 + 1e-6) for s in rec.steps)


# --------------------------------------------------------------------------- #
# AMP9-3
# --------------------------------------------------------------------------- #
def test_amp9_3_gain_noise_gives_no_false_compression_stop(monkeypatch):
    """An amplifier linear up to well above 1 W (soft clip at 12 V pk) with ±1 % gain
    jitter per capture: the exponent over a 1-2 % re-level step read k < 1 and ended ~20 %
    of runs with "Output compresses/clips at 97x mW". No false compression stop."""
    falses = []
    for seed in range(40):
        for maxp in (2.0, 15.0):
            r = random.Random(seed)

            def model(pk, n, r=r):
                return 12.0 * math.tanh(20.0 * pk / 12.0) / pk * (1 + r.uniform(-0.01, 0.01))

            mp = pytest.MonkeyPatch()
            try:
                w, rec = _setup(mp, _cfg(max_power=maxp), model)
                w.run()
            finally:
                mp.undo()
            assert not rec.failed, rec.failed
            if "compresses" in rec.statuses[-1]:
                falses.append((seed, maxp, rec.statuses[-1]))
    assert not falses, falses


def test_amp9_3_hard_clip_just_below_the_target_stays_bounded(monkeypatch):
    """Output clipping hard at 0.95 W: the gain drops only a little at the 1 W drive and
    the re-level steps are small, so the exponent is not judged. The stage still ends in
    a few captures, never far above the 1 W drive, under the point's real power."""
    import amp_tab
    vmax = math.sqrt(0.95 * 8.0) * math.sqrt(2)                  # 3.9 V pk

    def model(pk, n):
        return min(20.0 * pk, vmax) / pk

    w, rec = _setup(monkeypatch, _cfg(), model)
    w.run()
    assert not rec.failed, rec.failed
    assert len(rec.drives) <= 2 + 1 + amp_tab.MAX_RELEVELS + 1, rec.drives
    drive_1w = math.sqrt(8.0) / 20.0 * math.sqrt(2)
    assert max(rec.drives) <= drive_1w * amp_tab.RAISE_MAX ** 2
    st = rec.statuses[-1]
    assert "compresses" in st or "not reached" in st, st
    last = rec.steps[-1]
    assert last["label"] == amp_tab.fmt_w(max(last["power"]))
    assert "Done" not in rec.statuses


# --------------------------------------------------------------------------- #
# AMP9-5
# --------------------------------------------------------------------------- #
def _expand(g0, g1, v0):
    """Gain rising with drive (crossover), from g0 towards g1 over v0 V pk."""
    return lambda pk, n: g0 + (g1 - g0) * (1 - math.exp(-pk / v0))


@pytest.mark.parametrize("g0,g1,v0", [(20.0, 30.0, 0.05), (10.0, 40.0, 0.1)])
@pytest.mark.parametrize("maxp", [0.2, 0.9, 1.0, 1.1])
def test_amp9_5_rising_gain_does_not_overshoot_max_power(monkeypatch, g0, g1, v0, maxp):
    """Max. output power at or just above the target: the first attempt at the target
    used the quarter-level gain alone and a gain still rising overshot Max. 1.3-2.5x for
    one capture. The prediction now follows the trend since the small-signal point and
    aims at most LIMIT_AIM x Max.; the target point is still found."""
    import amp_tab
    model = _expand(g0, g1, v0)
    w, rec = _setup(monkeypatch, _cfg(max_power=maxp), model)
    w.run()
    assert not rec.failed, rec.failed
    worst = max(_true_power(model, d) for d in rec.drives)
    assert worst <= maxp * 1.12, (worst / maxp, rec.drives)
    # a capture above 1.05x Max. is named in the final status (review AMP10-1)
    assert rec.statuses[-1].startswith("Done"), rec.statuses
    target = min(1.0, maxp)
    assert rec.steps[-1]["label"] == amp_tab.fmt_w(target)


def test_amp9_5_first_attempt_aims_below_max_for_a_linear_amp(monkeypatch):
    """Max. 1 W (the target itself): the first capture at the target level is predicted at
    most LIMIT_AIM x 1 W; the 1 W point is then reached as before."""
    import amp_tab
    w, rec = _setup(monkeypatch, _cfg(max_power=1.0), lambda pk, n: 20.0)
    w.run()
    assert rec.statuses[-1] == "Done", rec.statuses
    first_target = rec.drives[2]                      # small signal, quarter, target
    assert _true_power(lambda pk, n: 20.0, first_target) <= amp_tab.LIMIT_AIM * (1 + 1e-6)
    assert rec.steps[-1]["label"] == "1 W"
    assert 0.97 <= max(rec.steps[-1]["power"]) <= 1.0 * (1 + 1e-6)


# --------------------------------------------------------------------------- #
# AMP9-6
# --------------------------------------------------------------------------- #
def test_amp9_6_stop_while_opening_never_starts_the_generator(monkeypatch):
    import amp_tab
    w = amp_tab.GainWorker(_cfg())
    monkeypatch.setattr(amp_tab, "wait", lambda *a, **k: None)
    started, measured = [], []
    orig_trig = amp_tab.bode_hs3.Simulated.set_generator_trigger

    def set_generator_trigger(self, on):
        w.stop()                                   # Stop pressed while opening
        return orig_trig(self, on)

    def start_generator(self, f, a):
        started.append(a)
        return f

    monkeypatch.setattr(amp_tab.bode_hs3.Simulated, "set_generator_trigger",
                        set_generator_trigger)
    monkeypatch.setattr(amp_tab.bode_hs3.Simulated, "start_generator", start_generator)
    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point",
                        lambda *a, **k: measured.append(1))
    statuses = []
    w.status.connect(statuses.append)
    w.run()
    assert started == [], "the generator was started after Stop"
    assert measured == []
    assert statuses[-1] == "Stopped", statuses


# --------------------------------------------------------------------------- #
# AMP9-7
# --------------------------------------------------------------------------- #
def _res():
    return dict(label="small signal", vin=0.01, gain=[20.0, 19.0], gain_db=[26.0, 25.6],
                phase=[0.0, 0.0], vout=[0.2, 0.19], power=[0.005, 0.0045],
                clip=[False, False], freq=1000.0, load=8.0)


def test_amp9_7_previous_workers_finished_does_not_release_a_new_run(app, monkeypatch):
    """The previous run's `finished` (and its last status / step), still queued when Start
    made a new worker, released the new run's HS3 guard and enabled its controls. They must
    be dropped. Fake workers: nothing is opened."""
    from PySide6.QtCore import QThread, Signal
    import amp_tab
    from scope_tab import DeviceGuard

    gate = threading.Event()

    class FakeWorker(QThread):
        step = Signal(object)
        status = Signal(str)
        failed = Signal(str)
        made = []

        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.first = not FakeWorker.made
            FakeWorker.made.append(self)

        def stop(self):
            gate.set()

        def set_limits(self, *a, **k):
            pass

        def run(self):
            if self.first:
                self.status.emit("old run done")
                self.step.emit(_res())
            else:
                gate.wait(10)

    monkeypatch.setattr(amp_tab, "GainWorker", FakeWorker)
    guard = DeviceGuard()
    tab = amp_tab.AmpTab(busy=guard)
    try:
        tab.simulate.setChecked(False)              # takes the guard (fake worker: no HS3)
        tab.start()
        w1 = tab.worker
        assert w1.wait(5000)
        assert not tab.is_running()                 # its signals are still queued
        tab.start()
        w2 = tab.worker
        assert w2 is not w1 and w2.isRunning()
        pump(app, 0.3)                              # deliver the old run's signals
        assert guard.owner == amp_tab.OWNER, "the new run's HS3 guard was released"
        assert not tab.measure_btn.isEnabled() and tab.stop_btn.isEnabled()
        assert tab.results == []
        assert tab.status.text() != "old run done"
        gate.set()
        assert w2.wait(5000)
        assert pump(app, 2.0, lambda: guard.owner is None)
        assert tab.measure_btn.isEnabled()
    finally:
        gate.set()
        for w in FakeWorker.made:
            w.wait(5000)
        tab.deleteLater()


# --------------------------------------------------------------------------- #
# FFT9-1
# --------------------------------------------------------------------------- #
def _type(widget, text):
    from PySide6.QtTest import QTest
    widget.selectAll()
    QTest.keyClicks(widget, text)


def _enter(widget):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    QTest.keyClick(widget, Qt.Key_Return)


@pytest.mark.parametrize("name,typed,final", [("max_power", "20", 20.0),
                                              ("gen_limit", "1.5", 1.5),
                                              ("max_thd", "15", 15.0)])
def test_fft9_1_typed_limit_reaches_the_tabs_on_enter_only(app, name, typed, final):
    """Typing "20" over 15 W passed 2 W to every tab (and "1.5" passed 1 V pk, "15" 1 %).
    Only the confirmed value may be sent."""
    import amp_tab
    tab = amp_tab.AmpTab()
    spin = getattr(tab, name)
    seen = []
    tab.changed.connect(lambda: seen.append(spin.value()))
    old = spin.value()
    _type(spin.lineEdit(), typed)
    assert seen == [] and spin.value() == old
    _enter(spin.lineEdit())
    assert spin.value() == pytest.approx(final)
    assert seen == [pytest.approx(final)]
    tab.deleteLater()


def test_fft9_1_freq_tab_power_not_clamped_while_typing_max_power(app):
    """The reviewer's case: THD vs frequency's Output power 5 W was clamped for good to
    2 W while "20" was typed over 15 W."""
    import amp_tab
    import freq_tab
    amp = amp_tab.AmpTab()
    ft = freq_tab.FreqTab()
    ft.setup = amp
    amp.changed.connect(ft.update_from_setup)
    ft.update_from_setup()
    ft.power.setValue(5.0)
    _type(amp.max_power.lineEdit(), "20")
    _enter(amp.max_power.lineEdit())
    assert amp.max_power_w() == pytest.approx(20.0)
    assert ft.power.value() == pytest.approx(5.0)
    amp.deleteLater()
    ft.deleteLater()


def test_fft9_1_load_applies_on_enter_not_per_keystroke(app):
    """Typing "20" over 8 Ω sent 2 Ω first; clearing the text fell back to 8 Ω (and
    stopped running sweeps as a load change). Typed text applies on Enter / focus out."""
    import amp_tab
    tab = amp_tab.AmpTab()
    seen = []
    tab.changed.connect(lambda: seen.append(tab.load_ohm()))
    le = tab.load.lineEdit()
    _type(le, "20")
    assert seen == [] and tab.load_ohm() == 8.0
    _enter(le)
    assert tab.load_ohm() == 20.0 and seen and set(seen) == {20.0}
    seen.clear()
    tab.load.setCurrentText("4")                     # set from code: at once
    assert tab.load_ohm() == 4.0 and seen == [4.0]
    seen.clear()
    _type(le, "")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    QTest.keyClick(le, Qt.Key_Backspace)             # cleared, not confirmed
    assert tab.load.currentText() == ""
    assert seen == [] and tab.load_ohm() == 4.0
    assert "not a resistance" not in tab.summary.text()
    le.editingFinished.emit()                        # confirmed: the warning, 8 Ω used
    assert "not a resistance" in tab.summary.text() and tab.load_ohm() == 8.0
    tab.deleteLater()


def test_fft9_1_load_inline_completion_waits_for_focus_out(app):
    """With focus, typing "1" is completed inline to "16" (set without the user's
    keystroke): that must not be sent either until the field is left."""
    from PySide6.QtTest import QTest
    import amp_tab
    tab = amp_tab.AmpTab()
    tab.show()
    tab.load.setFocus()
    pump(app, 0.1)
    seen = []
    tab.changed.connect(lambda: seen.append(tab.load_ohm()))
    le = tab.load.lineEdit()
    le.selectAll()
    QTest.keyClicks(le, "1")
    assert seen == [] and tab.load_ohm() == 8.0
    le.editingFinished.emit()                        # Enter / focus out
    assert tab.load_ohm() == amp_tab.parse_load(tab.load.currentText())
    assert seen and seen[-1] == tab.load_ohm()
    tab.hide()
    tab.deleteLater()


def test_fft9_1_settings_load_still_applies(app):
    """settings_store sets the Load text from code (then emits editingFinished) and the
    limits with setValue: both still apply."""
    import amp_tab
    import settings_store
    tab = amp_tab.AmpTab()
    seen = []
    tab.changed.connect(lambda: seen.append((tab.load_ohm(), tab.max_power_w())))
    assert settings_store._set(tab.load, "choice", "4.7") is None
    assert tab.load_ohm() == pytest.approx(4.7)
    assert settings_store._set(tab.load, "choice", "16") is None    # one of the items
    assert tab.load_ohm() == 16.0
    assert settings_store._set(tab.max_power, "float", "20") is None
    assert tab.max_power_w() == pytest.approx(20.0)
    assert seen[-1] == (16.0, pytest.approx(20.0))
    tab.deleteLater()
