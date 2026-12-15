"""Fixes from the seventh review (AMP7-1 ... AMP7-10): gain test termination at the power
limit, keeping the 1 W point when Max. output power changes, re-clamping with the fresh
gain; Distortion pending settings during setup and Stop while opening, stale result after
Stop, non-finite THD+N band; sequence start exceptions, test power cap and no-result tabs.

Simulation, fake scopes/workers and synthetic devices only: the HS3 is never opened.
"""

import datetime
import math
import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _gain_cfg(**kw):
    cfg = SimpleNamespace(freq=1000.0, level_rms=0.01, at_1w=False, load=8.0,
                          max_power=15.0, gen_limit=12.0, mains=50.0, simulate=True,
                          sim_gain=20.0, f_act=1000.0, resolution=16)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _quick_cls():
    """FakeScope without the simulated capture time and with a configure log."""
    from diana.scope import FakeScope

    class Quick(FakeScope):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.log = []

        def configure(self, s):
            c = super().configure(s)
            self.log.append(s)
            return c

        def start(self):
            self._pending = True
            self._t_ready = 0.0

    return Quick


def _quick(**kw):
    return _quick_cls()(**kw)


def _seq_tab():
    import sequence_tab
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    main = SimpleNamespace(statusBar=lambda: SimpleNamespace(showMessage=lambda *a: None))
    tab = sequence_tab.SequenceTab(main)
    return app, tab


class _SeqSetup:
    def __init__(self, maxp=15.0):
        self.maxp = maxp

    def max_power_w(self):
        return self.maxp

    def dut_name(self):
        return "Test amp"

    def dut_notes(self):
        return ""

    def load_ohm(self):
        return 8.0

    def rated_w(self):
        return 10.0

    def gen_limit_vpk(self):
        return 12.0

    def mains_hz(self):
        return 50.0


# --------------------------------------------------------------------------- #
# AMP7-1
# --------------------------------------------------------------------------- #
def test_amp7_1_gain_step_between_limit_and_margin_terminates(monkeypatch):
    """A target whose predicted power lies between max_power and max_power * 1.05 was
    raised, clamped and requested again for ever. It must stop with the limit message."""
    import amp_tab
    target = math.sqrt(1.02 * 8.0) / 20.0             # 1.02 W into 8 ohm at x20
    cfg = _gain_cfg(level_rms=target, max_power=1.0, at_1w=False)
    w = amp_tab.GainWorker(cfg)
    monkeypatch.setattr(amp_tab, "wait", lambda *a, **k: None)
    calls = {"n": 0}
    orig = amp_tab.bode_hs3.measure_point

    def measure(dev, f, args, rng):
        calls["n"] += 1
        if calls["n"] > 30:
            raise AssertionError("the gain test did not terminate (AMP7-1)")
        return orig(dev, f, args, rng)

    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point", measure)
    statuses, steps = [], []
    w.status.connect(statuses.append)
    w.step.connect(steps.append)
    w.run()
    assert calls["n"] <= 30
    assert statuses and "above the limit" in statuses[-1]
    assert steps and all(max(r["power"]) <= 1.0 * 1.05 for r in steps)


# --------------------------------------------------------------------------- #
# AMP7-2
# --------------------------------------------------------------------------- #
def test_amp7_2_target_point_kept_when_limit_lowered_during_measurement(monkeypatch):
    """Max. output power lowered while the 1 W point is measured: the re-measured point
    at the clamped drive is at the new target and must be emitted, not dropped."""
    import amp_tab
    cfg = _gain_cfg(level_rms=0.01, at_1w=True, max_power=15.0)
    w = amp_tab.GainWorker(cfg)
    monkeypatch.setattr(amp_tab, "wait", lambda *a, **k: None)
    orig = amp_tab.bode_hs3.measure_point
    state = {"done": False}
    target_pk = math.sqrt(8.0) / 20.0 * math.sqrt(2)      # 0.2 V pk for 1 W at x20
    amps, args_amps = [], []

    def measure(dev, f, args, rng):
        args_amps.append(args.amplitude)
        out = orig(dev, f, args, rng)
        if not state["done"] and args.amplitude > 0.15:   # the 1 W target (quarter: 0.05)
            state["done"] = True
            w.set_limits(max_power=0.5)
        return out

    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point", measure)
    orig_set = amp_tab.bode_hs3.Simulated.set_amplitude

    def set_amplitude(self, a):
        amps.append(a)
        return orig_set(self, a)

    monkeypatch.setattr(amp_tab.bode_hs3.Simulated, "set_amplitude", set_amplitude)
    steps, statuses = [], []
    w.step.connect(steps.append)
    w.status.connect(statuses.append)
    w.run()
    assert state["done"]
    labels = [r["label"] for r in steps]
    assert "500 mW" in labels, labels
    hit = next(r for r in steps if r["label"] == "500 mW")
    assert max(hit["power"]) == pytest.approx(0.5, rel=1e-3)
    assert max(amps) <= target_pk + 5e-4             # the 1 W drive, never beyond
    assert all(max(r["power"]) <= 0.5 * 1.05 for r in steps)
    assert statuses[-1] in ("Done", "Stopped") or "limit" in statuses[-1]


def test_amp7_2_target_point_kept_when_limit_raised_during_quarter_step(monkeypatch):
    """Max. output power raised while the quarter-level step is measured: the planned
    1 W point must follow the new target instead of staying on the stale vin1."""
    import amp_tab
    cfg = _gain_cfg(level_rms=0.01, at_1w=True, max_power=0.25)
    w = amp_tab.GainWorker(cfg)
    monkeypatch.setattr(amp_tab, "wait", lambda *a, **k: None)
    orig = amp_tab.bode_hs3.measure_point
    state = {"done": False}

    def measure(dev, f, args, rng):
        out = orig(dev, f, args, rng)
        if not state["done"] and 0.02 < args.amplitude < 0.03:   # the quarter step
            state["done"] = True
            w.set_limits(max_power=15.0)
        return out

    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point", measure)
    steps = []
    w.step.connect(steps.append)
    w.run()
    assert state["done"]
    labels = [r["label"] for r in steps]
    assert "1 W" in labels, labels
    hit = next(r for r in steps if r["label"] == "1 W")
    assert max(hit["power"]) == pytest.approx(1.0, rel=1e-3)


# --------------------------------------------------------------------------- #
# AMP7-3
# --------------------------------------------------------------------------- #
def test_amp7_3_gain_reclamps_with_fresh_gain_at_lower_level(monkeypatch):
    """The clamp to a lowered Max. output power used the previous gain (lower drive has
    a higher gain here): the re-measured point stayed above the limit (44 % over). The
    fresh gain must re-clamp and re-measure until the point is within the limit."""
    import amp_tab
    cfg = _gain_cfg(level_rms=0.1, at_1w=False, max_power=15.0)
    w = amp_tab.GainWorker(cfg)
    monkeypatch.setattr(amp_tab, "wait", lambda *a, **k: None)
    state = {"triggered": False}

    def measure(dev, f, args, rng):
        pk = args.amplitude
        G = 28.8 if 0.06 < pk < 0.08 else 20.0         # +44 % at the clamped drive
        if not state["triggered"] and abs(pk - 0.1 * math.sqrt(2)) < 1e-6:
            state["triggered"] = True
            w.set_limits(max_power=0.1)
        db = 20.0 * math.log10(G)
        return dict(gain_db=db, gain2_db=db, phase_deg=0.0, phase2_deg=0.0,
                    clip_ch1=False, clip_ch2=False, freq_hz=f)

    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point", measure)
    steps, statuses = [], []
    w.step.connect(steps.append)
    w.status.connect(statuses.append)
    w.run()
    assert state["triggered"]
    assert steps, "no result emitted"
    assert max(max(r["power"]) for r in steps) <= 0.1 * 1.05 + 1e-9
    assert max(max(r["power"]) for r in steps) <= 0.1 * 1.001
    assert any("above the limit" in s for s in statuses)


# --------------------------------------------------------------------------- #
# AMP7-4
# --------------------------------------------------------------------------- #
def test_amp7_4_distortion_setup_polls_pending_during_autorange():
    """A lowered generator limit changed during auto range reaches the generator at once:
    the setup restarts with it and no later configure uses the old amplitude."""
    from diana import runner as R
    sc = _quick(device=dict(G=2.0), seed=1)
    run = R.Runner(sc)
    s0 = R.AnaSettings(gen_amp=1.0, gen_freq=1000.0, K=5, N=4096, auto_range=True)
    s1 = replace(s0, gen_amp=0.05)
    pending = {"s": None}

    def take():
        s = pending["s"]
        pending["s"] = None
        return s

    run.get_pending = take
    orig = sc.configure
    n = {"i": 0}

    def configure(hw):
        out = orig(hw)
        n["i"] += 1
        if n["i"] == 1:
            pending["s"] = s1
        return out

    sc.configure = configure
    run.begin(s0)
    assert sc.log[0].gen_amp == pytest.approx(1.0)
    assert len(sc.log) > 1
    assert all(c.gen_amp <= 0.05 + 1e-9 for c in sc.log[1:]), [c.gen_amp for c in sc.log]
    assert run.s.gen_amp == pytest.approx(0.05)
    assert run.hw.gen_amp == pytest.approx(0.05)


def test_amp7_4_distortion_setup_polls_pending_during_gain_steps():
    """A limit lowered after a device-gain step configure restarts the setup; the
    remaining gain steps and the restore use the new amplitude, never the old one."""
    from diana import runner as R
    sc = _quick(device=dict(G=2.0), seed=1)
    run = R.Runner(sc)
    s0 = R.AnaSettings(reference=True, channel=1, K=4, N=4096, gen_freq=1000.0,
                       gen_amp=1.0, auto_range=False)
    s1 = replace(s0, gen_amp=0.05)
    pending = {"s": None}

    def take():
        s = pending["s"]
        pending["s"] = None
        return s

    run.get_pending = take
    orig = sc.configure
    n = {"i": 0}

    def configure(hw):
        out = orig(hw)
        n["i"] += 1
        if n["i"] == 2:                                # the first gain step
            pending["s"] = s1
        return out

    sc.configure = configure
    run.begin(s0)
    assert sc.log[0].gen_amp == pytest.approx(1.0)
    assert sc.log[1].gen_amp == pytest.approx(0.25)
    assert all(c.gen_amp <= 0.05 + 1e-9 for c in sc.log[2:]), [c.gen_amp for c in sc.log]
    assert run.gains is not None and run.s.gen_amp == pytest.approx(0.05)


def test_amp7_4_distortion_setup_polls_pending_after_a_capture():
    """Settings changed while a capture is in flight (_grab) are taken right after it."""
    from diana import runner as R
    sc = _quick(device=dict(G=2.0), seed=1)
    run = R.Runner(sc)
    s0 = R.AnaSettings(reference=True, channel=1, K=3, N=4096, gen_freq=1000.0,
                       gen_amp=0.5, auto_range=False)
    s1 = replace(s0, gen_amp=0.05)
    pending = {"s": None}

    def take():
        s = pending["s"]
        pending["s"] = None
        return s

    run.get_pending = take
    orig_fetch = sc.fetch
    state = {"done": False}

    def fetch(stop_flag=lambda: False):
        fr = orig_fetch(stop_flag)
        if not state["done"]:
            state["done"] = True
            pending["s"] = s1
        return fr

    sc.fetch = fetch
    run.begin(s0)
    assert state["done"]
    assert sc.log[1].gen_amp == pytest.approx(0.125)   # step configured before the change
    assert all(c.gen_amp <= 0.05 + 1e-9 for c in sc.log[2:]), [c.gen_amp for c in sc.log]
    assert run.s.gen_amp == pytest.approx(0.05)


def test_amp7_4_worker_wires_pending_settings_into_setup(monkeypatch):
    """DianaWorker.set_settings during setup is polled by the Runner (not left until the
    capture loop): every configure after the change uses the new amplitude."""
    from diana import distortion_tab as dt
    from diana import runner as R
    made = []
    holder = {}

    class Rec(_quick_cls()):
        def configure(self, s):
            out = super().configure(s)
            holder["n"] = holder.get("n", 0) + 1
            if holder["n"] == 1:
                holder["worker"].set_settings(replace(s0, gen_amp=0.05))
            return out

    monkeypatch.setattr(dt, "FakeScope",
                        lambda device=None, **kw: made.append(Rec(device=device, seed=1))
                        or made[-1])
    s0 = R.AnaSettings(gen_amp=1.0, gen_freq=1000.0, K=3, N=4096, captures=2)
    worker = dt.DianaWorker(s0, True)
    holder["worker"] = worker
    updates, fails, statuses = [], [], []
    worker.update.connect(updates.append)
    worker.failed.connect(fails.append)
    worker.status.connect(statuses.append)
    worker.run()
    assert not fails, fails
    log = made[0].log
    assert log[0].gen_amp == pytest.approx(1.0)
    assert all(c.gen_amp <= 0.05 + 1e-9 for c in log[1:]), [c.gen_amp for c in log]
    assert updates and updates[-1]["settings"].gen_amp == pytest.approx(0.05)


# --------------------------------------------------------------------------- #
# AMP7-5
# --------------------------------------------------------------------------- #
def test_amp7_5_stop_during_opening_does_not_turn_the_generator_on(monkeypatch):
    from diana import distortion_tab as dt
    from diana import runner as R
    made = []
    holder = {}

    class Rec(_quick_cls()):
        def open(self):
            holder["worker"].stop()                    # Stop all while opening
            return super().open()

    monkeypatch.setattr(dt, "FakeScope",
                        lambda device=None, **kw: made.append(Rec(device=device, seed=1))
                        or made[-1])
    s = R.AnaSettings(gen_amp=1.0, gen_freq=1000.0, K=3, N=4096)
    worker = dt.DianaWorker(s, True)
    holder["worker"] = worker
    statuses, fails = [], []
    worker.status.connect(statuses.append)
    worker.failed.connect(fails.append)
    worker.run()
    assert not fails
    assert "Stopped" in statuses
    assert made[0].log == [], "the generator was configured after Stop while opening"


def test_amp7_5_runner_begin_checks_stop_before_first_configure():
    from diana import runner as R
    sc = _quick(seed=1)
    run = R.Runner(sc)
    run.stop_flag = lambda: True
    with pytest.raises(R.Aborted):
        run.begin(R.AnaSettings(K=3, N=4096, gen_amp=1.0))
    assert sc.log == []


# --------------------------------------------------------------------------- #
# AMP7-6
# --------------------------------------------------------------------------- #
def test_amp7_6_settings_changed_while_running_then_stop_marks_previous_run(app):
    from diana import distortion_tab as dt
    from diana import runner as R
    tab = dt.DistortionTab()
    try:
        class FakeWorker:
            def __init__(self):
                self.pending = None

            def set_settings(self, s):
                self.pending = s

        fw = FakeWorker()
        tab.worker = fw
        tab.latest = {"settings": R.AnaSettings(channel=0)}
        tab.is_running = lambda: True                  # the running branch of _settings_changed
        tab.channel.setCurrentIndex(1)
        app.processEvents()
        assert fw.pending is not None and fw.pending.channel == 1
        assert tab._stale is False and tab.details.text() == " "
        tab.is_running = lambda: False
        tab._on_finished()                             # Stop before a new result came in
        assert tab.details.text().startswith("previous run: CH1")
        assert tab.tiles["thd"][0].text() == "–"
        assert tab._stale is True
    finally:
        tab.worker = None
        tab.timer.stop()
        tab.deleteLater()


# --------------------------------------------------------------------------- #
# AMP7-7
# --------------------------------------------------------------------------- #
def test_amp7_7_sequence_records_failed_start_exception(app, tmp_path):
    import sequence_tab as st
    from PySide6.QtWidgets import QCheckBox, QLabel

    class RaisingTab:
        def __init__(self):
            self.simulate = QCheckBox()
            self.at_1w = QCheckBox()
            self.status = QLabel("Ready")

        def is_running(self):
            return False

        def start(self):
            raise RuntimeError("start exploded")

    class NeverTab:
        def __init__(self):
            self.status = QLabel("Ready")

        def is_running(self):
            return False

        def start(self):
            pass

    class Tabs:
        def setCurrentWidget(self, w):
            pass

    class SB:
        def showMessage(self, *a):
            pass

    amp = RaisingTab()
    main = SimpleNamespace(amp=amp, bode=NeverTab(), tabs=Tabs(), statusBar=lambda: SB())
    s = st.SequenceTab(main)
    s._sim = True
    s._test_power = 1.0
    s._active = True
    s._stopping = False
    s._group = "stereo"
    s._queue = [st.STEPS[0], st.STEPS[1]]
    s._i = 0
    s._records = []
    s._restore = []
    s._stamp = datetime.datetime.now()
    s.folder = str(tmp_path)
    s._write_report = lambda: None
    try:
        s._next()
        assert [r["state"] for r in s._records] == ["failed"]
        assert "start exploded" in s._records[0]["status"]
        assert not s._active and s._restore == []
        assert not amp.simulate.isChecked() and not amp.at_1w.isChecked()
        assert s.status.text().startswith("Stopped")
    finally:
        s._poll.stop()
        s.deleteLater()


def test_amp7_7_sequence_records_failed_start_sweep_exception(app, tmp_path):
    import sequence_tab as st
    from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QLabel

    class RaisingBode:
        def __init__(self):
            self.simulate = QCheckBox()
            self.mode = QComboBox()
            self.mode.addItems(["Transfer", "Stereo"])
            self.amplitude = QDoubleSpinBox()
            self.amplitude.setRange(0.01, 12.0)
            self.amplitude.setValue(1.0)
            self.status = QLabel("Ready")

        def is_running(self):
            return False

        def start_sweep(self):
            raise RuntimeError("sweep start exploded")

    class NeverTab:
        def __init__(self):
            self.status = QLabel("Ready")

        def is_running(self):
            return False

    class Tabs:
        def setCurrentWidget(self, w):
            pass

    class SB:
        def showMessage(self, *a):
            pass

    main = SimpleNamespace(amp=NeverTab(), bode=RaisingBode(), tabs=Tabs(),
                           statusBar=lambda: SB())
    s = st.SequenceTab(main)
    s._sim = True
    s._test_power = 1.0
    s._gain = None
    s._active = True
    s._stopping = False
    s._group = "stereo"
    s._queue = [st.STEPS[1]]
    s._i = 0
    s._records = []
    s._restore = []
    s._stamp = datetime.datetime.now()
    s.folder = str(tmp_path)
    s._write_report = lambda: None
    try:
        s._next()
        assert [r["state"] for r in s._records] == ["failed"]
        assert "sweep start exploded" in s._records[0]["status"]
        assert not s._active and s._restore == []
        assert s.status.text().startswith("Stopped")
    finally:
        s._poll.stop()
        s.deleteLater()


# --------------------------------------------------------------------------- #
# AMP7-8
# --------------------------------------------------------------------------- #
def test_amp7_8_non_finite_distortion_band_rejected():
    from diana import distortion_tab as dt
    for text in ("1e999", "1e999k", "1e309"):
        with pytest.raises(ValueError):
            dt.parse_freq(text)
    assert dt.parse_freq("1k") == pytest.approx(1000.0)

    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    tab = dt.DistortionTab()
    try:
        tab.band.setText("1e999")
        with pytest.raises(ValueError, match="band"):
            tab.read_settings()
        tab.band.setText("0")
        with pytest.raises(ValueError, match="band"):
            tab.read_settings()
        tab.band.setText("20k")
        assert tab.read_settings().band == pytest.approx(20000.0)
        tab.band.setText("")
        assert tab.read_settings().band is None
    finally:
        tab.timer.stop()
        tab.deleteLater()


def test_amp7_8_engine_ignores_a_non_finite_band():
    from diana import engine as E
    fs, N = 48828.125, 4096
    w = 2 * math.pi * 101 * 1.0 / fs
    t = __import__("numpy").arange(N)
    import numpy as np
    x = np.cos(w * t) + 1e-3 * np.cos(2 * w * t)
    for band in (float("inf"), float("nan")):
        cap = E.analyse(x, w=w, K=3, fs=fs, band=band)
        assert cap.thdn_band is None
        cap2 = E.analyse_coherent(np.cos(2 * np.pi * 100 * t / N), 100, K=3, fs=fs, band=band)
        assert cap2.thdn_band is None
    # a huge finite band is clamped to Nyquist instead of overflowing the product
    assert E.analyse(x, w=w, K=3, fs=fs, band=1e308).thdn_band is not None
    cap2 = E.analyse_coherent(np.cos(2 * np.pi * 100 * t / N), 100, K=3, fs=fs, band=1e308)
    assert cap2.thdn_band is not None


# --------------------------------------------------------------------------- #
# AMP7-9
# --------------------------------------------------------------------------- #
def test_amp7_9_sequence_caps_test_power_when_max_power_lowered(app):
    import sequence_tab as st
    from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox
    seq = st.SequenceTab(SimpleNamespace(statusBar=lambda: SimpleNamespace(
        showMessage=lambda *a: None)))
    setup = _SeqSetup(15.0)
    try:
        seq.setup = setup
        seq.update_from_setup()
        seq._test_power = 1.0
        seq._gain = 20.0
        setup.maxp = 0.4
        seq.update_from_setup()                 # what the main window does while active
        assert seq._test_power == pytest.approx(0.4)
        assert seq.power.maximum() == pytest.approx(0.4)

        class FakeBode:
            def __init__(self):
                self.simulate = QCheckBox()
                self.mode = QComboBox()
                self.mode.addItems(["Transfer", "Stereo"])
                self.amplitude = QDoubleSpinBox()
                self.amplitude.setDecimals(5)
                self.amplitude.setRange(0.01, 12.0)
                self.amplitude.setValue(1.0)

        b = FakeBode()
        seq._sim = True
        seq._configure("bode", b)
        expect = math.sqrt(2 * 0.4 * 8.0) / 20.0
        assert b.amplitude.value() == pytest.approx(expect, abs=1e-4)
        seq._restore_settings()

        seq._records = []
        seq._sim = True
        seq._stamp = datetime.datetime.now()
        html = seq._report_html()
        assert "test power 0.4 W" in html
    finally:
        seq.deleteLater()


# --------------------------------------------------------------------------- #
# AMP7-10
# --------------------------------------------------------------------------- #
def test_amp7_10_sequence_skips_report_content_for_tabs_without_a_result(app, tmp_path):
    import sequence_tab as st
    from PySide6.QtWidgets import QLabel, QWidget
    seq = st.SequenceTab(SimpleNamespace(statusBar=lambda: SimpleNamespace(
        showMessage=lambda *a: None)))
    seq.folder = str(tmp_path)
    try:
        class OldSummary(QWidget):
            def __init__(self):
                super().__init__()
                self.summary = QLabel("old summary from a previous run")
                self.summary.setParent(self)

        # THD vs power (points list, empty: no result)
        tab = OldSummary()
        tab.points = []
        step = st.STEPS[3]
        seq._record(step, "done", "Done", 1.0, tab)
        rec = seq._records[-1]
        assert rec["html"] == "" and rec["image"] is None and rec["csv"] is None
        assert list(tmp_path.iterdir()) == []
        tab.deleteLater()

        # crosstalk (data dict of lists, all empty)
        tab = OldSummary()
        tab.data = {0: [], 1: [], 2: []}
        seq._record(st.STEPS[8], "done", "Done", 1.0, tab)
        rec = seq._records[-1]
        assert rec["html"] == "" and rec["image"] is None and rec["csv"] is None
        assert list(tmp_path.iterdir()) == []
        tab.deleteLater()

        # output impedance (data dict of lists)
        tab = OldSummary()
        tab.data = {0: [], 1: []}
        seq._record(st.STEPS[10], "done", "Done", 1.0, tab)
        assert seq._records[-1]["html"] == "" and seq._records[-1]["image"] is None
        assert list(tmp_path.iterdir()) == []
        tab.deleteLater()

        # still-reported result when the container has a point
        tab = OldSummary()
        tab.points = [{"freq": 1000.0}]
        seq._record(st.STEPS[3], "done", "Done", 1.0, tab)
        rec = seq._records[-1]
        assert rec["html"] and rec["image"]
        assert (tmp_path / rec["image"]).is_file()
        tab.deleteLater()

        # Bode keeps its sweep points in results (list) - already handled
        tab = OldSummary()
        tab.results = []
        seq._record(st.STEPS[1], "done", "Done", 1.0, tab)
        assert seq._records[-1]["html"] == "" and seq._records[-1]["image"] is None
        tab.deleteLater()
    finally:
        seq.deleteLater()
