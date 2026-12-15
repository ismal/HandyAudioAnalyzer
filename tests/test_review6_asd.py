"""Fixes from the sixth review: amplifier gain test follows lowered limits (LIM6-6),
Distortion reference-mode gain steps don't raise the generator on Stop/error (XS6-1),
sequence stops on a step that fails to start (XS6-2), keeps the gain of a 'check' gain
step (XS6-3), Distortion display follows setting and Amplifier setup changes (XS6-4), and
the report omits an empty gain result (XS6-5).

Simulation, fake workers/devices and stubs only: the HS3 is never opened.
"""
import os
import sys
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


def pump(app, seconds, until):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return False


def wait_tab(app, tab, seconds=60):
    assert pump(app, seconds, lambda: not tab.is_running())
    pump(app, 0.2, lambda: False)


# --------------------------------------------------------------------------- LIM6-6
def _gain_cfg(**kw):
    cfg = SimpleNamespace(freq=1000.0, level_rms=0.01, at_1w=False, load=8.0,
                          max_power=15.0, gen_limit=12.0, mains=50.0, simulate=True,
                          sim_gain=20.0, f_act=1000.0, resolution=16)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_lim6_6_gain_worker_adopts_lowered_gen_limit(monkeypatch):
    """A generator limit lowered mid-test stops the input ramp at the limit (the old code
    applied 0.226 / 0.5 V pk under a 0.05 V pk limit)."""
    import amp_tab
    cfg = _gain_cfg(level_rms=0.5, at_1w=False)
    w = amp_tab.GainWorker(cfg)
    amps, args_amps = [], []
    orig_measure = amp_tab.bode_hs3.measure_point

    def measure(dev, f, args, rng):
        args_amps.append(args.amplitude)
        out = orig_measure(dev, f, args, rng)
        if len(args_amps) == 1:
            w.set_limits(gen_limit=0.05, max_power=15.0)
        return out

    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point", measure)
    orig_set = amp_tab.bode_hs3.Simulated.set_amplitude

    def set_amplitude(self, a):
        amps.append(a)
        return orig_set(self, a)

    monkeypatch.setattr(amp_tab.bode_hs3.Simulated, "set_amplitude", set_amplitude)
    orig_start = amp_tab.bode_hs3.Simulated.start_generator

    def start_generator(self, f, a):
        amps.append(a)
        return orig_start(self, f, a)

    monkeypatch.setattr(amp_tab.bode_hs3.Simulated, "start_generator", start_generator)
    statuses, steps = [], []
    w.status.connect(statuses.append)
    w.step.connect(steps.append)
    w.run()                                    # in this thread, like the other worker tests

    assert amps and max(amps) <= 0.05 + 1e-9
    assert all(a <= 0.05 + 1e-9 for a in args_amps)
    assert steps and all(max(r["power"]) <= 15.0 * 1.05 for r in steps)
    assert any("generator limit" in s for s in statuses), statuses


def test_lim6_6_gain_worker_adopts_lowered_max_power(monkeypatch):
    """Max. output power lowered mid-test: the 1 W point is not driven; the drive is cut
    to the lowered power limit and no result exceeds it."""
    import amp_tab
    cfg = _gain_cfg(level_rms=0.01, at_1w=True)
    w = amp_tab.GainWorker(cfg)
    amps, args_amps = [], []
    orig_measure = amp_tab.bode_hs3.measure_point

    def measure(dev, f, args, rng):
        args_amps.append(args.amplitude)
        out = orig_measure(dev, f, args, rng)
        if len(args_amps) == 2:                # the ¼-level point
            w.set_limits(gen_limit=12.0, max_power=0.05)
        return out

    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point", measure)
    orig_set = amp_tab.bode_hs3.Simulated.set_amplitude

    def set_amplitude(self, a):
        amps.append(a)
        return orig_set(self, a)

    monkeypatch.setattr(amp_tab.bode_hs3.Simulated, "set_amplitude", set_amplitude)
    orig_start = amp_tab.bode_hs3.Simulated.start_generator

    def start_generator(self, f, a):
        amps.append(a)
        return orig_start(self, f, a)

    monkeypatch.setattr(amp_tab.bode_hs3.Simulated, "start_generator", start_generator)
    steps, statuses = [], []
    w.step.connect(steps.append)
    w.status.connect(statuses.append)
    w.run()

    assert max(amps) < 0.06                    # never the ~0.2 V pk of a 1 W point
    assert all(a < 0.06 for a in args_amps)
    assert steps and max(max(r["power"]) for r in steps) <= 0.05 * 1.05
    assert "Done" in statuses or any("limit" in s for s in statuses), statuses


def test_lim6_6_amp_tab_pushes_limits_and_keeps_fields_editable(app):
    import amp_tab
    tab = amp_tab.AmpTab()
    calls = []

    class FakeWorker:
        def set_limits(self, gen_limit, max_power):
            calls.append((gen_limit, max_power))

    tab.worker = FakeWorker()
    tab._set_running(True)
    try:
        assert tab.gen_limit.isEnabled() and tab.max_power.isEnabled()
        tab.gen_limit.setValue(0.05)
        tab.max_power.setValue(0.05)
        assert calls[-1][0] == pytest.approx(0.05)
        assert calls[-1][1] == pytest.approx(0.05)
        assert any(c[0] == pytest.approx(0.05) and c[1] == pytest.approx(15.0) for c in calls)
    finally:
        tab.worker = None
        tab.deleteLater()


# --------------------------------------------------------------------------- XS6-1
class _RecScope:
    """FakeScope recording every configure() call."""

    @staticmethod
    def make(**kw):
        from diana.scope import FakeScope

        class Rec(FakeScope):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.cfgs = []

            def configure(self, s):
                self.cfgs.append(s)
                return super().configure(s)

        return Rec(**kw)


@pytest.mark.parametrize("how", ["stop", "error"])
def test_xs6_1_gain_steps_do_not_restore_full_level_on_stop_or_error(how):
    """Stop / error during the reference-mode gain steps must not configure the full
    measurement amplitude again before scope.close() ramps the ¼-level tone down."""
    from diana import runner as R
    sc = _RecScope.make(device=dict(G=2.0), seed=1)
    run = R.Runner(sc)
    if how == "stop":
        # Stop pressed during the setup (not before it: begin() aborts before its first
        # configure, review AMP7-5), so the first configure still runs at full amplitude
        stop = {"on": False}
        run.stop_flag = lambda: stop["on"]
        orig_cfg = sc.configure

        def configure(s):
            stop["on"] = True
            return orig_cfg(s)
        sc.configure = configure

        def fetch(stop_flag=lambda: False):
            return None
    else:
        def fetch(stop_flag=lambda: False):
            raise RuntimeError("driver failed")
    sc.fetch = fetch
    with pytest.raises(R.Aborted if how == "stop" else RuntimeError):
        run.begin(R.AnaSettings(reference=True, channel=1, K=5, N=4096, gen_amp=1.0,
                                gen_freq=1000.0, auto_range=False))
    assert sc.cfgs[0].gen_on and sc.cfgs[0].gen_amp == pytest.approx(1.0)
    after = sc.cfgs[1:]                        # the step config(s) and the finally restore
    assert after, "measure_gains did not configure a gain step"
    assert not any(c.gen_on and c.gen_amp > 0.25 + 1e-9 for c in after), \
        "full measurement amplitude restored on the way out"
    assert after[-1].gen_on is False


@pytest.mark.parametrize("how", ["stop", "error"])
def test_xs6_1_autorange_does_not_restore_level_on_stop_or_error(how):
    from diana import runner as R
    sc = _RecScope.make(device=dict(G=2.0), seed=1)
    run = R.Runner(sc)
    if how == "stop":
        # Stop pressed during the setup (review AMP7-5); the first configure still runs
        stop = {"on": False}
        run.stop_flag = lambda: stop["on"]
        orig_cfg = sc.configure

        def configure(s):
            stop["on"] = True
            return orig_cfg(s)
        sc.configure = configure

        def fetch(stop_flag=lambda: False):
            return None
    else:
        def fetch(stop_flag=lambda: False):
            raise RuntimeError("driver failed")
    sc.fetch = fetch
    with pytest.raises(R.Aborted if how == "stop" else RuntimeError):
        run.begin(R.AnaSettings(reference=False, K=5, N=4096, gen_amp=1.0,
                                gen_freq=1000.0, auto_range=True))
    after = sc.cfgs[1:]                        # the short auto-range record + restore
    assert len(after) >= 2
    assert after[-1].gen_on is False


# --------------------------------------------------------------------------- XS6-2
class _FakeTabs:
    def __init__(self):
        self.current = None

    def setCurrentWidget(self, w):
        self.current = w


class _FakeSB:
    def showMessage(self, *a):
        pass


class _StartFailTab:
    """A tab whose start() returns without running (invalid settings / busy guard)."""

    def __init__(self, status="Invalid settings"):
        from PySide6.QtWidgets import QCheckBox, QLabel
        self.simulate = QCheckBox()
        self.at_1w = QCheckBox()
        self.status = QLabel("Ready")
        self._status = status
        self.started = 0

    def is_running(self):
        return False

    def start(self):
        self.started += 1
        self.status.setText(self._status)


class _NeverTab:
    def __init__(self):
        from PySide6.QtWidgets import QLabel
        self.status = QLabel("Ready")
        self.started = 0

    def is_running(self):
        return False

    def start(self):
        self.started += 1


def _seq(main):
    import sequence_tab
    main.tabs = _FakeTabs()
    main.statusBar = lambda: _FakeSB()
    s = sequence_tab.SequenceTab(main)
    s._write_report = lambda: None
    s._sim = True
    s._test_power = 1.0
    s._active = True
    s._stopping = False
    s._group = "stereo"
    s._queue = [sequence_tab.STEPS[0], sequence_tab.STEPS[1]]
    s._i = 0
    s._records = []
    s._restore = []
    return s


def test_xs6_2_sequence_stops_when_a_step_fails_to_start(app):
    amp, bode = _StartFailTab(), _NeverTab()
    s = _seq(SimpleNamespace(amp=amp, bode=bode))
    try:
        s._next()
        assert amp.started == 1 and bode.started == 0
        assert [r["state"] for r in s._records] == ["failed"]
        assert not s._active and s._restore == []
        assert s.status.text().startswith("Stopped")
        assert not amp.at_1w.isChecked() and not amp.simulate.isChecked()  # restored
    finally:
        s._poll.stop()
        s.deleteLater()


def test_xs6_2_sequence_stops_and_restores_on_configure_exception(app):
    amp, bode = _StartFailTab(), _NeverTab()
    s = _seq(SimpleNamespace(amp=amp, bode=bode))

    def bad_configure(key, tab):
        s._set(tab.simulate, True)             # partial step settings
        raise RuntimeError("bad step setting")

    s._configure = bad_configure
    try:
        s._next()
        assert amp.started == 0 and bode.started == 0
        assert [r["state"] for r in s._records] == ["failed"]
        assert not s._active and s._restore == []
        assert not amp.simulate.isChecked()    # partial settings put back
        assert s.status.text().startswith("Stopped")
    finally:
        s._poll.stop()
        s.deleteLater()


# --------------------------------------------------------------------------- XS6-3
def _amp_result():
    return dict(label="small signal", vin=0.01, gain=[20.0, 19.0], gain_db=[26.0, 25.6],
                phase=[0.0, 0.0], vout=[0.2, 0.19], power=[0.005, 0.0045],
                clip=[False, False], freq=1000.0, load=8.0)


def test_xs6_3_gain_recorded_when_gain_step_is_check(app, tmp_path):
    import amp_tab
    import sequence_tab
    amp = amp_tab.AmpTab()
    amp.results = [_amp_result()]
    amp._fill_table()
    amp.status.setText("Not measured at 1 W: needs 4 V pk from the generator, above the "
                       "limit of 0.2 V pk.")
    s = _seq(SimpleNamespace(amp=amp, bode=_NeverTab()))
    s._queue = [sequence_tab.STEPS[0]]
    s._active = False
    s._folder = s.folder = str(tmp_path)
    s._t_step = time.monotonic()
    try:
        s._poll_step()
        assert s._records[-1]["state"] == "check"
        assert s._gain == pytest.approx(20.0)

        # a stopped gain step does not hand its gain to the Bode step
        s._gain = None
        s._stopping = True
        s._i = 0
        amp.status.setText("Stopped")
        s._poll_step()
        assert s._gain is None
        s._stopping = False
    finally:
        s._poll.stop()
        s.deleteLater()
        amp.deleteLater()


# --------------------------------------------------------------------------- XS6-4
class _DistSetup:
    def __init__(self, load=8.0, maxp=15.0, maxthd=10.0):
        self.load, self.maxp, self.maxthd = load, maxp, maxthd

    def load_ohm(self):
        return self.load

    def max_power_w(self):
        return self.maxp

    def max_thd_pct(self):
        return self.maxthd

    def gen_limit_vpk(self):
        return 12.0

    def power(self, vrms):
        return vrms * vrms / self.load

    def power_text(self, vrms):
        return f"{self.power(vrms):.3g} W into {self.load:g} Ω"


def _dist_tab(app):
    from diana import distortion_tab as dt
    tab = dt.DistortionTab()
    setup = _DistSetup()
    tab.setup = setup
    tab.simulate.setChecked(True)
    tab.N.setCurrentText("4096")
    tab.K.setValue(3)
    tab.captures.setValue(4)
    return tab, setup


def _run_dist(app, tab):
    tab.start()
    wait_tab(app, tab)
    assert tab.latest is not None


def test_xs6_4_distortion_updates_power_and_limit_hints_from_setup(app):
    tab, setup = _dist_tab(app)
    try:
        _run_dist(app, tab)
        assert "into 8 Ω" in tab.tiles["f0"][1].text()
        fund = tab.latest["fund_vrms"]
        setup.load = 4.0
        setup.maxp = 1e-3
        tab.update_from_setup()                # Amplifier tab changed while stopped
        sub = tab.tiles["f0"][1].text()
        assert "into 4 Ω" in sub
        assert f"{setup.power(fund):.3g} W" in sub
        assert "above the power limit" in tab.hints.text()

        r = dict(tab.latest)
        r["thd"], r["thd_is_limit"], r["n"] = 0.05, False, 4
        tab._on_update(r)
        tab._redraw()
        setup.maxp, setup.maxthd = 15.0, 1.0
        tab.update_from_setup()
        assert "THD above the limit" in tab.hints.text()
        assert "above the power limit" not in tab.hints.text()
    finally:
        tab.shutdown()
        tab.timer.stop()
        tab.deleteLater()


def test_xs6_4_distortion_clears_stale_display_for_any_result_setting(app):
    tab, setup = _dist_tab(app)
    try:
        _run_dist(app, tab)
        r = tab.latest
        orig = dict(freq=tab.freq.text(), amp=tab.amp.value(), K=tab.K.value(),
                    N=tab.N.currentText(), band=tab.band.text(), res=tab.res.currentIndex(),
                    rng=tab.range.currentIndex(), gen_on=tab.gen_on.isChecked(),
                    coh=tab.coherent.isChecked(), mg=tab.measure_gains.isChecked(),
                    pol=tab.polarity.currentIndex())

        def restore():
            for w, v in ((tab.amp, orig["amp"]), (tab.K, orig["K"]),
                         (tab.res, orig["res"]), (tab.range, orig["rng"]),
                         (tab.polarity, orig["pol"])):
                w.blockSignals(True)
                w.setValue(v) if hasattr(w, "setValue") else w.setCurrentIndex(v)
                w.blockSignals(False)
            tab.N.blockSignals(True)
            tab.N.setCurrentText(orig["N"])
            tab.N.blockSignals(False)
            for w, v in ((tab.gen_on, orig["gen_on"]), (tab.coherent, orig["coh"]),
                         (tab.measure_gains, orig["mg"])):
                w.blockSignals(True)
                w.setChecked(v)
                w.blockSignals(False)
            tab.freq.setText(orig["freq"])
            tab.band.setText(orig["band"])
            tab._on_update(r)
            tab._redraw()

        changes = [
            lambda: (tab.freq.setText("2k"), tab.freq.editingFinished.emit()),
            lambda: tab.amp.setValue(0.5),
            lambda: tab.K.setValue(5),
            lambda: tab.N.setCurrentText("8192"),
            lambda: (tab.band.setText("20k"), tab.band.editingFinished.emit()),
            lambda: tab.res.setCurrentIndex(1),
            lambda: tab.range.setCurrentIndex(tab.range.count() - 1),
            lambda: tab.gen_on.setChecked(False),
            lambda: tab.coherent.setChecked(False),
            lambda: tab.measure_gains.setChecked(False),
            lambda: tab.polarity.setCurrentIndex(1),
        ]
        for apply in changes:
            apply()
            app.processEvents()
            assert tab.details.text().startswith("previous run: CH1"), tab.details.text()
            assert tab.tiles["thd"][0].text() == "–"
            # an Amplifier setup update must not redraw the cleared display
            tab.update_from_setup()
            assert tab.tiles["thd"][0].text() == "–"
            setup.load += 1.0
            restore()
            assert tab.details.text().startswith("CH1"), tab.details.text()
            assert tab.tiles["thd"][0].text() != "–"
    finally:
        tab.shutdown()
        tab.timer.stop()
        tab.deleteLater()


# --------------------------------------------------------------------------- XS6-5
def test_xs6_5_failed_gain_test_with_no_results_has_no_report_content(app, tmp_path):
    import amp_tab
    import sequence_tab
    amp = amp_tab.AmpTab()
    s = _seq(SimpleNamespace(amp=amp, bode=_NeverTab()))
    s.folder = str(tmp_path)
    try:
        # failed run: results emptied by start(), table cleared too
        amp.results = []
        amp.table.setRowCount(0)
        s._record(sequence_tab.STEPS[0], "failed", "did not start", 0.0, amp)
        rec = s._records[-1]
        assert rec["html"] == "" and rec["image"] is None and rec["csv"] is None
        assert list(tmp_path.iterdir()) == []

        # a run with results still gets its table, CSV and picture
        amp.results = [_amp_result()]
        amp._fill_table()
        s._record(sequence_tab.STEPS[0], "done", "Done", 1.0, amp)
        rec = s._records[-1]
        assert rec["html"] and rec["image"] and rec["csv"]
        assert (tmp_path / rec["image"]).is_file() and (tmp_path / rec["csv"]).is_file()
    finally:
        s._poll.stop()
        s.deleteLater()
        amp.deleteLater()
