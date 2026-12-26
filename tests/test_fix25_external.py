"""Fourth external review (R26-01 … R26-10, and R25-01 … R25-12 as named in it, on f9d278d).

R25-01  a Stop while a waveform is uploaded: the generator does not start.
R25-02  the test sequence stops after a square-wave or XY step whose input clipped.
R25-04  "> x W" counts only the powers that show a THD below the level.
R25-07  the Bode step's power in the report is that of the level it ran at.
R25-08  a generator still running is switched off before anything is written to it.
R25-09  an instrument that does not open does not keep the next one on.
R25-10  a clipped swing below zero reads "≤".
R25-11  the thump plot keeps short clicks.
R25-12  the window stays when the settings folder cannot be made.
R26-01  the oscilloscope's generator follows a Stop and a lower limit that came meanwhile.
R26-02  a sequence starts no step while the question on closing is open.
R26-03  the crosstalk and the gain test's first level follow a low Max. output power.
R26-04  power bandwidth: an edge right beside 1 kHz.
R26-05  power bandwidth: no power at 1 kHz against a bound measured there.
R26-06  Bode references: points that clipped are not drawn.
R26-07  Bode references: kHz and MHz.
R26-08  square wave: an open input gives no numpy warning.
R26-09  a report folder of its own for every sequence.

"Guard" tests passed before the change too. Simulated devices only, no HS3.
"""
import datetime
import math
import os
import sys
import time
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QFileDialog, QMessageBox

from test_fix19_shell import LT, _Gen as _LogGen, _Setup, _mp, _sequence, app, until  # noqa: F401
from test_fix21_step_xy import _cfg as step_cfg, _run as step_run
from test_fix22_external import _WTab
from test_review22_shell_fft import _Gen
import amp_tab
import bode_hs3
import bode_refs
import crosstalk_tab
import freq_tab
import hs3_common
import loop_tab
import power_tab
import scope_tab
import sequence_tab as st
import settings_store
import step_analysis
import step_tab
import theme
import tiepie_gui
import xy_tab


# ------------------------------------------------------------------------------ generator
def _step_hs3(stop_in):
    """StepHS3 on a generator during whose step `stop_in` Stop is pressed."""
    asked = []

    class Gen(_LogGen):
        symmetry, frequency_mode = 0.5, 0

        def set_data(self, data):
            if stop_in == "upload":
                asked.append(1)

        def stop(self):
            super().stop()
            if stop_in == "ramp":
                asked.append(1)
    d = step_tab.StepHS3.__new__(step_tab.StepHS3)
    d.lt = SimpleNamespace(**vars(LT), FM_SAMPLERATE=1, FM_SIGNALFREQUENCY=0)
    d.gen, d.should_stop = Gen(), lambda: bool(asked)
    return d


@pytest.mark.parametrize("stop_in, start", [
    ("upload", lambda d: d.arbitrary(np.zeros(64), 1e5, 2.0)),
    ("ramp", lambda d: d.arbitrary(np.zeros(64), 1e5, 2.0)),
    ("ramp", lambda d: d.standard("Square", 1e3, 2.0))])
def test_r25_01_no_start_after_a_stop(monkeypatch, stop_in, start):
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    d = _step_hs3(stop_in)
    if stop_in == "ramp":                       # a tone is playing: it is ramped down first
        d.gen.is_running = d.gen.output_enable = True
    with pytest.raises(hs3_common.Aborted):
        start(d)
    assert not d.gen.is_running
    d = _step_hs3("")
    start(d)                                    # (guard) without a Stop it starts
    assert d.gen.is_running and d.gen.amplitude == 2.0


@pytest.mark.parametrize("what, level", [("stop", None), ("limit", 0.1), ("amplitude", 0.2),
                                         ("nothing", 5.0)])
def test_r26_01_the_generator_starts_with_the_newest_settings(app, monkeypatch, what, level):
    log = []

    class Dev(scope_tab.HwScope):
        def __init__(self):
            super().__init__()
            self.lt, self.gen = LT, _LogGen()

        def open(self):
            return {}

        def configure(self, s):                 # takes a while on the HS3
            self.s = s
            if w._settings.gen_amp == 5.0:
                if what == "stop":
                    w.stop()
                elif what == "limit":
                    w.update_settings(replace(w._settings, gen_amp=0.1, gen_limit=0.1))
                elif what == "amplitude":
                    w.update_settings(replace(w._settings, gen_amp=0.2))
            return dict(n=100, fs=1e5)

        def capture(self, abort):
            w.stop()

        def close(self):
            log.extend(self.gen.log)
            return True
    monkeypatch.setattr(scope_tab, "HwScope", Dev)
    w = scope_tab.ScopeWorker(scope_tab.ScopeSettings(gen_on=True, gen_amp=5.0, gen_limit=12.0))
    w.run()
    assert max((q[2] for q in log), default=0) == (level or 0)
    assert ("start" in [q[0] for q in log]) == (level is not None)


def test_r26_01_a_stop_during_the_generators_own_settings():
    d = scope_tab.HwScope()
    d.lt, d.gen = LT, _LogGen()
    d.stop_requested = lambda: d.gen.amplitude > 0
    s = scope_tab.ScopeSettings(gen_on=True, gen_amp=5.0, gen_limit=12.0)
    assert d.set_generator(s) == dict(on=False)
    assert d.unfinished and not d.gen.is_running and not d.gen.output_enable


class _Scp:
    """An oscilloscope of which nothing but the settings written is of interest."""
    ranges = [8.0]
    is_running = False

    def __init__(self):
        self.trigger = SimpleNamespace(timeout=0)
        self.channels = [SimpleNamespace(ranges=[0.2, 8.0, 80.0], range=8.0,
                                         trigger=SimpleNamespace(enabled=True))
                         for _ in range(2)]


@pytest.mark.parametrize("which", ["bode_hs3", "diana"])
@pytest.mark.parametrize("ok", [False, True])
def test_r25_08_a_running_generator_goes_off_first(monkeypatch, which, ok):
    """Opening it for a measurement without a test signal wrote waveform and offset first."""
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    monkeypatch.setattr(hs3_common, "_stuck", set())
    wrote = []

    class Gen(_Gen):
        def __setattr__(self, name, value):
            if name in ("signal_type",):
                wrote.append((name, bool(self.is_running and self.output_enable)))
            super().__setattr__(name, value)
    gen = Gen()
    gen.ok = ok
    gen.is_running = True
    item = SimpleNamespace(serial_number=5, name="HS3", can_open=lambda kind: True,
                           open_oscilloscope=_Scp, open_generator=lambda: gen)

    class List(list):
        update = staticmethod(lambda: None)
        remove_device = staticmethod(lambda serial: None)
    lt = SimpleNamespace(device_list=List([item]), DEVICETYPE_GENERATOR=4,
                         DEVICETYPE_OSCILLOSCOPE=1, MM_BLOCK=2, CK_DCV=1, ST_SINE=1)
    monkeypatch.setitem(sys.modules, "libtiepie", lt)
    wrote.clear()
    if which == "bode_hs3":
        start = bode_hs3.HS3
    else:
        from diana import scope as ds

        def start():
            s = ds.HS3Scope.__new__(ds.HS3Scope)
            s.lt, s.scp, s.gen, s.serial = lt, _Scp(), gen, 5
            s._setup()
    if ok:
        start()
        assert wrote == [("signal_type", False)]
    else:
        with pytest.raises(RuntimeError, match="could not be switched off"):
            start()
        assert wrote == []


def test_r25_09_an_instrument_that_does_not_open(monkeypatch):
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    gens = {n: _Gen() for n in (1, 2, 3)}
    for n, g in gens.items():
        hs3_common.note_serial(g, n)
        assert not hs3_common.generator_off(g)
        g.ok = True

    def item(n):
        def open_generator():
            if n == 2:
                raise RuntimeError("in use")
            return gens[n]
        return SimpleNamespace(serial_number=n, can_open=lambda kind: True,
                               open_generator=open_generator)

    class List(list):
        update = staticmethod(lambda: None)
        remove_device = staticmethod(lambda serial: None)
    monkeypatch.setitem(sys.modules, "libtiepie", SimpleNamespace(
        device_list=List([item(1), item(2), item(3)]), DEVICETYPE_GENERATOR=4))
    try:
        assert not hs3_common.try_off(hs3_common.open_stuck)
        assert hs3_common._stuck == {2}
    finally:
        hs3_common._stuck.clear()


# ------------------------------------------------------------------------------- closing
@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path / "HAA"))
    for mod in (tiepie_gui, theme):
        monkeypatch.setattr(mod, "QSettings", lambda *a, **k: QSettings(
            str(tmp_path / "q.ini"), QSettings.IniFormat))
    for name in ("warning", "critical", "information", "question"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
    w = tiepie_gui.MainWindow()
    for t in w._measuring_tabs():
        if hasattr(t, "simulate"):
            t.simulate.setChecked(True)
    yield w
    w.stop_all()
    assert until(app, lambda: not w._busy(), 30)
    w._offer_save = lambda *a: True
    w.close()


def test_r26_02_no_new_step_while_the_question_is_open(app, window, monkeypatch):
    s, bode = window.seq, window.bode
    monkeypatch.setattr(s, "_ask_wiring", lambda *a: "continue")
    monkeypatch.setattr(s, "_write_report", lambda: None)
    for step, cb in zip(st.STEPS, s.steps):
        cb.setChecked(step[0] in ("gain", "bode"))
    s.start()
    assert until(app, lambda: s._i == 1 and not window.amp.is_running(), 30)
    seen = []

    def question(action):
        seen.append(until(app, bode.is_running, 1.5))
        return False                                                # Cancel
    window._offer_save = question
    e = QCloseEvent()
    window.closeEvent(e)
    assert seen == [False] and not e.isAccepted()
    assert until(app, bode.is_running, 10)                          # the sequence goes on
    s.stop()


def test_r25_12_the_window_stays_when_the_folder_cannot_be_made(app, window, monkeypatch):
    asked = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: asked.append(1) or ("", "")))

    def denied(*a, **k):
        raise PermissionError(13, "denied")
    monkeypatch.setattr(os, "makedirs", denied)
    window._offer_save = lambda action: window.save_settings_as()
    e = QCloseEvent()
    window.closeEvent(e)
    assert asked and not e.isAccepted() and window._close_deadline is None


def test_r25_12_an_error_in_the_question_keeps_the_window(app, window):
    def fails(action):
        raise RuntimeError("x")
    window._offer_save = fails
    e = QCloseEvent()
    with pytest.raises(RuntimeError):
        window.closeEvent(e)
    assert not e.isAccepted() and not window.closing


# ------------------------------------------------------------------------------ sequence
@pytest.mark.parametrize("clip", [False, True])
@pytest.mark.parametrize("key", ["square", "xy"])
def test_r25_02_the_sequence_stops_after_a_clipped_step(app, tmp_path, monkeypatch, key, clip):
    monkeypatch.setattr(step_tab.StepWorker, "_settle",
                        lambda self, s, dev=None: self._adopt_limit())
    if key == "square":
        tab, w = step_tab.StepTab(), step_tab.StepWorker(step_cfg(mode=0))
    else:
        tab, w = xy_tab.XYTab(), xy_tab.XYWorker(step_cfg(
            mode=1, freq=1e3, power=1.0, averages=1))
    res, fail, _st = step_run(w)
    assert res and not fail
    for d in res[-1]["chans"].values():
        d["clip"] = clip
    tab._on_result(res[-1])
    by = {q[0]: q for q in st.STEPS}
    nxt = _WTab("Done")
    s = _sequence([by[key], by["hum"]], tmp_path, hum=nxt)
    try:
        monkeypatch.setattr(s, "_tab", lambda attr, get=s._tab: tab if attr == by[key][3]
                            else get(attr))
        s._t_step = time.monotonic()
        tab.status.setText("Done")
        for _ in range(3):                      # (the first tick only notes that it ended)
            if s._i == 0:
                s._poll.timeout.emit()
        assert s._i == 1 and s._stopping == clip
    finally:
        s._poll.stop()
        s._active = False
        s.deleteLater()


def _bode_step(tmp_path, gain, asked, level):
    """The sequence with its Bode step just set up: `level` V pk at a measured `gain`."""
    by = {q[0]: q for q in st.STEPS}
    s = _sequence([by["bode"]], tmp_path)
    s.setup, s._stamp = _Setup(maxp=20.0), datetime.datetime(2026, 1, 1)
    s._test_power = s._power0 = asked
    s._bode_gain, s._bode_level, s._bode_vin = gain, level, level
    return s, by["bode"]


@pytest.mark.parametrize("gain, level, text", [
    (20.0, 0.4, "Test power</i>: 4 W</p>"),             # cut by the generator limit
    (20.0, 0.632, "Test power</i>: 10 W</p>"),          # (guard) the level asked for
    (None, 1.0, None)])                                 # as set on the Bode tab
def test_r25_07_the_bode_steps_own_power(app, tmp_path, monkeypatch, gain, level, text):
    s, step = _bode_step(tmp_path, gain, 10.0, level)
    tab = _WTab("Done")
    monkeypatch.setattr(s, "_tab", lambda attr: tab)
    monkeypatch.setattr(s, "_configure_step", lambda key, t: "")
    tab.start_sweep = tab.start
    s.main.bode = tab
    try:
        s._next()
        s._record(step, "done", "Done", 1.0)
        s._setup0 = s._setup_now()
        h = s._report_html()
        assert (text in h) if text else "Test power</i>" not in h
    finally:
        s._poll.stop()
        s.deleteLater()


def test_r25_07_each_lowering_with_its_cause(app, tmp_path, monkeypatch):
    s, step = _bode_step(tmp_path, 20.0, 10.0, 0.632)
    tab = _WTab("Done")
    tab.running = True
    from PySide6.QtWidgets import QDoubleSpinBox
    tab.amplitude = QDoubleSpinBox()
    tab.amplitude.setDecimals(3)
    tab.amplitude.setValue(0.632)
    monkeypatch.setattr(s, "_tab", lambda attr: tab)
    monkeypatch.setattr(tab, "is_running", lambda: True)
    s._active, s._note, s._step_power = True, "generator 0.632 V pk for 10 W", 10.0
    s.setup.limit = 0.4
    monkeypatch.setattr(s.setup, "gen_limit_vpk", lambda: s.setup.limit, raising=False)
    s.update_from_setup()
    s.setup.maxp = 1.0
    s.update_from_setup()
    note = s._note
    assert "lowered to 0.4 V pk (generator limit 0.4 V pk), then 0.2 V pk (max. output " \
           "power 1 W, load 8 Ω) during the sweep" in note, note
    s._record(step, "check", "Done", 1.0, tab)
    assert s._records[-1]["power"] == (10.0, 1.0)
    s.deleteLater()


def test_r26_09_a_folder_of_its_own(app, window, monkeypatch, tmp_path):
    s = window.seq
    monkeypatch.setattr(s, "_ask_wiring", lambda *a: "stop")
    monkeypatch.setattr(st, "datetime", SimpleNamespace(datetime=SimpleNamespace(
        now=lambda: datetime.datetime(2026, 1, 2, 3, 4, 5))))
    made = []
    for _ in range(3):
        s.start()
        made.append(s.folder)
        assert until(app, lambda: not s.is_running(), 10)
    assert len(set(made)) == 3 and all(os.path.isdir(f) for f in made)
    assert made[1] == made[0] + "_2"


# --------------------------------------------------------------------------------- thump
def _thump(sign, load=8.0):
    fs = 12e3
    x = np.zeros(int(2 * fs))
    x[8000:8200] = sign * 8.0
    return st.thump_metrics([x, 0.5 * x], fs, load, [8.0, 8.0])


@pytest.mark.parametrize("sign, text", [(-1, "≤ -8 V"), (1, "≥ +8 V")])
def test_r25_10_the_direction_of_a_clipped_swing(app, tmp_path, sign, text):
    by = {q[0]: q for q in st.STEPS}
    s = _sequence([by["hum"]], tmp_path)
    s.thump = dict(m=_thump(sign), load=8.0)
    h = s._thump_html()
    assert text in h and "≥ 8 W" in h                   # the power is a lower bound both ways
    assert f"<td>{4.0 * sign:+.3g} V" in h and "<td>2 W" in h                      # CH2: not
    s.deleteLater()


def test_r25_11_a_click_stays_in_the_plot(app, tmp_path):
    by = {q[0]: q for q in st.STEPS}
    s = _sequence([by["hum"]], tmp_path)
    n = st.THUMP_N
    x = [np.random.default_rng(c).normal(0, 1e-3, n) for c in (0, 1)]
    x[0][50001], x[1][n - 2] = 3.0, -2.0                             # one sample each
    s._on_thump(dict(run=s._run, fs=st.THUMP_FS, x=x, load=8.0, range=[8.0, 8.0], sim=False,
                     m=st.thump_metrics(x, st.THUMP_FS, 8.0, [8.0, 8.0]), device=""))
    a, b = (c.getData() for c in s.plot.getPlotItem().listDataItems())
    assert np.max(a[1]) == 3.0 and np.min(b[1]) == -2.0
    assert a[0][np.argmax(a[1])] == pytest.approx(50001 / st.THUMP_FS)
    assert len(a[0]) <= 21000 and np.all(np.diff(a[0]) >= 0)
    s.deleteLater()


# --------------------------------------------------------------------------------- power
def _pt(p, thd, clip=False, limit=False):
    return dict(freq=1e3, chs=[0], power=[p, p], thd=[thd, thd], clip=(clip, clip),
                thd_limit=[limit, limit], thdn=[thd, thd], h=[{}, {}], v1=[1, 1], vin=0.1)


@pytest.mark.parametrize("last, text", [
    (_pt(20.0, 0.05, clip=True), "> 5 W"), (_pt(8.0, 2.0, limit=True), "> 5 W"),
    (_pt(8.0, 0.09), "> 8 W"), (_pt(8.0, 0.09, limit=True), "> 8 W")])      # (guards)
def test_r25_04_more_than_what_was_seen(app, last, text):
    tab = power_tab.PowerTab()
    tab.points = [_pt(1.0, 0.05), _pt(5.0, 0.08), last]
    tab._fill_summary()
    col = 2 + list(power_tab.THD_MARKS).index(1.0)
    assert tab.summary.item(0, col).text() == text
    tab.points = [_pt(20.0, 0.05, clip=True)]
    tab._fill_summary()
    assert tab.summary.item(0, col).text() == "clipped"


def test_r25_04_power_bandwidth(app, monkeypatch):
    ramp = [_pt(1.0, 0.05), _pt(5.0, 0.08), _pt(20.0, 0.05, clip=True)]
    c = SimpleNamespace(channels=[0], freqs=[1e3], level=1.0)
    w = freq_tab.FreqSweepWorker(c)

    def sweep(dev, rates, *a):
        w._ramp = ramp
        return "an input clipped"
    monkeypatch.setattr(w, "_sweep", sweep)
    out = []
    w.point.connect(out.append)
    w._power_bandwidth(None, None)
    p = dict(out[0], ramp=[])
    assert p["above"] == [5.0, None] and p["reached"][0] == 20.0 and p["pmax"] == [None, None]
    tab = freq_tab.FreqTab()
    tab.points, tab.mode_of_points, tab.cfg = [p], 1, SimpleNamespace(level=1.0)
    tab._update_summary()
    assert "not reached at 1 frequencies (up to 5 W: an input clipped)" in tab.summary.text()


def _bw(f, p, below=None, above=None):
    return dict(freq=f, pmax=[p, p], below=[below, below], chs=[0, 1], above=[above, above],
                reached=[above or 0] * 2)


def test_r26_04_an_edge_beside_1_khz():
    up = [_bw(250, 16), _bw(500, 16), _bw(2000, 1), _bw(4000, 1)]
    p, lo, hi = freq_tab.bandwidth_edges(up, 0)
    assert p == pytest.approx(4) and hi == pytest.approx(1414.2, rel=1e-3) and lo is None
    down = [_bw(1e6 / q["freq"], q["pmax"][0]) for q in up]
    p, lo, hi = freq_tab.bandwidth_edges(down, 0)
    assert p == pytest.approx(4) and lo == pytest.approx(707.1, rel=1e-3) and hi is None


@pytest.mark.parametrize("at, known", [
    (_bw(1e3, None, below=1.0), False), (_bw(1e3, None, above=50.0), False),
    (_bw(1e3, None, below=9.6), True), (_bw(1e3, None, above=10.5), True)])      # (guards)
def test_r26_05_a_bound_at_1_khz(app, at, known):
    pts = [_bw(500, 10), at, _bw(2000, 10)]
    assert (freq_tab.bandwidth_edges(pts, 0)[0] is not None) == known
    if not known:
        tab = freq_tab.FreqTab()
        tab.points, tab.mode_of_points = [dict(p, reason="") for p in pts], 1
        tab.cfg = SimpleNamespace(level=1.0)
        tab._update_summary()
        assert "the power at 1 kHz is not known" in tab.summary.text()


def test_r26_03_crosstalk_first_level(app, monkeypatch):
    """×20 into 8 Ω with a 10 mW limit: 50 mV gave 62 mW."""
    seen = []

    class Sim(crosstalk_tab.SimCrosstalk):
        def acquire(self, *a):
            r = super().acquire(*a)
            seen.append(float(np.std(r[1])) ** 2 / 8)
            return r
    monkeypatch.setattr(crosstalk_tab, "SimCrosstalk", Sim)
    w = crosstalk_tab.CrosstalkWorker(SimpleNamespace(
        freqs=[1e3], direction=0, power=0.01, max_power=0.01, load=8.0, gen_limit=12.0,
        averages=1, resolution=14, simulate=True, mode="transfer", mains=50.0,
        record_length=10000, periods=20, run=1))
    fail, pts = [], []
    w.failed.connect(fail.append)
    w.point.connect(pts.append)
    w.run()
    assert not fail and pts and max(seen) <= 0.0105 and max(seen) > 0.009


def test_r26_03_gain_test_first_level(app, monkeypatch):
    """×200 into 8 Ω with a 10 mW limit: 10 mV rms gave 0.5 W."""
    seen = []

    class Sim(bode_hs3.Simulated):
        def acquire(self, *a):
            r = super().acquire(*a)
            seen.append(self.amp)
            return r
    monkeypatch.setattr(bode_hs3, "Simulated", Sim)
    tab = amp_tab.AmpTab()
    tab.simulate.setChecked(True)
    tab.max_power.setValue(0.01)
    levels = []
    start = Sim.start_generator
    monkeypatch.setattr(Sim, "start_generator",
                        lambda self, f, a: levels.append(a) or start(self, f, a))
    tab.start()
    assert until(app, lambda: not tab.is_running(), 30) and seen
    assert levels[0] == pytest.approx(math.sqrt(0.01 * tab.load_ohm()) / 100 * math.sqrt(2))
    tab.max_power.setValue(50.0)
    tab.start()
    assert until(app, lambda: not tab.is_running(), 30)
    assert levels[1] == pytest.approx(0.01 * math.sqrt(2))                       # (guard)


# ---------------------------------------------------------------------------- references
CLIPPED = ("freq_hz,gain_db,phase_deg,clip_ch1,clip_ch2\n100,0,10,False,False\n"
           "1000,11,45,False,True\n10000,-1,50,False,False\n")
STEREO = ("freq_hz,gain_db,phase_deg,clip_ch1,clip_ch2,gain2_db,phase2_deg,mode\n"
          "100,0,10,False,False,1,1,stereo\n1000,11,45,False,True,12,2,stereo\n"
          "10000,-1,50,True,False,3,3,stereo\n")


def _load(tmp_path, text):
    p = tmp_path / "ref.csv"
    p.write_text(text, encoding="utf-8")
    return bode_refs.load_bode_csv(str(p))


def _slot():
    import pyqtgraph as pg
    a, b = pg.PlotWidget(), pg.PlotWidget()
    s = bode_refs.RefSlot(0, [a, a.getViewBox()], [b, b.getViewBox()], lambda: s.now)
    s.keep = a, b
    return s


@pytest.mark.parametrize("text, holes", [(CLIPPED, {"gain_db": [1], "phase_deg": [1]}),
                                         (STEREO, {"gain_db": [2], "phase_deg": [2],
                                                   "gain2_db": [1], "phase2_deg": [1]})])
@pytest.mark.parametrize("how", ["load", "store"])
def test_r26_06_clipped_points_are_holes(app, tmp_path, text, holes, how):
    pts = _load(tmp_path, text)
    s = _slot()
    if how == "load":
        s.set_points(pts, "x")
    else:                                               # stored from the sweep shown
        for p in pts:
            for k in ("clip_ch1", "clip_ch2"):
                p.setdefault(k, False)
        s.now = pts
        s.store_current()
    for curve, key, _ in s.curves:
        y = curve.yData
        if key in holes:
            assert [i for i, v in enumerate(y) if not math.isfinite(v)] == holes[key], key
    assert "not valid, e.g. clipped" in s.show_box.toolTip()
    out = str(tmp_path / "again.csv")                   # the flags survive an export
    bode_refs.save_bode_csv(s.points, out)
    again = bode_refs.load_bode_csv(out)
    assert [bode_refs.point_invalid(p) for p in again] == \
        [bode_refs.point_invalid(p) for p in s.points]


def test_r26_06_the_feedback_loop_does_not_use_them(app, tmp_path):
    tab = loop_tab.LoopTab()
    slot = SimpleNamespace(points=_load(tmp_path, CLIPPED), mode="transfer")
    tab.bode_tab = SimpleNamespace(refs=SimpleNamespace(slots=[slot] * 4), results=slot.points)
    f, H, _ = tab._bode_source(0)
    assert list(np.isfinite(H)) == [True, False, True]
    assert len(tab._bode_closed()[0]) == 2


@pytest.mark.parametrize("head, k", [
    ("Frequency (kHz),Gain (dB),Phase (deg)", 1e3), ("freq_khz,gain_db,phase_deg", 1e3),
    ("Frequency [MHz],Gain (dB),Phase (deg)", 1e6), ("Frequenz (kHz),Pegel,Winkel", 1e3),
    ("Frequency (Hz),Gain (dB),Phase (deg)", 1), ("freq_hz,gain_db,phase_deg", 1),
    ("Frequency,Gain re 1 kHz (dB),Phase", 1)])                                  # (guards)
def test_r26_07_the_unit_of_the_frequency(tmp_path, head, k):
    pts = _load(tmp_path, head + "\n0.1,1,1\n1,2,2\n10,3,3\n")
    assert [p["freq_hz"] for p in pts] == pytest.approx([0.1 * k, k, 10 * k])
    assert [p["gain_db"] for p in pts] == [1, 2, 3]
    spaced = _load(tmp_path, head.replace(",", " ") + "\n0.1 1 1\n1 2 2\n10 3 3\n")
    if "re 1 kHz" not in head:
        assert [p["freq_hz"] for p in spaced] == pytest.approx([0.1 * k, k, 10 * k])


# --------------------------------------------------------------------------- square wave
@pytest.mark.parametrize("f", [1e3, 5e3, 10e3])
def test_r26_08_an_open_input_without_a_warning(f):
    from test_fix19_bode_step_xy import test_ts19_3_open_input_is_read as reads
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        reads(f)
    assert math.isnan(step_analysis._middle(np.zeros(100), 10, 1))
    assert step_analysis._middle(np.arange(100.0), 0, 100) == 72.0
