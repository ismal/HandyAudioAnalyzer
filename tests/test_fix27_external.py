"""Fifth external review (R27-01 … R27-11, on 41c1247).

R27-01  oscilloscope: a running generator is not first raised to settings already replaced.
R27-02  square wave, overload recovery, headroom, XY: the start of a tone follows a limit or a
        Stop that came while it was set up, and a tone that does not stop ends the run.
R27-03  the Bode step does not run above Max. output power at the lowest level its box sets.
R27-04  THD vs frequency says when a gain peak gave more than Max. output power, and ends far
        above it.
R27-05  B+ sag: no clipped reading as B+ with no signal.
R27-06  FFT references: the unit of the level column, not of a later one.
R27-07  FFT references: a simulated sequence's other CSV files are refused.
R27-08  power bandwidth: the points without a power at the level bound the edges everywhere.
R27-09  Bode: a clipped point does not turn the phase of the others.
R27-10  the report's end power is that of the end of the measurement.
R27-11  an instrument whose serial number cannot be read does not keep another one on.

"Guard" tests passed before the change too. Simulated devices only, no HS3.
"""
import csv
import math
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox

from test_fix10_power_freq import SeededAmp, _cfg as freq_cfg
from test_fix19_shell import LT, _Gen as _LogGen, _Setup, _mp, app, dialogs  # noqa: F401
from test_fix22_external import _WTab
from test_fix25_external import _bode_step, _bw, _load, _step_hs3
from test_review22_shell_fft import _Gen
import bode_hs3
import bplus
import freq_tab
import hs3_common
import scope_tab
import sequence_tab as st
import spectrum_csv
import step_tab
import tiepie_gui


# ------------------------------------------------------------------------------ generator
@pytest.mark.parametrize("what", ["stop", "limit", "nothing"])
def test_r27_01_a_running_generator_is_not_raised(app, monkeypatch, what):
    amps = []

    class Gen(_LogGen):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "amplitude":
                amps.append(value)
            if name == "frequency" and value == 2000.0 and not came:     # new settings on
                came.append(1)                                           # their way
                if what == "stop":
                    w.stop()
                elif what == "limit":
                    w.update_settings(replace(w._settings, gen_amp=0.2, gen_limit=0.2))
    came = []

    class Dev(scope_tab.HwScope):
        n_cap = 0

        def __init__(self):
            super().__init__()
            self.lt, self.gen = LT, Gen()

        def open(self):
            return {}

        def configure(self, s):
            self.s = s
            return dict(n=100, fs=1e5)

        def capture(self, abort):
            self.n_cap += 1
            if self.n_cap == 1:
                w.update_settings(replace(w._settings, gen_amp=5.0, gen_freq=2000.0))
            else:
                w.stop()

        def close(self):
            return True
    monkeypatch.setattr(scope_tab, "HwScope", Dev)
    w = scope_tab.ScopeWorker(scope_tab.ScopeSettings(gen_on=True, gen_amp=0.1, gen_limit=12.0))
    failed = []
    w.failed.connect(failed.append)
    w.run()
    assert not failed and came
    assert max(amps) == {"stop": 0.1, "limit": 0.2, "nothing": 5.0}[what]


def _during(d, name, value, do):
    """The step driver d, with do() called once its generator's `name` is set to `value`."""
    class Gen(type(d.gen)):
        def __setattr__(self, n, v):
            super().__setattr__(n, v)
            if n == name and v == value:
                do()
    d.gen = Gen()
    return d


def test_r27_02_a_stop_while_the_level_is_set(monkeypatch):
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    asked = []
    d = _during(_step_hs3(""), "amplitude", 2.0, lambda: asked.append(1))
    d.should_stop, d.amp_cap = lambda: bool(asked), None
    with pytest.raises(hs3_common.Aborted):
        d.arbitrary(np.zeros(64), 1e5, 2.0)
    assert not d.gen.is_running


@pytest.mark.parametrize("start", ["arbitrary", "standard"])
def test_r27_02_a_tone_that_does_not_stop_ends_the_run(monkeypatch, start):
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    d = _step_hs3("")
    d.amp_cap = None
    d.gen.is_running = d.gen.output_enable = True
    d.gen.amplitude = 0.5
    tries = []

    def stop():
        tries.append(1)
        if len(tries) < 9:
            raise RuntimeError("USB")
    d.gen.stop = stop
    with pytest.raises(RuntimeError, match="did not stop"):
        d.arbitrary(np.zeros(64), 1e5, 2.0) if start == "arbitrary" else \
            d.standard("Square", 1e3, 2.0)
    assert len(tries) == hs3_common.OFF_TRIES and d.gen.amplitude == 0.5


def test_r27_02_a_stop_that_works_the_second_time(monkeypatch):
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    d = _step_hs3("")
    d.amp_cap = None
    d.gen.is_running = d.gen.output_enable = True
    real, tries = d.gen.stop, []

    def stop():
        tries.append(1)
        if len(tries) == 1:
            raise RuntimeError("USB")
        real()
    d.gen.stop = stop
    d.arbitrary(np.zeros(64), 1e5, 2.0)
    assert len(tries) == 2 and d.gen.is_running and d.gen.amplitude == 2.0


def test_r27_02_a_limit_lowered_during_the_upload(app, monkeypatch):
    """The worker's own limit: the tone starts at it, and the settle takes it over."""
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    w = step_tab.StepWorker(SimpleNamespace(gen_limit=12.0, simulate=True))
    d = _step_hs3("")
    d.should_stop, d.amp_cap = w._stopping, w._cap_now
    d.gen.set_data = lambda data: w.set_gen_limit(0.1)
    d.arbitrary(np.zeros(64), 1e5, 2.0)
    assert d.gen.is_running and d.gen.amplitude == 0.1
    w._driven = 2.0                             # what the worker asked for
    w._settle(0.0, d)
    assert w._driven == 0.1 and d.gen.amplitude == 0.1


@pytest.mark.parametrize("mod", ["step_tab", "headroom", "xy_tab", "drive_mode"])
def test_r27_02_every_worker_hands_its_limit_over(mod):
    m = __import__(mod)
    with open(m.__file__, encoding="utf-8") as fh:
        assert "dev.should_stop, dev.amp_cap = self._stopping, self._cap_now" in fh.read()


def test_r27_11_a_serial_number_that_cannot_be_read(monkeypatch):
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    monkeypatch.setattr(hs3_common, "_stuck", set())
    gens = {n: _Gen() for n in (1, 3)}
    for n, g in gens.items():
        hs3_common.note_serial(g, n)
        assert not hs3_common.generator_off(g)
        g.ok = True

    class Bad:
        @property
        def serial_number(self):
            raise RuntimeError("USB")

    def item(n):
        return SimpleNamespace(serial_number=n, can_open=lambda kind: True,
                               open_generator=lambda: gens[n])

    class List(list):
        update = staticmethod(lambda: None)
        remove_device = staticmethod(lambda serial: None)
    monkeypatch.setitem(sys.modules, "libtiepie", SimpleNamespace(
        device_list=List([item(1), Bad(), item(3)]), DEVICETYPE_GENERATOR=4))
    assert hs3_common.try_off(hs3_common.open_stuck)
    assert not any(g.is_running for g in gens.values())


# ----------------------------------------------------------------------------- Bode step
def _bode_tab(level=1.0):
    tab = _WTab("Done")
    tab.running, tab.stopped = False, 0
    tab.amplitude, tab.mode = QDoubleSpinBox(), QComboBox()
    tab.amplitude.setRange(0.01, 12)
    tab.amplitude.setDecimals(3)
    tab.amplitude.setValue(level)
    tab.mode.addItem(tiepie_gui.MODE_STEREO)
    tab.is_running = lambda: tab.running

    def stop_sweep():
        tab.stopped += 1
    tab.stop_sweep = stop_sweep
    return tab


def _setup(s, maxp, load=8.0):
    s.setup = _Setup(maxp=maxp)
    s.setup.load_ohm = lambda: s.setup.load
    s.setup.load = load
    return s


@pytest.mark.parametrize("gain, power, maxp, level", [
    (100.0, 0.01, 0.01, None),                  # 62.5 mW at the lowest level
    (100.0, 0.01, 0.1, 0.01),                   # (guard) above the test power only
    (100.0, 0.012250, 0.01225, None),
    (20.0, 0.0393, 0.0393, 0.039),              # 0.0396 rounds up to 0.04, 4 %: (guard)
    (40.0, 0.01124, 0.01124, 0.01)])            # 0.0106 rounded up to 0.011, 8 % too much
def test_r27_03_no_bode_step_above_the_maximum(app, tmp_path, gain, power, maxp, level):
    s, _ = _bode_step(tmp_path, None, power, None)
    _setup(s, maxp)
    s._gain, tab = gain, _bode_tab()
    try:
        if level is None:
            with pytest.raises(RuntimeError, match="above the max. output power"):
                st.SequenceTab._configure(s, "bode", tab)
            return
        st.SequenceTab._configure(s, "bode", tab)
        v = tab.amplitude.value()
        assert v == s._bode_level and abs(v - level) < 0.0011
        assert (v * gain) ** 2 / 16 <= maxp * 1.05
    finally:
        s.deleteLater()


def test_r27_03_a_maximum_lowered_during_the_sweep(app, tmp_path, monkeypatch):
    s, step = _bode_step(tmp_path, 100.0, 1.0, 0.04)
    _setup(s, 1.0)
    tab = _bode_tab(0.04)
    tab.running = True
    monkeypatch.setattr(s, "_tab", lambda attr: tab)
    s._active, s._step_power, s._note = True, 1.0, "generator 0.04 V pk for 1 W"
    try:
        s.setup.maxp = 0.5
        s.update_from_setup()
        assert not tab.stopped and tab.amplitude.value() == pytest.approx(0.028)
        s.setup.maxp = 0.01
        s.update_from_setup()
        assert tab.stopped == 1 and tab.amplitude.value() == 0.01
        assert s._note.startswith("⚠") and s._note.count("stopped: ") == 1
        assert "62.5 mW" in s._note
        s.setup.maxp = 0.005                    # at the box's lowest level already
        s.update_from_setup()
        assert tab.stopped == 2
    finally:
        s.deleteLater()


@pytest.mark.parametrize("running, power", [(False, (1.0, 1.0)), (True, (1.0, 0.5))])
def test_r27_10_a_load_changed_after_the_sweep(app, tmp_path, monkeypatch, running, power):
    s, step = _bode_step(tmp_path, 20.0, 1.0, 0.2)
    _setup(s, 20.0)
    tab = _bode_tab(0.2)
    tab.running = True
    monkeypatch.setattr(s, "_tab", lambda attr: tab)
    s._active, s._step_power, s._worker = True, 1.0, object()
    try:
        s.update_from_setup()                   # measured into 8 Ω
        tab.running = running
        s.setup.load = 16.0
        s.update_from_setup()
        tab.running = False
        s._record(step, "done", "Done", 1.0, tab)
        assert s._records[-1]["power"] == pytest.approx(power)
    finally:
        s.deleteLater()


@pytest.mark.parametrize("running, power", [(False, (1.0, 1.0)), (True, (1.0, 0.3))])
def test_r27_10_a_maximum_lowered_after_the_step(app, tmp_path, monkeypatch, running, power):
    s, _ = _bode_step(tmp_path, None, 1.0, None)
    _setup(s, 20.0)
    step = {q[0]: q for q in st.STEPS}["thd_f"]
    s._queue = [step]
    tab = _bode_tab()
    tab.running = running
    monkeypatch.setattr(s, "_tab", lambda attr: tab)
    s._active, s._step_power, s._worker = True, 1.0, object()
    try:
        s.setup.maxp = 0.3
        s.update_from_setup()
        tab.running = False
        s._record(step, "done", "Done", 1.0, tab)
        assert s._records[-1]["power"] == pytest.approx(power)
        assert s._step_end is None and s._test_power == 0.3
    finally:
        s.deleteLater()


# --------------------------------------------------------------------- THD vs frequency
@pytest.mark.parametrize("peak, end", [
    (20.0, "Done — 3 frequencies at 1 W"),                      # (guard) flat
    (50.0, "Done — ⚠ 3 frequencies at 1 W; 1.56 W for a moment at 2 kHz"),
    (80.0, "Done — 2 kHz: output 4 W above the max. output power 1 W")])
def test_r27_04_a_gain_peak(app, monkeypatch, peak, end):
    class Peak(SeededAmp):
        def capture(self, should_stop=None):
            g = peak if abs(self.f - 2000) < 100 else 20.0
            y = g * self.amp * np.sin(2 * np.pi * self.f * np.arange(self.n) / self.fs)
            return [np.clip(y + 2e-4 * y * y, -self.range[ch], self.range[ch])
                    for ch in self.chs]
    monkeypatch.setattr(freq_tab, "SimAmp", Peak)
    monkeypatch.setattr(freq_tab, "wait", lambda *a, **k: None)
    w = freq_tab.FreqSweepWorker(freq_cfg(freqs=[997.0, 2000.0, 3000.0], max_power=1.0))
    said, points = [], []
    w.status.connect(said.append)
    w.failed.connect(said.append)
    w.point.connect(points.append)
    w.run()
    assert said[-1].startswith(end), said[-1]
    far = peak == 80.0
    assert bool(w.safety_stop) == far == st.step_halts(said[-1])
    assert len(points) == (1 if far else 3)
    assert all(max(p["power"]) <= 1.05 for p in points)


# ------------------------------------------------------------------------------- B+ sag
@pytest.mark.parametrize("second, ok", [(80.0, False), (70.0, True)])
def test_r27_05_a_clipped_reading_with_no_signal(app, second, ok):
    points = []

    class Dev:
        n = 0

        def range_list(self, ch):
            return [0.2, 2.0, 8.0, 20.0, 80.0]

        def set_range(self, r, ch):
            return min((q for q in self.range_list(ch) if q >= r), default=80.0)

        def capture(self, should_stop=None):
            self.n += 1
            return np.zeros(65536), np.full(65536, 60.0 if self.n == 1 else second)

        def start_gen(self, *a):
            raise InterruptedError
    w = bplus.SagWorker(SimpleNamespace(run=1, simulate=True, mains=50.0, f=1e3, max_power=1.0,
                                        gen_limit=12.0, load=8.0, steps=3, settle=0))
    w._dev, w._adopt = Dev(), lambda dev: False
    w.point.connect(points.append)
    with pytest.raises(InterruptedError if ok else bplus.SettingsError):
        w._run(w._dev, bplus.FS_SAG)
    assert [round(p["b_plus"]) for p in points] == ([70] if ok else [])


# ------------------------------------------------------------------------ FFT references
def _spectrum(tmp_path, text):
    p = tmp_path / "a.csv"
    p.write_text(text, encoding="utf-8")
    return spectrum_csv.load(str(p))


@pytest.mark.parametrize("head, off", [
    ("Frequency (Hz) Level (dBV) Level (dBu) Phase", 0.0),
    ("Frequency (Hz) Level (dBV) Level (dBmV) Phase", 0.0),
    ("Frequency (Hz) Level (dBV) Level (dBuV) Phase", 0.0),
    ("Frequency Level dBV Level dBmV Phase", 0.0),
    ("Frequency (Hz) Level (dBmV) Level (dBV) Phase", -60.0),           # (guards)
    ("Frequency Level dBmV Level dBV Phase", -60.0)])
def test_r27_06_the_unit_of_the_level_column(tmp_path, head, off):
    d = _spectrum(tmp_path, head + "\n100 2 -42 1\n200 4 -42 1\n")
    assert list(d["dbv"]) == pytest.approx([2 + off, 4 + off])


def test_r27_06_columns_that_cannot_be_told_apart(tmp_path):
    with pytest.raises(ValueError, match="which one holds the level"):
        _spectrum(tmp_path, "Frequency (Hz) Phase Level (dBV) Coherence\n"
                            "100 2 -42 1\n200 4 -42 1\n")


@pytest.mark.parametrize("extra", [[], [["# Simulated", "yes"]]])
def test_r27_07_another_export_of_a_simulated_sequence(tmp_path, extra):
    path = tmp_path / "b.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerows([["# Device", "x"], ["# Notes", "y"]] + extra
                    + [["# THD vs power", "2026-12-26 10:00:00"],
                       ["freq_hz", "channel", "power_w"]]
                    + [[1000, k % 2 + 1, k + 0.5] for k in range(4)])
    with pytest.raises(ValueError, match="THD vs power"):
        spectrum_csv.load(str(path))


# ----------------------------------------------------------------------- power bandwidth
_P = _bw(500, 10), _bw(1e3, 10)


@pytest.mark.parametrize("points, hi", [
    ([_bw(2e3, None, above=11), _bw(4e3, 1)], (None, 2e3, 4e3)),
    ([_bw(2e3, None, above=0.1)], (None, 1e3, None)),
    ([_bw(2e3, None, above=11)], (None, 2e3, None)),
    ([_bw(1.5e3, None, below=6.0), _bw(2e3, 9), _bw(4e3, 9)], (None, 4e3, None)),
    ([_bw(2e3, 10), _bw(3e3, None, below=5.2), _bw(4e3, 4)], (None, 2e3, 4e3)),
    ([_bw(2e3, 10), _bw(3e3, None, above=2), _bw(4e3, 2.5)], (2828.4, 2e3, 4e3)),   # agrees
    ([_bw(2e3, None, below=2.5)], (1414.2, 1e3, 2e3))])                      # (DPF-3)
def test_r27_08_bounds_everywhere(points, hi):
    p, lo, got = freq_tab.bandwidth_range([*_P, *points], 0)
    assert p == pytest.approx(10) and lo == (None, 500, None)
    assert got == (hi[0] if hi[0] is None else pytest.approx(hi[0], rel=1e-3), *hi[1:])
    assert freq_tab.bandwidth_edges([*_P, *points], 0)[2] == got[0]
    # the same on the low side
    turned = [_bw(1e6 / q["freq"], q["pmax"][0], q["below"][0], q["above"][0])
              for q in (*_P, *points)]
    f, near, far = freq_tab.bandwidth_range(turned, 0)[1]
    assert near == pytest.approx(1e6 / hi[1])
    assert far == (hi[2] and pytest.approx(1e6 / hi[2]))
    assert f == (hi[0] and pytest.approx(1e6 / hi[0], rel=1e-3))


@pytest.mark.parametrize("points, text", [
    ([_bw(2e3, None, above=11), _bw(4e3, 1)], "&lt; 500 Hz … between 2 kHz and 4 kHz"),
    ([_bw(2e3, None, above=0.1)], "&lt; 500 Hz … &gt; 1 kHz (not known further out)"),
    ([_bw(2e3, 10)], "&lt; 500 Hz … &gt; 2 kHz")])
def test_r27_08_in_the_result_box(app, points, text):
    tab = freq_tab.FreqTab()
    tab.points, tab.mode_of_points = [dict(p, reason="") for p in (*_P, *points)], 1
    tab.cfg = SimpleNamespace(level=1.0)
    tab._update_summary()
    assert text in tab.summary.text(), tab.summary.text()
    tab.deleteLater()


# --------------------------------------------------------------------------- Bode phase
@pytest.mark.parametrize("phase", [170, 10, -170])
def test_r27_09_a_clipped_point_of_a_file(tmp_path, phase):
    pts = _load(tmp_path, "freq_hz,gain_db,phase_deg,clip_ch1,clip_ch2\n500,0,20,False,False\n"
                          f"1000,11,{phase},False,True\n2000,-1,-20,False,False\n")
    assert [pts[0]["phase_deg"], pts[2]["phase_deg"]] == [20, -20]
    assert (pts[1]["phase_deg"] - phase) % 360 == 0


def test_r27_09_each_channel_by_itself(tmp_path):
    pts = _load(tmp_path, "freq_hz,gain_db,phase_deg,gain2_db,phase2_deg,mode,clip_ch1,clip_ch2\n"
                          "500,0,20,0,20,stereo,False,False\n"
                          "1000,0,170,0,170,stereo,False,True\n"
                          "2000,0,-20,0,-20,stereo,False,False\n")
    assert [p["phase2_deg"] for p in pts][::2] == [20, -20]
    assert [p["phase_deg"] for p in pts] == [-340, -190, -20]           # CH1 did not clip


def test_r27_09_the_sweeps_own_phase():
    f = [500, 1000, 2000, 4000]
    assert list(bode_hs3.unwrap_deg([20, 170, -20, 30], f, skip=[0, 1, 0, 0])) == \
        pytest.approx([20, 170, -20, 30])
    assert list(bode_hs3.unwrap_deg([170, 20, -100], f[:3], skip=[1, 0, 0]))[1:] == \
        pytest.approx([20, -100])
    every = list(bode_hs3.unwrap_deg([20, 170, -20, 30], f))
    assert list(bode_hs3.unwrap_deg([20, 170, -20, 30], f, skip=[1] * 4)) == every
    assert math.isnan(bode_hs3.unwrap_deg([20, float("nan"), -20], f[:3], skip=[0, 1, 0])[1])
