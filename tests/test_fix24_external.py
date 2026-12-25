"""Third external review (R24-01 … R24-16, on 8586c32).

R24-01  too much power beside a channel without signal ends the run and the sequence.
R24-02  the first small level is lowered where it gives more than Max. output power already.
R24-03  a thump record asks for the wiring only once nothing can drive the amplifier.
R24-04  a simulated sequence asks for no wiring.
R24-05  records that clipped the HS3's input give no power at a THD.
R24-06  a THD that is an upper limit only does not reach the level.
R24-07  B+ sag: a record is of the range it is returned with; none is used that clipped.
R24-08  stability is not told across a hole near |T| = 1.
R24-09  a generator left on is remembered per HS3.
R24-10  the distortion analyzer tells of a generator that stays on.
R24-11  measurements without the generator do not start with it on.
R24-12  an oscilloscope capture that never ends stops with a message.
R24-13  the report gives each step's own test power.
R24-14  FFT references: the column in dB, and dBu / dBmV / dBµV.
R24-15  IMD export: a clipped input is marked.

"Guard" tests passed before the change too. Simulated devices only, no HS3.
"""
import csv
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QFileDialog, QMessageBox

from test_fix19_shell import _Setup, _mp, _sequence, app, until         # noqa: F401
from test_fix22_external import _WTab
from test_fix21_files_fft_hum import _file
from test_fix21_step_xy import _cfg as step_cfg, _run as step_run
from test_fix9_imd import _cfg as imd_cfg, fast_time
from test_headroom import _cfg as hr_cfg
from test_review22_shell_fft import _Gen, _close
import test_fix9_power_freq as f9
import balance_tab
import bplus
import drive_mode
import freq_tab
import headroom as hr
import hs3_common
import imd_tab
import loop_gain as lg
import power_tab
import scope_tab
import sequence_tab as st
import settings_store
import spectrum_csv
import step_tab
import thd_tab
import xy_tab


@pytest.fixture
def fast(monkeypatch):
    clock = SimpleNamespace(sleep=lambda s: None, monotonic=time.monotonic, time=time.time,
                            strftime=time.strftime)
    for mod in (power_tab, thd_tab):
        monkeypatch.setattr(mod, "time", clock)
    for mod in (power_tab, freq_tab, thd_tab):
        monkeypatch.setattr(mod, "wait", lambda *a, **k: None)


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(step_tab.StepWorker, "_settle",
                        lambda self, s, dev=None: self._adopt_limit())


@pytest.fixture
def stuck(monkeypatch):
    """A generator that could not be switched off, before the test starts."""
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    assert _close(_Gen()) is False
    yield
    good = _Gen()
    good.ok = True
    _close(good)
    assert not hs3_common.generator_stuck()


# ----------------------------------------------------- power sweep and bandwidth
def _sweep(mode, **k):
    c = dict(freqs=[997.0, 2000.0], max_power=5.0, power=5.0, level=3.0, bandwidth=20e3)
    c.update(k)
    if mode == "sweep":
        return power_tab.PowerSweepWorker(f9._cfg(**c))
    return freq_tab.FreqSweepWorker(f9._cfg(mode=int(mode == "bandwidth"), **c))


@pytest.mark.parametrize("mode", ["sweep", "bandwidth", "fixed"])
@pytest.mark.parametrize("jump", [True, False])
def test_r24_01_too_much_power_beside_a_dead_channel(app, fast, monkeypatch, mode, jump):
    """CH2's lead comes off as CH1 jumps above the limit: 'No signal' ended the frequency
    only, and the next one was driven up to the same 8 W of a 5 W limit."""
    class Amp(f9.SeededAmp):
        hot = {}

        def capture(self, should_stop=None):
            on = self.amp > 0.25
            a = self.amp
            self.amp = a * (2.5 if on and jump else 1)
            try:
                x = super().capture(should_stop)
            finally:
                self.amp = a
            if on:
                x[1] = self.rng.normal(0, 3e-4, len(x[1]))
            p = float(np.std(x[0])) ** 2 / 8
            self.hot[round(self.f)] = max(self.hot.get(round(self.f), 0), p)
            return x
    w = _sweep(mode)
    _pts, status = f9._run(w, monkeypatch, Amp)
    assert "No signal on CH2" in status[-1] or not jump
    if jump:
        assert "above the max. output power" in w.safety_stop
        assert "above the max. output power" in status[-1]
        assert sum(p > 5 * 1.05 for p in Amp.hot.values()) == 1, Amp.hot
    else:                                                        # guard
        assert not w.safety_stop and max(Amp.hot.values()) < 5


@pytest.mark.parametrize("gain", [40, 400])
@pytest.mark.parametrize("mode", ["sweep", "bandwidth", "fixed"])
def test_r24_02_first_level_of_a_sweep(app, fast, monkeypatch, mode, gain):
    """Gain 40 into 4 Ω with a 10 mW limit: the 10 mV first level gave 40 mW, at every
    frequency."""
    class Amp(f9.SeededAmp):
        log = []

        def capture(self, should_stop=None):
            w = 2 * np.pi * self.f * np.arange(self.n) / self.fs
            x = [gain * self.amp * (np.sin(w) + 0.01 * np.sin(2 * w))
                 + self.rng.normal(0, 1e-4, self.n) for _ in self.chs]
            self.log.append(float(np.std(x[0])) ** 2 / 4)
            return x
    w = _sweep(mode, freqs=[997.0, 2000.0, 5000.0], max_power=0.01, power=0.01, load=4.0,
               p_start=0.001, max_thd=20.0)
    pts, status = f9._run(w, monkeypatch, Amp)
    over = [i for i, p in enumerate(Amp.log) if p > 0.01 * 1.05]
    # at most the very first look (a second record: another range)
    assert over in ([[]] if gain == 40 else [[0], [0, 1]]), Amp.log
    assert {round(p["freq"]) for p in pts} == {997, 2000, 5000} and not w.safety_stop, status[-1]
    assert max(Amp.log[1:]) > 0.0085                             # … and the limit is reached


def test_r24_02_guard_a_level_that_stays_too_high_ends_the_sweep(app, fast, monkeypatch):
    class Amp(f9.SeededAmp):
        def capture(self, should_stop=None):
            t = np.arange(self.n) / self.fs
            return [np.sin(2 * np.pi * self.f * t) for _ in self.chs]
    w = _sweep("sweep", max_power=0.01)
    _pts, status = f9._run(w, monkeypatch, Amp)
    assert "above the max. output power" in w.safety_stop and w.safety_stop in status[-1]


def _hot_amp(base, gain):
    """A linear amplifier; LOG: the output's V pk of every record of CH1."""
    class Amp(base):
        LOG = []

        def _channel(self, ch, fs, n, t0):
            t = t0 + np.arange(n) / fs
            if self.kind is None:
                return np.zeros(n)
            if self.kind == "arb":
                x = self.buf[(t * self.fa).astype(np.int64) % len(self.buf)]
            else:
                x = np.sin(2 * np.pi * self.f * t)
                x = np.sign(x) if self.kind == "Square" else x
            v = gain * self.amp * x
            if ch == 0:
                self.LOG.append(gain * self.amp)
            return v
    return Amp


@pytest.mark.parametrize("gain", [40, 400])
@pytest.mark.parametrize("what, square", [("square", True), ("oscillation", False),
                                          ("recovery", False), ("xy", False), ("burst", False)])
def test_r24_02_first_level_of_the_step_tabs(app, quick, monkeypatch, what, square, gain):
    """Gain 40 with a 50 mW limit: the 50 mV first level gave 0.5 W (square) and 0.25 W."""
    if what == "burst":
        amp = _hot_amp(hr.SimHeadroom, gain)
        monkeypatch.setattr(hr, "SimHeadroom", amp)
        w = hr.HeadroomWorker(hr_cfg(max_power=0.05, lengths=False))
        w.result.connect(lambda s: w.stop())
    elif what == "xy":
        amp = _hot_amp(xy_tab.SimXY, gain)
        monkeypatch.setattr(xy_tab, "SimXY", amp)
        w = xy_tab.XYWorker(step_cfg(mode=1, max_power=0.05, power=0.05, channels=[0, 1]))
    else:
        amp = _hot_amp(step_tab.SimStep, gain)
        monkeypatch.setattr(step_tab, "SimStep", amp)
        w = step_tab.StepWorker(step_cfg(mode=["square", "oscillation", "recovery"].index(what),
                                         max_power=0.05, level=0.5, overdrive=0))
    amp.LOG = []
    _res, fail, _st = step_run(w)
    p = [v * v / 8 / (1 if square else 2) for v in amp.LOG]
    first = next(i for i, q in enumerate(p) if q <= 0.05 * 1.1)
    if gain == 40:
        assert first == 0, p[:6]
    else:                                   # (a second record: another range)
        assert p[0] > 0.05 * 1.1 and first <= 2, p[:6]
        # the gain is read again below the limit, before anything else
        assert p[first] == pytest.approx(0.05 / 4, rel=0.05), (p[:6], fail)
    if what != "burst":                         # (bursts go above the continuous limit)
        assert not fail and max(p[first:]) <= 0.05 * 1.1


def test_r24_02_first_level_of_imd(app, monkeypatch):
    fast_time(monkeypatch)
    log = []

    class Amp(imd_tab.SimImd):
        @staticmethod
        def amplifier(x, ch):
            log.append(float(np.max(np.abs(x))) * 80)
            return 80 * x
    monkeypatch.setattr(imd_tab, "SimImd", Amp)
    w = imd_tab.ImdWorker(imd_cfg(power=0.05, max_power=0.05))
    res, fail, _st = step_run(w)
    p = [v * v / 16 for v in log]
    assert not fail and res, fail
    assert 0.05 * 0.7 < max(p) <= 0.05 * 1.25, p


# ------------------------------------------------------------ THD points that do not tell
def _pt(p, thd, clip=False, limit=False):
    return dict(power=[p, p], thd=[thd, thd], clip=[clip, False], thd_limit=[limit, False],
                chs=[0, 1])


def test_r24_05_clipped_points_give_no_power_at_a_thd():
    pts = [_pt(10, 0.1), _pt(20, 10, clip=True)]
    assert power_tab.power_at_thd(pts, 0, 1.0) is None
    assert power_tab.power_at_thd(pts, 1, 1.0) == pytest.approx(14.14, abs=0.01)     # guard
    assert power_tab.power_below_start([_pt(10, 5, clip=True)], 0, 1.0) is None


def test_r24_06_an_upper_limit_is_no_crossing():
    pts = [_pt(0.01, 5, limit=True), _pt(1, 0.1), _pt(10, 3)]
    assert power_tab.power_at_thd(pts, 0, 1.0) == pytest.approx(power_tab.power_at_thd(
        pts[1:], 0, 1.0))
    assert power_tab.power_below_start(pts[:1], 0, 1.0) is None
    assert power_tab.power_below_start(pts[:1], 1, 1.0) == 0.01                      # guard
    assert power_tab.thd_unresolved(pts[:1], 0, 1.0)
    assert not power_tab.thd_unresolved(pts, 0, 1.0)
    # below the level, an upper limit is as good as a value
    assert power_tab.power_at_thd([_pt(1, 0.1, limit=True), _pt(10, 3)], 0, 1.0) is not None


@pytest.mark.parametrize("level", [0.1, 0.0001])
def test_r24_06_noise_does_not_end_the_ramp(app, fast, monkeypatch, level):
    """A clean sine in noise: 'THD level 0.1 % reached' at the first step, 10 mW of 5 W."""
    class Amp(f9.SeededAmp):
        def capture(self, should_stop=None):
            t = np.arange(self.n) / self.fs
            return [20 * self.amp * np.sin(2 * np.pi * self.f * t)
                    + self.rng.normal(0, 0.03, self.n) for _ in self.chs]
    w = _sweep("bandwidth", freqs=[997.0], level=level)
    pts, _status = f9._run(w, monkeypatch, Amp)
    assert pts[0]["ramp"][0]["thd"][0] > 0.1 and pts[0]["ramp"][0]["thd_limit"][0]
    assert max(pts[0]["reached"]) > 4.5 and "power" in pts[0]["reason"], pts[0]["reason"]
    assert pts[0]["pmax"] == [None, None] and pts[0]["below"] == [None, None]
    # below 0.1 % at the higher levels: really not reached; 0.0001 % is below the noise at all
    assert pts[0]["noise"] == [level < 0.01] * 2


# -------------------------------------------------------------------------------- B+ sag
class _Ranges:
    def __init__(self):
        self.r = [1.0, 1.0]

    def set_range(self, v, ch):
        self.r[ch] = float(min(x for x in RANGES if x >= v))
        return self.r[ch]


RANGES = [1, 2, 4, 8, 16, 32, 80]


@pytest.mark.parametrize("peak", [30.0, 200.0])
def test_r24_07_a_record_is_of_its_range(peak):
    d, caps = _Ranges(), []
    w = bplus.SagWorker.__new__(bplus.SagWorker)

    def cap(dev):
        caps.append(d.r[0])
        return np.clip(np.sin(np.arange(999.0)) * peak, -d.r[0], d.r[0]), np.zeros(999)
    w._cap = cap
    if peak > 80:
        with pytest.raises(bplus.SettingsError, match="largest range"):
            w._capture(d, 1.0, 1.0, RANGES, RANGES)
        return
    x1, _x2, r1, _r2 = w._capture(d, 1.0, 1.0, RANGES, RANGES)
    assert r1 == caps[-1] == 32 and x1.max() == pytest.approx(30, abs=0.01)


def test_r24_07_no_gain_from_a_clipped_record():
    d = _Ranges()
    d.r = [80.0, 80.0]
    w = bplus.SagWorker.__new__(bplus.SagWorker)
    w._applied, w._b_idle = 0.1, None
    w._wait, w._adopt = lambda s: None, lambda dev: False
    t = np.arange(4800) / 48e3
    w._cap = lambda dev: (np.clip(200 * np.sin(2 * np.pi * 1000 * t), -80, 80), np.zeros(4800))
    with pytest.raises(bplus.SettingsError, match="1:10 probe"):
        w._read_gain(d, 48e3, 1000.0, 80.0, RANGES, steady=False)


# --------------------------------------------------------------------------- feedback loop
def test_r24_08_stability_is_not_told_across_a_hole():
    f = np.geomspace(1, 2e6, 75)
    T = lg.LoopModel(feedback_db=18, c_load=0.1e-6, f_res=200e3, q_res=1.0).measured_t(f)
    whole = lg.margins(f, T)
    assert whole["stable"] is not None and not whole["hf"]["unseen"]                  # guard
    seen = 0
    for lo in np.geomspace(3e4, 1e6, 12):
        m = lg.margins(f, np.where((f > lo) & (f < 3 * lo), np.nan, T))
        if m["hf"]["unseen"] and not m["hf"]["unstable"]:
            seen += 1
            assert m["stable"] is None and m["encirclements"] is None, m["hf"]["verdict"]
    assert seen


def test_r24_08_a_hole_below_mid_band_leaves_the_cfb_search(monkeypatch):
    """The search judges the HF side: a hole at the LF side leaves it (guard)."""
    f = np.geomspace(0.3, 2e6, 160)
    m = lg.LoopModel(feedback_db=18)
    T = m.measured_t(f)
    lf = lg.margins(f, T)["lf"]
    at = lf["fc_hz"]
    T = np.where((f > at / 2) & (f < at * 2), np.nan, T)
    assert lg.margins(f, T)["lf"]["unseen"] and lg.margins(f, T)["stable"] is None
    s = lg.summary(lg.margins(f, T))
    assert s["unseen_lf"] and not s["unseen_hf"] and s["covered_hf"]


# ------------------------------------------------------------------- generator left on
def test_r24_09_another_hs3_does_not_clear_the_warning(monkeypatch):
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    a, b = _Gen(), _Gen()
    b.ok = True
    hs3_common.note_serial(a, 111)
    hs3_common.note_serial(b, 222)
    assert not hs3_common.generator_off(a) and hs3_common.generator_stuck()
    assert hs3_common.generator_off(b) and hs3_common.generator_stuck()
    a.ok = True
    assert hs3_common.generator_off(a) and not hs3_common.generator_stuck()


def test_r24_09_only_the_hs3_that_is_stuck_is_opened(monkeypatch):
    """The sequence's own try to switch it off opened the first HS3 in the list."""
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    opened, removed = [], []

    class Item:
        def __init__(self, serial):
            self.serial_number, self.gen = serial, _Gen()
            self.gen.ok = serial != 111 or bool(opened)

        def can_open(self, kind):
            return True

        def open_generator(self):
            opened.append(self.serial_number)
            self.gen.ok = True
            return self.gen

    class List(list):
        update = staticmethod(lambda: None)
        remove_device = staticmethod(removed.append)
    bad = _Gen()
    hs3_common.note_serial(bad, 111)
    assert not hs3_common.generator_off(bad)
    lt = SimpleNamespace(device_list=List([Item(222)]), DEVICETYPE_GENERATOR=4)
    monkeypatch.setitem(sys.modules, "libtiepie", lt)
    assert not hs3_common.try_off(hs3_common.open_stuck) and opened == []
    lt.device_list.append(Item(111))
    assert hs3_common.try_off(hs3_common.open_stuck)
    assert opened == [111] and removed == [111] and not hs3_common.generator_stuck()


def test_r24_10_the_analyzer_tells_of_it(app, monkeypatch, stuck):
    from diana import __main__ as dm, distortion_tab as dt, scope as ds
    o = ds.HS3Scope.__new__(ds.HS3Scope)
    o.gen, o.scp, o._amp_on, o.serial = _Gen(), None, None, None
    assert o.close() is False
    good = _Gen()
    good.ok = True
    o.gen = good
    assert o.close() is True
    _close(_Gen())                                       # on again, for the window

    # the worker says so last
    class Scope(ds.FakeScope):
        def open(self):
            raise dt.Aborted

        def close(self):
            return False
    monkeypatch.setattr(dt, "FakeScope", Scope)
    tab = dt.DistortionTab()
    tab.simulate.setChecked(True)
    said, asked = [], []
    tab.start_measurement() if hasattr(tab, "start_measurement") else tab.start()
    tab.worker.status.connect(said.append)
    until(app, lambda: not tab.worker or not tab.worker.isRunning(), 5.0)
    until(app, lambda: False, 0.1)
    assert "could not be switched off" in tab.status.text() + "".join(said)
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: asked.append(a[2])))
    e = QCloseEvent()
    dm.Window(tab).closeEvent(e)
    assert e.isAccepted() and len(asked) == 1 and "could not be switched off" in asked[0]


def test_r24_10_the_analyzer_on_its_own_reads_it_back(monkeypatch):
    """diana without the main program: its own switch-off always said it had worked."""
    import importlib.util
    from diana import scope as ds
    monkeypatch.setitem(sys.modules, "hs3_common", None)                 # ImportError
    spec = importlib.util.spec_from_file_location("diana.scope_alone", ds.__file__)
    alone = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "diana.scope_alone", alone)
    spec.loader.exec_module(alone)
    gen = _Gen()
    assert alone.generator_off(gen) is False and alone.generator_stuck()
    gen.ok = True
    assert alone.generator_off(gen) is True and not alone.generator_stuck()


class _Dev:
    """A driver whose generator does not switch off."""

    def __init__(self, *a, **k):
        self.gen, self.scp, self.serial, self.read = _Gen(), None, None, []

    def close(self):
        return hs3_common.close_instrument(self)

    def __getattr__(self, name):                     # anything else is a measurement
        if name.startswith("__"):
            raise AttributeError(name)
        raise RuntimeError("measured")


@pytest.mark.parametrize("what", ["fft", "bias", "drive", "step", "thump"])
def test_r24_11_no_measurement_with_a_generator_left_on(app, monkeypatch, stuck, what):
    c = SimpleNamespace(run=1, simulate=False, source="ext", channels=[0, 1], coupling_ac=False,
                        open_timeout=0.1, amplitude=1.0, gen_limit=1.0, range=8.0, mode=1,
                        load=8.0, f=1000.0, probes=(1.0, 1.0), motorboat=True, device="")
    mod, cls, dev = dict(
        fft=(thd_tab, "ThdWorker", "Hs3Backend"), bias=(balance_tab, "BiasWorker", "StepHS3"),
        drive=(drive_mode, "DriveWorker", "StepHS3"), step=(step_tab, "StepWorker", "StepHS3"),
        thump=(st, "ThumpWorker", None))[what]
    cls = getattr(mod, cls)
    monkeypatch.setattr(step_tab if dev is None else mod, dev or "StepHS3", _Dev)
    w = cls(c)
    fail, said = [], []
    w.failed.connect(fail.append)
    w.status.connect(said.append)
    w.run()
    assert fail and "could not be switched off" in fail[0], fail
    assert not any("switch the amplifier on" in s for s in said)


def _hw(trig, auto):
    calls = []
    hw = scope_tab.HwScope.__new__(scope_tab.HwScope)
    hw.scp = SimpleNamespace(sample_rate=1e5, is_running=False, is_data_ready=False,
                             start=lambda: calls.append("start"), stop=lambda: None,
                             trigger=SimpleNamespace(timeout=0.1 if auto else -1.0))
    hw.n = hw.n_hw = 1000
    hw.trig_on, hw.s, hw.k = trig, SimpleNamespace(trig_auto=auto), (1.0, 1.0)
    return hw


@pytest.mark.parametrize("trig, auto", [(False, True), (True, True), (True, False)])
def test_r24_12_an_oscilloscope_capture_that_never_ends(monkeypatch, trig, auto):
    monkeypatch.setattr(scope_tab, "CAPTURE_GRACE_S", 0.05, raising=False)
    hw = _hw(trig, auto)
    t0 = time.monotonic()

    def abort():
        return time.monotonic() - t0 > 0.6
    if trig and not auto:                            # Normal: a trigger may come at any time
        assert hw.capture(abort) is None and time.monotonic() - t0 > 0.6              # guard
        return
    with pytest.raises(RuntimeError, match="delivered no data"):
        hw.capture(abort)


# ------------------------------------------------------------------------------ sequence
def _thump_tab(tmp_path, monkeypatch, others=(), owner=None):
    asked, warned, off = [], [], []
    s = _sequence([st.STEPS[0]], tmp_path, amp=_WTab("Done"))
    s._active = False
    s.main._measuring_tabs = lambda: list(others)
    lock = SimpleNamespace(owner=owner)

    def acquire(name):
        if lock.owner not in (None, name):
            return False
        lock.owner = name
        return True
    lock.try_acquire = acquire
    lock.release = lambda name: setattr(lock, "owner", None)
    s.busy = lock
    monkeypatch.setattr(st.QMessageBox, "exec",
                        lambda b: asked.append(b.text()) or QMessageBox.Cancel)
    monkeypatch.setattr(st.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: warned.append(a[2])))
    s.simulate.setChecked(False)
    return s, asked, warned, lock, off


@pytest.mark.parametrize("case", ["free", "running", "locked", "stuck"])
def test_r24_03_no_wiring_message_for_a_thump_in_use(app, tmp_path, monkeypatch, request, case):
    """The message (outputs to CH1 / CH2) came first, then 'in use'."""
    if case == "stuck":
        request.getfixturevalue("stuck")
        monkeypatch.setattr(st, "_open_hs3", _Dev)
    run = _WTab("Done")
    run.running = True
    s, asked, warned, lock, _ = _thump_tab(tmp_path, monkeypatch,
                                           [run] if case == "running" else [],
                                           "FFT / THD" if case == "locked" else None)
    s.record_thump()
    assert s.thump_worker is None
    if case == "free":
        assert len(asked) == 1 and not warned
    else:
        assert not asked and len(warned) == 1
        assert {"running": "Another measurement", "locked": "FFT / THD",
                "stuck": "could not be switched off"}[case] in warned[0]
    assert lock.owner == ("FFT / THD" if case == "locked" else None)       # not kept
    s.deleteLater()


@pytest.mark.parametrize("sim", [True, False])
def test_r24_04_wiring_of_a_simulated_sequence(app, tmp_path, monkeypatch, sim):
    asked = []
    monkeypatch.setattr(st.QMessageBox, "exec", lambda b: asked.append(b.text()))
    s = _sequence([st.STEPS[0]], tmp_path, amp=_WTab("Done"))
    s._sim = sim
    del s._ask_wiring                                # the tab's own again
    s._ask_wiring("Gain", st.WIRING["stereo"])
    assert ("nothing to connect" in asked[0]) == sim
    assert ("Connect this" in asked[0]) == (not sim) and "T-piece" in asked[0]
    s.deleteLater()


def test_r24_13_each_step_says_its_own_test_power(app, tmp_path, monkeypatch):
    by = {q[0]: q for q in st.STEPS}
    s = _sequence([by["thd_f"], by["imd"], by["hum"]], tmp_path)
    s.setup = _Setup(maxp=20.0)
    s._test_power = s._power0 = 10.0
    s._stamp = __import__("datetime").datetime(2026, 1, 1)
    s._setup0 = s._setup_last = s._setup_now()
    del s._write_report
    s._step_power = 10.0
    s._record(by["thd_f"], "done", "Done", 1.0)
    s._step_power = 10.0
    s.setup.maxp = 5.0                               # lowered while IMD runs
    s.update_from_setup()
    s._record(by["imd"], "done", "Done", 1.0)
    s._record(by["hum"], "done", "Done", 1.0)
    s.setup.maxp = 20.0
    s.update_from_setup()
    assert s._test_power == 5.0                      # never raised again (guard)
    h = s._report_html()
    assert "test power 10 W, lowered to 5 W" in h
    parts = h.split("<h2>")[1:]
    assert "Test power</i>: 10 W</p>" in parts[0]
    assert "Test power</i>: 10 W, lowered to 5 W" in parts[1]
    assert "Test power" not in parts[2]
    s._write_report()
    rows = list(csv.reader(open(tmp_path / "summary.csv", encoding="utf-8")))
    i = next(k for k, r in enumerate(rows) if r and r[0] == "step")
    a, b = (rows[i].index(n) for n in ("test_power_w", "test_power_end_w"))
    assert [(r[a], r[b]) for r in rows[i + 1:i + 4]] == [("10.0", "10.0"), ("10.0", "5.0"),
                                                        ("", "")]
    s.deleteLater()


def test_r24_13_the_running_step_keeps_its_power(app, tmp_path):
    by = {q[0]: q for q in st.STEPS}
    tab = _WTab("Done")
    s = _sequence([by["thd_f"], by["hum"]], tmp_path, freq=tab, hum=_WTab("Done"))
    s._test_power = 7.0
    try:
        s._next()
        assert tab.started and s._step_power == 7.0
    finally:
        s._poll.stop()
        s.deleteLater()


# --------------------------------------------------------------------------------- files
ROWS3 = "".join(f"{100 * i} {2 * i} -42\n" for i in range(1, 60))


@pytest.mark.parametrize("head, col", [
    ("Frequency (Hz) Level (W) Level (dB)", -42), ("Frequency (Hz) Level (dB) Level (W)", 2),
    ("Frequency [Hz] Amplitude [V] Level [dBV]", -42)])
def test_r24_14_the_column_in_db(tmp_path, head, col):
    assert spectrum_csv.load(_file(tmp_path, head + "\n" + ROWS3))["dbv"][0] == col


def test_r24_14_watts_first_without_brackets_after(tmp_path):
    with pytest.raises(ValueError, match="needs them in dB"):
        spectrum_csv.load(_file(tmp_path, "Frequency (Hz) Level (W) Level dB\n" + ROWS3))


@pytest.mark.parametrize("sep", [",", " "])
@pytest.mark.parametrize("unit, db", [("dBu", -2.218), ("dBmV", -60), ("dBµV", -120),
                                      ("dBuV", -120), ("dBV", 0), ("dB", 0), ("dBFS", 0)])
def test_r24_14_units_in_db(tmp_path, unit, db, sep):
    rows = "".join(f"{100 * i}{sep}-40\n" for i in range(1, 60))
    d = spectrum_csv.load(_file(tmp_path, f"Frequency (Hz){sep}Level ({unit})\n{rows}"))
    assert d["dbv"][0] == pytest.approx(-40 + db, abs=0.001)
    assert d["v1_dbv"] == pytest.approx(-40 + db, abs=0.001)


@pytest.mark.parametrize("ref", [False, True])
def test_r24_15_imd_export_marks_a_clipped_input(app, tmp_path, monkeypatch, ref):
    fast_time(monkeypatch)
    w = imd_tab.ImdWorker(imd_cfg(reference=ref))
    res, fail, _st = step_run(w)
    assert res and not fail
    tab = imd_tab.ImdTab()
    r = dict(res[-1], reference=ref, sweep=False, level=(0.1, 20.0, 0.1), points=[])
    r["chans"][0]["clip"], r["chans"][1]["clip"] = True, False
    out = str(tmp_path / "imd.csv")
    monkeypatch.setattr(settings_store, "default_folder", lambda *a: str(tmp_path))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (out, "")))
    tab.last = tab.result = r
    tab.save_csv()
    rows = list(csv.reader(open(out, encoding="utf-8")))
    i = next(k for k, q in enumerate(rows) if q[:2] == ["channel", "result"])
    assert rows[i][-1] == "input_clipped"
    by = {q[0]: q[-1] for q in rows[i + 1:] if q}
    assert list(by.values()) == ["yes", "yes" if ref else "no"]
    tab.deleteLater()
