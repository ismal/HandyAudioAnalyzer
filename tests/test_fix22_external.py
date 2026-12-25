"""An external review (25 Dec 2026), 17 points, 15 of them fixed: dynamic headroom (5, 6), the
test sequence (3, 4, 11 to 13), generator switch-off (1, 2), Bode (9, 10), IMD (8), the FFT
reference (14) and saved files (15, 16).

Simulate, fake tabs and a fake generator: the HS3 is never opened, nothing goes to Documents.
Tests marked "guard" also pass on the program before the fixes."""

import errno
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

import bode_cal                                                   # noqa: E402
import bode_hs3                                                   # noqa: E402
import headroom                                                   # noqa: E402
import headroom_analysis as ha                                    # noqa: E402
import hs3_common                                                 # noqa: E402
import imd_tab                                                    # noqa: E402
import scope_tab                                                  # noqa: E402
import sequence_tab as st                                         # noqa: E402
import settings_store                                             # noqa: E402
import spectrum_csv                                               # noqa: E402
import tiepie_gui                                                 # noqa: E402
from test_fix19_shell import (                                    # noqa: E402, F401
    LT, _Gen, _Hw, _mp, _sequence, _settings, _Setup, _Tab, _tick, app, dialogs, until, win)


# ======================================================================= dynamic headroom
def _headroom(**kw):
    cfg = dict(run=1, mode=1, f=1000.0, channels=[0, 1], thr=3.0, lengths=False, load=8.0,
               max_power=15.0, gen_limit=12.0, simulate=True, probes=(1.0, 1.0))
    w = headroom.HeadroomWorker(SimpleNamespace(**{**cfg, **kw}))
    out = SimpleNamespace(w=w, res=[], fail=[], status=[])
    w.result.connect(out.res.append)
    w.failed.connect(out.fail.append)
    w.status.connect(out.status.append)
    return out


@pytest.mark.parametrize("at", [1, 8, 18])
def test_p5_a_changed_load_ends_the_headroom_run(monkeypatch, at):
    """Load 8 -> 4 ohm on the Amplifier tab during record `at`: the continuous power stayed
    the one into 8 ohm and the bursts were worked out into 4: 4.1 dB for 1.1 dB."""
    n, base = [0], headroom.SimHeadroom

    class Sim(base):
        def acquire(self, fs, k):
            r = super().acquire(fs, k)
            n[0] += 1
            if n[0] == at:
                out.w.set_limits(load=4.0)
            return r
    monkeypatch.setattr(headroom, "SimHeadroom", Sim)
    out = _headroom()
    out.w.run()
    assert out.fail == [] and n[0] == at                 # no record more
    assert out.status[-1].startswith("Done") and "⚠ load changed from 8 Ω to 4 Ω" in out.status[-1]
    for r in out.res:
        assert r["load"] == 8.0
        for s in r["stages"]:
            for p in s["points"]:
                for d in p["ch"].values():
                    assert d["p"] == pytest.approx(d["v1"] ** 2 / 16)


def test_p5_guard_the_same_load_goes_on():
    out = _headroom()
    out.w.result.connect(lambda r: out.w.set_limits(load=8.0, max_power=15.0, gen_limit=12.0))
    out.w.run()
    assert out.status[-1] == "Done" and out.res[-1]["stages"][-1]["done"]


@pytest.mark.parametrize("f", [2700.0, 4000.0])
def test_p6_every_stage_on_the_same_harmonics(monkeypatch, f):
    """A supply that does not sag clips at the same power however long the burst. At 4 kHz the
    200 ms bursts (48.8 kSa/s) were judged on H2 to H5, the rest on H2 to H10; the images of
    the generator's steps (131 kSa/s then) read as 4 % THD on top."""
    monkeypatch.setitem(headroom.SAG, "sigma", 0.0)
    out = _headroom(f=f, lengths=True, channels=[0], thr=1.0)
    out.w.run()
    assert out.fail == []
    p = {s["key"]: s["p_thr"][0] for s in out.res[-1]["stages"]}
    assert set(p) == {"cont", 20, 50, 100, 200} and all(p.values()), p
    assert max(p.values()) / min(p.values()) < 1.02, p


@pytest.mark.parametrize("ms", ha.BURSTS_MS)
def test_p6_a_perfect_amplifier_has_no_distortion(ms):
    """The HS3's steps, any tone of the range: up to 5 % THD at 200 ms, 0.2 % at 100 ms."""
    import step_analysis as sa
    rng = np.random.default_rng(ms)
    fa, fs = ha.awg_rate(ms / 1000, headroom.N_BUF), ha.scope_rate(ms / 1000, headroom.N_REC)
    for f in (500.0, 1000.0, 1800.0, 2700.0, 3300.0, 4000.0, 4100.0, 5000.0):
        w = _headroom(f=f, lengths=True).w
        tone = getattr(w, "_tone", f)
        assert abs(tone / f - 1) <= 0.0301 and (f > 1000 or tone == f)
        buf, fn, nb = sa.burst_buffer(headroom.N_BUF, fa, tone, ms / 1000, ha.QUIET_REL)
        t = rng.uniform(0, 2) + np.arange(headroom.N_REC) / fs
        x = buf[(t * fa).astype(np.int64) % headroom.N_BUF]
        more = (w._n_harm, fa) if hasattr(w, "_n_harm") else ()
        assert ha.burst_point(x, fs, fn, nb / fa, *more)["thd"] < 0.04, f


def test_p6_common_harmonics():
    n = getattr(ha, "common_harmonics", None)
    assert n is not None
    assert n(1000.0, [97656.25, 48828.125]) == 10          # as before at 1 kHz
    assert n(4000.0, [97656.25]) == 10 and n(4000.0, [97656.25, 48828.125]) == 5
    assert n(5000.0, [48828.125]) == 4                     # H3 is always there
    for f in np.geomspace(500, 5000, 200):
        k = n(f, [97656.25, 48828.125])
        assert k == 10 or (k + 1) * f > 0.449 * 48828.125
        assert k * f < 0.45 * 48828.125


# ======================================================================= test sequence
def test_p3_clipped_bode_points_stop_the_sequence(app, win, monkeypatch, tmp_path):
    """The manual: a clipped input stops the sequence. The Bode tab says '2 point(s) clipped',
    which was not among the words looked for: the next step drove the amplifier on."""
    b = win.bode
    old = b.results[:], b.raw_results[:], b.status.text()
    s = _sequence([st.STEPS[1], st.STEPS[2]], tmp_path, bode=b, freq=_Tab())
    s._record = lambda *a, **k: None
    try:
        for clip, stops in ((True, True), (False, False)):
            b.results[:] = [dict(freq_hz=f, gain_db=0.0, phase_deg=0.0, clip_ch1=False,
                                 clip_ch2=clip) for f in (1e3, 2e3)]
            b.raw_results[:] = b.results
            b.status.setText("Done")
            b._on_finished()
            s._i, s._stopping, s._t_step = 0, False, 0.0
            monkeypatch.setattr(s, "_next", lambda: None, raising=False)
            s._poll_step()
            assert s._stopping is stops, b.status.text()
    finally:
        b.results[:], b.raw_results[:] = old[:2]
        b.status.setText(old[2])
        b.save_btn.setEnabled(bool(old[0]))
        s._poll.stop()
        s.deleteLater()


def test_p4_only_the_sequences_own_step_runs_on(win, monkeypatch):
    """While a sequence runs, a measurement started by hand on another tab ran on after that
    tab was left (an overdrive test, unattended)."""
    s, stopped = win.seq, []
    for name in ("imd", "step"):
        t = getattr(win, name)
        monkeypatch.setattr(t, "is_running", lambda: True, raising=False)
        monkeypatch.setattr(t, "stop", lambda n=name: stopped.append(n), raising=False)
    monkeypatch.setattr(win.imd, "worker", object())
    monkeypatch.setattr(s, "_worker", win.imd.worker, raising=False)
    monkeypatch.setattr(s, "_queue", [x for x in st.STEPS if x[0] == "imd"])
    monkeypatch.setattr(s, "_i", 0)
    try:
        monkeypatch.setattr(s, "_active", True)
        win.tabs.setCurrentWidget(win.step)
        win.tabs.setCurrentWidget(win.bode)
        assert stopped == ["step"]                       # the IMD step runs on
        s._active = False
        win.tabs.setCurrentWidget(win.imd)
        stopped.clear()
        win.tabs.setCurrentWidget(win.bode)
        assert sorted(stopped) == ["imd", "step"]
    finally:
        monkeypatch.undo()
        win.tabs.setCurrentWidget(win.bode)


class _WTab(_Tab):
    """With a worker of its own for every start, as the real tabs."""

    def start(self):
        super().start()
        self.worker = object()

    start_sweep = start


@pytest.mark.parametrize("ended", [False, True])
def test_p11_a_measurement_started_by_hand_is_not_recorded(app, tmp_path, ended):
    """The step is stopped on its tab (or has ended) and another run started there before the
    sequence looked: that one's result went into the report as the step's."""
    bode, freq = _WTab("Done"), _WTab()
    s = _sequence([st.STEPS[1], st.STEPS[2]], tmp_path, bode=bode, freq=freq)
    try:
        s._next()
        bode.running = False
        if ended:
            _tick(s)
        bode.start()                                     # by hand
        _tick(s)
        bode.running = False
        bode.finished()
        for _ in range(2):
            if s._poll.isActive():
                _tick(s)
        assert until(app, lambda: not s._active or freq.started)
        assert [r["state"] for r in s._records] == ["failed"], s._records
        assert "started by hand" in s._records[0]["status"] and not s._records[0]["html"]
        assert freq.started == 0
    finally:
        s._poll.stop()
        s.deleteLater()


def test_p11_a_tab_measuring_already_is_not_taken_for_the_step(app, tmp_path):
    tab = _WTab()
    tab.start()
    s = _sequence([st.STEPS[2]], tmp_path, freq=tab)
    try:
        s._next()
        assert until(app, lambda: not s._active or s._poll.isActive())
        assert not s._active and tab.started == 1
        assert [r["state"] for r in s._records] == ["failed"]
    finally:
        s._poll.stop()
        s.deleteLater()


def test_p12_the_pause_of_a_stopped_sequence_does_not_start_a_step(app, tmp_path):
    """Stop in the 0.3 s between two steps, and Start at once: the call left from the first
    sequence went through the second one as well."""
    bode, freq = _Tab(), _Tab()
    s = _sequence([st.STEPS[1], st.STEPS[2]], tmp_path, bode=bode, freq=freq)
    asked = []
    s._ask_wiring = lambda *a: asked.append(1) or "continue"
    try:
        s._next()
        bode.running = False
        _tick(s)
        bode.finished()
        _tick(s)                                         # the pause begins
        s.stop()
        assert until(app, lambda: not s._active)
        for x, cb in zip(st.STEPS, s.steps):
            cb.setChecked(x[0] in ("bode", "thd_f"))
        s._ask_wiring = lambda *a: (asked.append(1), until(app, lambda: False, 0.5),
                                    "stop")[-1]          # the box stays open for 0.5 s
        s.start()
        assert until(app, lambda: not s._active)
        until(app, lambda: False, 0.4)
        assert len(asked) == 1
    finally:
        s._poll.stop()
        s.deleteLater()


def test_p13_thump_keeps_the_amplifier_it_was_recorded_from(app, tmp_path):
    """Named at its end the thump went to the amplifier typed in meanwhile; and the report's
    table gave a peak power without the load."""
    s = _sequence([st.STEPS[0]], tmp_path, amp=_Tab())
    s._active = False
    s.setup = _Setup(load=4.0, name="First")
    try:
        s.simulate.setChecked(True)
        s.record_thump()
        s.setup.name = "Second"
        assert until(app, lambda: s.thump is not None and not s.is_running())
        assert s.thump["device"] == "First"
        assert "into 4 Ω" in s._thump_html()
    finally:
        s._poll.stop()
        s.deleteLater()


# ======================================================================= generator off
class _Stuck(_Gen):
    """A generator that ignores the first `n` tries to stop it and to disable its output."""

    def __init__(self, n):
        super().__init__()
        self.__dict__["n"], self.__dict__["_en"] = n, False

    @property
    def output_enable(self):
        return self._en

    @output_enable.setter
    def output_enable(self, v):
        if not v and self.__dict__.get("n", 0) > 0 and self.__dict__.get("is_running"):
            self.n -= 1
            raise RuntimeError("UnsuccessfulError")
        self.__dict__["_en"] = v

    def stop(self):
        if self.n > 0:
            raise RuntimeError("UnsuccessfulError")
        super().stop()


def _running(n):
    gen = _Stuck(n)
    gen.output_enable, gen.is_running, gen._amp = True, True, 1.0
    return gen


@pytest.mark.parametrize("n, off", [(0, True), (1, True), (2, True), (99, False)])
def test_p2_generator_off_tells_whether_it_is_off(n, off):
    gen = _running(n)
    assert hs3_common.generator_off(gen, ramp=False) is off
    assert (gen.level == 0.0) is off


def test_p2_close_instrument_tells_too():
    assert hs3_common.close_instrument(SimpleNamespace(gen=_running(99), scp=None)) is False
    assert hs3_common.close_instrument(SimpleNamespace(gen=_running(0), scp=None)) is True


def test_p2_no_hum_measurement_with_the_tone_on():
    """Hum, taps and B+ measure without a test signal: refused, and the HS3 let go."""
    obj = SimpleNamespace(gen=_running(99), scp=None)
    with pytest.raises(RuntimeError, match="could not be switched off"):
        hs3_common.no_test_signal(obj)
    assert obj.gen is None


def test_p2_oscilloscope_keeps_trying_and_warns(app, win, monkeypatch):
    """Stop Generator failed: the tab said nothing and the generator was taken for off."""
    gen = _Stuck(0)
    monkeypatch.setattr(_Hw, "gen0", gen)
    monkeypatch.setattr(scope_tab, "HwScope", _Hw)
    monkeypatch.setattr(scope_tab, "STUCK_RETRY", 0.05, raising=False)
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    states = []
    w = scope_tab.ScopeWorker(_settings("Sine", offset=0.0, amp=1.0))
    w.gen_state.connect(states.append)
    w.start()
    try:
        assert until(app, lambda: gen.level > 0)
        gen.n = 6                                        # two rounds of three tries
        w.update_settings(_settings("Sine", offset=0.0, amp=1.0, on=False))
        assert until(app, lambda: gen.level == 0.0, 5.0), "never tried again"
        assert until(app, lambda: len(states) > 1 and states[-1] == dict(on=False), 5.0)
        assert states[1].get("stuck")
    finally:
        w.stop()
        assert w.wait(10000)
    t = win.scope
    monkeypatch.setattr(t, "_stale_sender", lambda: False, raising=False)
    t._on_gen_state(dict(on=False, stuck=True))
    assert "could not be switched off" in t.gen_actual.text()
    t._on_gen_state(dict(on=False))
    assert t.gen_actual.text() == ""


def test_p2_oscilloscope_warns_when_it_closed_with_the_generator_on(win):
    t = win.scope
    t.worker = SimpleNamespace(isRunning=lambda: False, single=False, stuck=True)
    try:
        t._on_worker_finished()
        assert "could not be switched off" in t.status.text() and t._status_is_error()
        assert "could not be switched off" in t.gen_actual.text()
    finally:
        t.worker = None
        t.gen_actual.setText("")
        t._set_status("Stopped")


# ======================================================================= Bode
@pytest.mark.parametrize("fails", ["set_range", "start_generator"])
def test_p1_command_line_sweep_closes_after_a_failed_start(fails):
    """A generator that started and then failed kept driving the amplifier: only the points
    themselves were guarded."""
    dev = bode_hs3.Simulated()
    closed = []
    dev.close = lambda: closed.append(1)

    def fail(*a, **k):
        raise RuntimeError("driver")
    setattr(dev, fails, fail)
    args = SimpleNamespace(fstart=100.0, fstop=1000.0, points=2, amplitude=1.0, resolution=12)
    with pytest.raises(RuntimeError, match="driver"):
        bode_hs3.sweep(dev, args)
    assert closed == [1]


@pytest.mark.parametrize("bits, f", [(16, 97655.76), (16, 97610.0), (14, 1562400.0)])
def test_p9_stereo_point_at_a_rate_too_low_for_it(bits, f):
    """Just below half the highest rate the only clear rate is up to 128 times lower: the
    point was measured there, with a random phase."""
    dev = bode_hs3.Simulated(resolution=bits)
    dev.rate_grid = True
    dev.set_generator_trigger(True)
    args = SimpleNamespace(record_length=10000, periods=20, mode="stereo", averages=1,
                           mains=50.0, amplitude=1.0)
    rate = bode_hs3.point_rate(dev, f, args)
    assert rate < 2 * f <= dev.sample_rate_max
    ranges = [dev.set_range(0, 8), dev.set_range(1, 8)]
    f = dev.start_generator(f, 1.0) or f
    with pytest.raises(RuntimeError, match="half the sample rate"):
        bode_hs3.measure_point(dev, f, args, ranges)
    cfg = SimpleNamespace(resolution=bits, record_length=10000, periods=20, freqs=[1e3, f],
                          mode="stereo")
    assert tiepie_gui.BodeTab._singular_frequency(cfg) == f          # refused at Start
    cfg.mode = "transfer"                                            # guard: a ratio, fine
    assert tiepie_gui.BodeTab._singular_frequency(cfg) is None


def test_p9_guard_the_rest_of_the_stereo_band():
    for bits, top in ((16, 97.5e3), (14, 1.5615e6), (12, 2e6)):
        cfg = SimpleNamespace(resolution=bits, record_length=10000, periods=20, mode="stereo",
                              freqs=list(np.geomspace(1.0, top, 400)))
        assert tiepie_gui.BodeTab._singular_frequency(cfg) is None


def _cal_points(**bad):
    pts = [dict(freq_hz=f, gain_db=0.1, phase_deg=-f / 1e4, gain2_db=0.1, phase2_deg=-f / 1e4)
           for f in (1e3, 1e4, 1e5, 1e6)]
    pts[2].update(bad)
    return pts


@pytest.mark.parametrize("key", ["gain_db", "phase_deg", "phase2_deg"])
@pytest.mark.parametrize("value", [math.nan, math.inf, ""])
def test_p10_calibration_with_a_value_that_is_no_number(tmp_path, key, value):
    """One phase without a value made the phase of every corrected sweep 'nan'."""
    with pytest.raises(ValueError, match="at 100 kHz is no number"):
        bode_cal.Calibration("stereo", _cal_points(**{key: value}), 1.0, 12)
    good = bode_cal.Calibration("stereo", _cal_points(), 1.0, 12)
    path = str(tmp_path / "c.csv")
    good.points[2][key] = value
    good.save(path)
    with pytest.raises(ValueError, match="is no number"):
        bode_cal.Calibration.load(path)


# ======================================================================= IMD
def _imd_sweep(monkeypatch, levels, noise):
    class Noisy(imd_tab.SimImd):
        """The clean simulated amplifier in a noisy room."""

        def acquire(self, fs, n):
            fs, a, b = super().acquire(fs, n)
            return fs, a + self.rs.normal(0, noise, n), b + self.rs.normal(0, noise, n)

        rs = np.random.default_rng(3)
    monkeypatch.setattr(imd_tab, "SimImd", Noisy)
    w = imd_tab.ImdWorker(SimpleNamespace(
        run=1, method="smpte", reference=False, power=levels[0], max_power=15.0, load=8.0,
        gen_limit=12.0, averages=2, repeat=False, sweep=True, levels=levels, mains=50.0,
        simulate=True))
    res, status, fail = [], [], []
    w.result.connect(res.append)
    w.status.connect(status.append)
    w.failed.connect(fail.append)
    w.run()
    assert fail == []
    return [r["level_index"] for r in res], status[-1]


def test_p8_upper_limits_do_not_end_the_power_sweep(monkeypatch):
    """Two averages: 27 standard errors stand in for a product in the noise. The sweep took
    these upper limits for distortion and ended 'past clipping' at its lowest level."""
    done, status = _imd_sweep(monkeypatch, [1e-3, 2e-3, 4e-3], 5e-3)
    assert done == [0, 1, 2] and "past clipping" not in status, status


def test_p8_guard_a_clipping_amplifier_ends_it(monkeypatch):
    done, status = _imd_sweep(monkeypatch, [1.0, 8.0, 12.0], 1e-4)
    assert done == [0, 1] and "past clipping" in status, status


# ======================================================================= files
def _reference(tmp_path, f0, strong=20e3):
    n, fs = 8192, 96000.0
    f = np.arange(1, n // 2 + 1) * fs / n
    dbv = np.full(len(f), -110.0)
    dbv[np.argmin(abs(f - f0))] = -20.0
    dbv[np.argmin(abs(f - strong))] = -10.0
    p = str(tmp_path / "r.csv")
    spectrum_csv.save(dict(f=f, dbv=dbv, f0=f0, v1_dbv=-20.0, fs=fs, n=n, df=fs / n, enbw=2.632,
                           window="bh7", ch=0, simulate=True, stored="2026-12-25 10:00:00",
                           dut=[]), p)
    return p


@pytest.mark.parametrize("f0", [23.4375, 23.438, 23.5, 20.0])
def test_p14_low_fundamental_below_a_stronger_line(tmp_path, f0):
    """A tone at 23.4 Hz and a stronger line at 1000 times that: loaded as 23.4 kHz."""
    assert spectrum_csv.load(_reference(tmp_path, f0, 1e3 * f0))["f0"] == f0


@pytest.mark.parametrize("text, f0", [("1.500", 1500.0), ("23,438", 23437.5)])
def test_p14_guard_grouped_thousands(tmp_path, text, f0):
    p = _reference(tmp_path, f0, 5e3)
    t = open(p, encoding="utf-8").read()
    assert repr(f0) in t
    head, tail = t.split("frequency_hz", 1)
    cell = f'"{text}"' if "," in text else text
    with open(p, "w", encoding="utf-8", newline="") as fh:
        fh.write(head.replace(repr(f0), cell) + "frequency_hz" + tail)
    assert spectrum_csv.load(p)["f0"] == pytest.approx(f0, rel=1e-3)


@pytest.fixture
def refused(monkeypatch):
    def no(a, b):
        raise PermissionError(errno.EACCES, "Access is denied", a, 5, b)
    monkeypatch.setattr(os, "replace", no)


class _Full:
    """A file on a disk that is full after 4 bytes."""

    def __init__(self, fh):
        self.fh = fh

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.fh.close()

    def write(self, data):
        self.fh.write(data[:4])
        self.fh.flush()
        raise OSError(errno.ENOSPC, "No space left on device")


def test_p15_the_new_file_stays_when_the_old_one_is_half_written(tmp_path, monkeypatch, refused):
    """The old file cannot be replaced, is written over and that fails half way: the complete
    new one was then deleted, and nothing was left of either."""
    import builtins
    import shutil
    path = tmp_path / "s.xml"
    path.write_bytes(b"old content")

    def opened(f, mode="r", *a, **k):
        fh = builtins.open(f, mode, *a, **k)
        return _Full(fh) if str(f) == str(path) and mode != "rb" else fh

    def copyfile(a, b):                                  # (the program before the fix)
        with opened(b, "wb") as fh:
            fh.write(builtins.open(a, "rb").read())
    monkeypatch.setattr(shutil, "copyfile", copyfile)
    monkeypatch.setattr(settings_store, "open", opened, raising=False)
    with pytest.raises(OSError) as e:
        settings_store.write_whole(str(path), lambda f: open(f, "wb").write(b"new content"))
    left = [p for p in tmp_path.iterdir() if p != path]
    assert len(left) == 1 and left[0].read_bytes() == b"new content"
    assert left[0].name in str(e.value) and "s.xml" in str(e.value)


@pytest.mark.parametrize("new", [b"new", b"new content, longer than the old one"])
def test_p15_guard_written_over_when_it_cannot_be_replaced(tmp_path, refused, new):
    path = tmp_path / "s.xml"
    path.write_bytes(b"old content")
    settings_store.write_whole(str(path), lambda f: open(f, "wb").write(new))
    assert path.read_bytes() == new and [p.name for p in tmp_path.iterdir()] == ["s.xml"]


def test_p16_distortion_csv_not_half_written(tmp_path, monkeypatch):
    """Promised, but the old file was opened, and so emptied, before the new one was on disk."""
    import builtins

    from diana import runner as R
    from diana.scope import FakeScope
    run = R.Runner(FakeScope(seed=5))
    run.begin(R.AnaSettings(K=9, N=4096, band=20000.0))
    for _ in range(6):
        run.scope.start()
        run.process(run.scope.fetch())
    r = run.results()
    path = tmp_path / "x.csv"
    R.export_csv(r, str(path))
    good = path.read_bytes()
    assert good.startswith(b"#") or b"THD_dB" in good

    class Full:
        def __init__(self, fh):
            self.fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.fh.close()

        def write(self, text):
            self.fh.write(text[:50])
            raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(R, "open", lambda *a, **k: Full(builtins.open(*a, **k)), raising=False)
    with pytest.raises(OSError):
        R.export_csv(r, str(path))
    assert path.read_bytes() == good
    assert [p.name for p in tmp_path.iterdir()] == ["x.csv"]
