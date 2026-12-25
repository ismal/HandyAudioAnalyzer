"""Second external review (R23-01 … R23-17, on 1ae31fc).

R23-01  no further step after a generator that could not be switched off.
R23-02  no wiring message while another measurement runs.
R23-03  more power than allowed ends the THD vs power run and the sequence.
R23-04  the distortion analyzer does not measure 'generator off' with it on.
R23-05  a capture that never ends stops with a message.
R23-06  points that clipped the HS3's input give no headroom.
R23-07  a load changed between two reads is refused as well.
R23-08  IMD sweep: the reference input clipping ends it.
R23-09  nothing is drawn across a wide part without valid points.
R23-10  levels in volts are refused in files separated by spaces as well.
R23-11  the report keeps the device it was started for.
R23-12  command-line Bode tells of a failed switch-off.
R23-13  the analyzer's own window stays open while it measures.
R23-14  a second save keeps the recovery file of the first.
R23-15  another program's frequency_hz,level_dbv file is read.
R23-17  the offscreen tests have fonts.

"Guard" tests passed before the change too. Simulated devices only, no HS3.
"""
import errno
import math
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from test_fix19_shell import (                                    # noqa: F401
    _Setup, _mp, _sequence, _tick, app, until)
from test_fix22_external import _WTab
from test_review22_shell_fft import _Gen, _close
import test_fix9_power_freq as f9
from test_fix9_imd import _cfg as imd_cfg, _run_worker, fast_time
from test_headroom import _cfg as hr_cfg
from test_review22_loop import M, _load, _points, _show, quick, tab              # noqa: F401
import bode_hs3
import drive_mode
import headroom as hr
import headroom_analysis as ha
import hs3_common
import imd_tab
import loop_gain as lg
import power_tab
import sequence_tab as st
import settings_store
import spectrum_csv


# ------------------------------------------------------------------- the sequence
def _run_first(app, s, first, done):
    s._next()
    first.running = False
    first.finished()
    for _ in range(3):
        if s._poll.isActive():
            _tick(s)
    until(app, done, 3.0)


def _two(tmp_path, a, b):
    x, y = _WTab("Done"), _WTab("Done")
    return x, y, _sequence([a, b], tmp_path, **{a[3]: x, b[3]: y})


@pytest.mark.parametrize("stuck", [True, False])
def test_r23_01_no_step_after_a_generator_that_stays_on(app, tmp_path, monkeypatch, stuck):
    now = []
    monkeypatch.setattr(st, "generator_stuck", lambda: bool(now))
    x, y, s = _two(tmp_path, st.STEPS[1], st.STEPS[2])          # the same wiring
    try:
        s._next()
        if stuck:
            now.append(1)
        x.running = False
        x.finished()
        for _ in range(3):
            if s._poll.isActive():
                _tick(s)
        until(app, lambda: not s._active or y.started, 3.0)
        assert y.started == (0 if stuck else 1)
        assert s._records[0]["state"] == ("failed" if stuck else "done")
        if stuck:
            assert "could not be switched off" in s._records[0]["status"]
    finally:
        s._poll.stop()
        s.deleteLater()


def test_r23_02_the_wiring_waits_for_another_measurement(app, tmp_path):
    a = st.STEPS[1]
    b = next(q for q in st.STEPS if q[2] != a[2])
    x, y, s = _two(tmp_path, a, b)
    other = _WTab("Done")
    other.running = True
    s.main._measuring_tabs = lambda: [x, y, other]
    asked = []
    s._ask_wiring = lambda *k: asked.append(other.running) or "continue"
    try:
        _run_first(app, s, x, lambda: asked)
        assert not asked and s._active and "Waiting" in s.status.text()
        other.running = False
        assert until(app, lambda: y.started, 3.0)
        assert asked == [False]
    finally:
        s._poll.stop()
        s.deleteLater()


def test_r23_02_stop_ends_the_wait(app, tmp_path):
    a = st.STEPS[1]
    b = next(q for q in st.STEPS if q[2] != a[2])
    x, y, s = _two(tmp_path, a, b)
    other = _WTab("Done")
    other.running = True
    s.main._measuring_tabs = lambda: [x, y, other]
    other.stop = lambda: None
    try:
        _run_first(app, s, x, lambda: "Waiting" in s.status.text())
        assert "Waiting" in s.status.text()
        s.stop()
        assert until(app, lambda: not s._active, 3.0) and y.started == 0
    finally:
        s._poll.stop()
        s.deleteLater()


def test_r23_03_the_worker_s_safety_stop_ends_the_sequence(app, tmp_path):
    x, y, s = _two(tmp_path, st.STEPS[2], st.STEPS[3])
    try:
        s._next()
        x.worker = s._worker = SimpleNamespace(safety_stop="more than allowed")
        x.running = False
        x.finished()
        for _ in range(3):
            if s._poll.isActive():
                _tick(s)
        assert until(app, lambda: not s._active or y.started, 3.0)
        assert y.started == 0 and s._records[0]["state"] == "check"
    finally:
        s._poll.stop()
        s.deleteLater()


def test_r23_11_the_report_is_of_the_device_it_was_started_for(app, tmp_path):
    x, y, s = _two(tmp_path, st.STEPS[1], st.STEPS[2])
    s.setup = _Setup(name="Amp A")
    if hasattr(s, "_setup_now"):
        s._setup0 = s._setup_last = s._setup_now()              # as start() does
    try:
        s._next()
        s.setup.name, s.setup.load = "Amp B", 4.0               # typed during the step
        x.running = False
        x.finished()
        for _ in range(3):
            if s._poll.isActive():
                _tick(s)
        until(app, lambda: y.started, 3.0)
        s._stamp = __import__("datetime").datetime(2026, 12, 25)
        text = s._report_html()
        assert "Test report: Amp A" in text and "<p>Load 8 Ω" in text
        assert "load 8 Ω → 4 Ω" in text and "device Amp A → Amp B" in text
        assert s._rows()[0] == ["# Device", "Amp A"]
    finally:
        s._poll.stop()
        s.deleteLater()


def test_r23_11_notes_typed_during_the_sequence_count(app, tmp_path):
    x, y, s = _two(tmp_path, st.STEPS[1], st.STEPS[2])
    s.setup = _Setup(name="Amp A")
    try:
        s._setup0 = s._setup_now()
        s.setup.dut_notes = lambda: "left channel hums"
        assert s._rows()[:2] == [["# Device", "Amp A"], ["# Notes", "left channel hums"]]
        import dut_info
        with dut_info.naming(s._rows()):
            assert dut_info.dut_rows(_Setup(name="Amp B"))[0] == ["# Device", "Amp A"]
        assert dut_info.dut_rows(_Setup(name="Amp B"))[0] == ["# Device", "Amp B"]
    finally:
        s.deleteLater()


# ------------------------------------------------------------------- THD vs power
def _jump(at, by):
    class Jump(f9.SeededAmp):
        """The output rises by a factor `by` from the drive `at` (V pk) up."""
        def capture(self, should_stop=None):
            amp = self.amp
            if amp >= at:
                self.amp = amp * by
            try:
                return super().capture(should_stop)
            finally:
                self.amp = amp
    return Jump


def test_r23_03_more_power_than_allowed_ends_the_run(app, monkeypatch):
    cfg = f9._cfg(freqs=[997.0, 2000.0], max_power=1.0, max_thd=100.0)
    w = power_tab.PowerSweepWorker(cfg)
    pts, status = f9._run(w, monkeypatch, _jump(0.19, 1.5))
    assert max(max(p["power"]) for p in pts) > 1.05
    assert len(w.reasons) == 1 and "above the max. output power" in w.reasons[0][1], w.reasons
    assert w.safety_stop and st.step_halts(status[-1])


def test_r23_03_guard_the_normal_end_does_not_halt(app, monkeypatch):
    cfg = f9._cfg(freqs=[997.0, 2000.0], max_power=1.0, max_thd=100.0)
    w = power_tab.PowerSweepWorker(cfg)
    _, status = f9._run(w, monkeypatch, _jump(99.0, 1.0))
    assert [r for _, r in w.reasons] == [f"power limit {power_tab.fmt_w(1.0)} reached"] * 2
    assert not st.step_halts(status[-1])


# ------------------------------------------------------------------- drivers
def test_r23_04_distortion_refuses_a_generator_that_stays_on(monkeypatch):
    from diana import scope as ds
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)

    def ch():
        return SimpleNamespace(range=1, ranges=[.2, .4, .8, 2, 4, 8, 20, 40, 80])
    o = ds.HS3Scope.__new__(ds.HS3Scope)
    o.gen, o.fs_max, o._amp_on = _Gen(), lambda r: 1e6, 1.0
    o.scp = SimpleNamespace(resolution=14, sample_rate=1e5, record_length=1000,
                            channels=[ch(), ch()])
    s = SimpleNamespace(resolution=14, fs=1e5, N=1000, ranges=(1, 1), gen_on=False,
                        key=lambda: 0)
    good = _Gen()
    good.ok = True
    try:
        with pytest.raises(RuntimeError, match="could not be switched off"):
            o.configure(s)
        o.gen = good
        assert o.configure(s)["gf"] is None                     # guard
    finally:
        _close(good)


def test_r23_05_a_capture_that_never_ends(monkeypatch):
    monkeypatch.setattr(bode_hs3, "CAPTURE_GRACE_S", 0.05, raising=False)
    calls = []
    dev = bode_hs3.HS3.__new__(bode_hs3.HS3)
    dev.scp = SimpleNamespace(sample_rate=0, record_length=0, is_data_ready=False,
                              start=lambda: None, stop=lambda: calls.append(1),
                              trigger=SimpleNamespace(timeout=0.1))
    t0 = time.monotonic()
    dev.should_stop = lambda: time.monotonic() - t0 > 2.0       # the old code waited for ever
    with pytest.raises(RuntimeError, match="delivered no data"):
        dev.acquire(1e5, 1000)
    assert 0.15 < time.monotonic() - t0 < 1.5


@pytest.mark.parametrize("off", [False, None])
def test_r23_12_command_line_bode(monkeypatch, tmp_path, capsys, off):
    monkeypatch.setattr(bode_hs3.Simulated, "close", lambda self: off)
    monkeypatch.setattr(bode_hs3, "generator_stuck", lambda: off is False, raising=False)
    monkeypatch.setattr(bode_hs3, "plot", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["bode", "--simulate", "--points", "3", "--no-show",
                                      "--out", str(tmp_path / "b")])
    code = 0
    try:
        bode_hs3.main()
    except SystemExit as e:
        code = e.code
    assert code == (1 if off is False else 0)
    assert ("could not be switched off" in capsys.readouterr().err) == (off is False)
    assert os.path.exists(tmp_path / "b.csv")


def test_r23_13_the_window_waits_for_the_measurement(app):
    from PySide6.QtGui import QCloseEvent
    from diana import __main__ as dm
    from diana.distortion_tab import DistortionTab
    t = DistortionTab()
    win = dm.Window(t)
    t.worker = SimpleNamespace(isRunning=lambda: True, stop=lambda: None, wait=lambda ms: False)
    e = QCloseEvent()
    win.closeEvent(e)
    assert not e.isAccepted()
    t.worker = None
    e = QCloseEvent()
    win.closeEvent(e)
    assert e.isAccepted()


# ------------------------------------------------------------------- headroom
def test_r23_06_a_clipped_point_gives_no_threshold():
    def p(v, w, thd, clip):
        return dict(vin=v, ch={0: dict(p=w, thd=thd, clip=clip)})
    pts = [p(.1, 10, .1, False), p(.14, 20, 10, True)]
    assert ha.power_at(pts, 0, 1.0) is None and ha.bracket(pts, 0, 1.0) is None
    assert not ha.crossed(pts, 0, 1.0)
    pts[1]["ch"][0]["clip"] = False                             # guard
    assert ha.power_at(pts, 0, 1.0) == pytest.approx(14.142, abs=1e-3)


def test_r23_06_the_run_ends_at_the_clipped_input(app):
    w = hr.HeadroomWorker(hr_cfg(lengths=False))
    inner, amps = w._capture, []

    def capture(dev, fs, n, rng, *a, **k):
        f, xs, _ = inner(dev, fs, n, rng, *a, **k)
        amps.append(max(float(np.max(np.abs(x))) for x in xs))
        return f, xs, [float(np.max(np.abs(x))) > 7.0 for x in xs]
    w._capture = capture
    res, fail = [], []
    w.result.connect(res.append)
    w.failed.connect(fail.append)
    w.run()
    assert not fail and res
    r = hr.summarize(res[-1])[0]
    assert r["p_cont"] is None and r["headroom_db"] is None
    assert r["capped"]["cont"] == "input" and max(amps) < 12.0
    assert "an HS3 input clipped first" in hr.summary_html(res[-1])


@pytest.mark.parametrize("make", [
    lambda: hr.HeadroomWorker(hr_cfg()),
    lambda: drive_mode.DriveWorker(SimpleNamespace(load=8.0, gain=20.0, gen_limit=12.0))])
def test_r23_07_a_load_pushed_between_two_reads(make):
    w = make()

    class Lock:
        """Another thread's push as soon as the lock is let go."""
        real = threading.Lock()
        armed = True

        def __enter__(self):
            return self.real.__enter__()

        def __exit__(self, *a):
            r = self.real.__exit__(*a)
            if self.armed:
                self.armed = False
                w._pending["load"] = 4.0
            return r
    w._lock = Lock()
    with pytest.raises(hs3_common.Aborted):
        w._adopt_limit()
        w._adopt_limit()                    # adopted by the next look at the latest
    assert w.cfg.load == 8.0


# ------------------------------------------------------------------- IMD
@pytest.mark.parametrize("clipped", [True, False])
def test_r23_08_the_reference_input_clips(app, monkeypatch, clipped):
    fast_time(monkeypatch)
    inner = imd_tab.ImdWorker._capture

    def capture(self, dev, n, rng, *a, **k):
        fs, xs, clip = inner(self, dev, n, rng, *a, **k)
        return fs, xs, [clipped and n == imd_tab.N_REC, False]
    monkeypatch.setattr(imd_tab.ImdWorker, "_capture", capture)
    out = _run_worker(imd_cfg(reference=True, sweep=True, levels=[0.1, 0.2]), {})
    assert not out["failed"]
    assert len(out["res"]) == (1 if clipped else 2)
    assert ("clipped" in out["st"][-1] and "CH1" in out["st"][-1]) == clipped


# ------------------------------------------------------------------- feedback loop
def _hole(points, lo, hi):
    return [dict(p, gain_db=math.nan, phase_deg=math.nan) if lo < p["freq_hz"] < hi else p
            for p in points]


def test_r23_09_interpolation_over_gaps():
    f, T = np.array([1e4, 3e4, 1e5]), np.array([2, np.nan, .5], complex)
    assert np.isnan(lg.interp_t(f, T, [3e4], gaps=True)[0])
    assert lg.interp_t(f, T, [1e4], gaps=True)[0] == pytest.approx(2)
    g = np.geomspace(1e3, 1e5, 49)                              # 24 points per decade
    T = 1 / (1 + 1j * g / 1e4)
    T[20] = np.nan                                              # one point: drawn across
    assert np.isfinite(lg.interp_t(g, T, g, gaps=True)).all()
    T[20:24] = np.nan
    assert np.isnan(lg.interp_t(g, T, g, gaps=True)).sum() == 4


def test_r23_09_a_run_with_a_hole_gives_no_margin_there(tab):                # noqa: F811
    runs = _points(M, (8.0, 0.0), seed=2), _points(M, (0.0, 0.0))
    _show(tab, *runs)
    full = _load(tab, 4.0, 0.0)
    fc = full["hf"]["fc_hz"]
    _show(tab, runs[0], _hole(runs[1], fc / 2, fc * 2))
    after = _load(tab, 4.0, 0.0)
    assert after["hf"]["verdict"] == "unknown" and after["hf"]["pm_deg"] is None
    assert after["lf"]["verdict"] == full["lf"]["verdict"]


def test_r23_09_a_hole_in_the_sweep_itself():
    f = np.geomspace(1, 5e6, 160)
    T = 60 / (1 + 1j * f / 4e3) / (1 + 1j * f / 3e5) / (1 + 3 / (1j * f))
    good = lg.margins(f, T)
    fc = good["hf"]["fc_hz"]
    T1 = np.where((f > fc / 1.5) & (f < fc * 1.5), np.nan, T)
    m = lg.margins(f, T1)
    assert good["hf"]["verdict"] == "good"
    assert m["hf"]["verdict"] == "unknown" and m["hf"]["pm_deg"] is None and m["stable"] is None
    assert any("no valid points between" in w for w in m["warnings"])
    assert m["lf"]["verdict"] == good["lf"]["verdict"]
    one = T.copy()                                              # guard: one lost point
    one[np.argmin(np.abs(f - fc))] = np.nan
    assert lg.margins(f, one)["hf"]["verdict"] == "good"
    mid = np.where((f > 100) & (f < 1000), np.nan, T)           # guard: |T| far above 1 there
    assert lg.margins(f, mid)["hf"]["verdict"] == "good"


# ------------------------------------------------------------------- files
def _file(tmp_path, text):
    p = tmp_path / "x.csv"
    p.write_text(text, encoding="utf-8")
    return str(p)


ROWS = "100 50\n200 20\n300 30\n"


@pytest.mark.parametrize("head", [
    "Frequency (Hz) Level (mV)", "Frequency (Hz) Level (V)", "Frequency Amplitude [Volts]",
    "Frequency (Hz),Level (uV)", "Frequency (Hz),Level (V²)", "Frequency (Hz) Level (Vrms)",
    "Freq (Hz) Level (mV) Level (dBV)"])
def test_r23_10_levels_in_volts(tmp_path, head):
    rows = ROWS.replace(" ", ",") if "," in head else ROWS
    with pytest.raises(ValueError, match="in volts"):
        spectrum_csv.load(_file(tmp_path, head + "\n" + rows))


@pytest.mark.parametrize("head", ["Frequency (Hz) Level (dBV)", "Frequency (Hz) Level (dBmV)",
                                  "Frequency (Hz) Output level (dB)",
                                  "Freq (Hz) Level (dBV) Level (mV)"])
def test_r23_10_guard_levels_in_db(tmp_path, head):
    d = spectrum_csv.load(_file(tmp_path, head + "\n" + ROWS))
    to_dbv = -60 if "dBmV" in head else 0               # converted since R24-14
    assert list(d["dbv"]) == [50 + to_dbv, 20 + to_dbv, 30 + to_dbv]


def test_r23_15_plain_file_with_our_column_names(tmp_path):
    d = spectrum_csv.load(_file(tmp_path, "frequency_hz,level_dbv\n100,-50\n200,-20\n300,-30\n"))
    assert list(d["dbv"]) == [-50, -20, -30] and (d["f0"], d["v1_dbv"]) == (200, -20)


def _full(name):
    with open(name, "w") as fh:
        fh.write("half")
    raise OSError(errno.ENOSPC, "disk full", name)


def test_r23_14_the_recovery_file_survives_the_next_save(tmp_path):
    p = tmp_path / "s.xml"
    p.write_text("damaged")
    kept = tmp_path / f"s.xml.{os.getpid()}.tmp"                # of a save that failed before
    kept.write_text("complete")
    with pytest.raises(OSError):
        settings_store.write_whole(str(p), _full)
    assert kept.read_text() == "complete" and p.read_text() == "damaged"
    settings_store.write_whole(str(p), lambda n: open(n, "w").write("new") and None)
    assert p.read_text() == "new" and kept.read_text() == "complete"
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.parametrize("code, direct", [(errno.EIO, False), (errno.EMFILE, False),
                                          (errno.EACCES, True)])
def test_r23_14_the_old_file_is_only_written_over_where_no_new_one_is_allowed(
        tmp_path, monkeypatch, code, direct):
    p = str(tmp_path / "s.xml")
    with open(p, "w") as fh:
        fh.write("old")
    real = open

    def opens(name, mode="r", *a, **k):
        if str(name).endswith(".tmp"):
            raise OSError(code, "refused", name)
        return real(name, mode, *a, **k)
    monkeypatch.setattr("builtins.open", opens)

    def write(name):
        with real(name, "w") as fh:
            fh.write("new")
    if direct:
        settings_store.write_whole(p, write)
    else:
        with pytest.raises(OSError) as e:
            settings_store.write_whole(p, write)
        assert e.value.filename == p
    with real(p) as fh:
        assert fh.read() == ("new" if direct else "old")


# ------------------------------------------------------------------- the tests themselves
@pytest.mark.skipif(sys.platform != "win32", reason="Windows fonts")
def test_r23_17_fonts_for_the_offscreen_platform():
    assert os.path.isdir(os.environ["QT_QPA_FONTDIR"])
