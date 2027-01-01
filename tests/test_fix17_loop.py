"""Seventeenth review findings for the Feedback loop tab (FL17-1, XC17-1 with FL17-2).

Simulation only: nothing here opens the HS3. Qt offscreen; the settings store and QSettings
are sandboxed in tmp_path.
"""
import cmath
import gc
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32" and os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication, QMessageBox              # noqa: E402

import loop_tab                                                      # noqa: E402
import settings_store                                                # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def quick(monkeypatch, tmp_path):
    """No settling wait in Simulate; message boxes recorded, not shown; no settings read or
    written outside tmp_path."""
    from PySide6.QtCore import QSettings
    import theme
    monkeypatch.setattr(loop_tab, "SIM_SETTLE", 0.0)
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    monkeypatch.setattr(theme, "QSettings",
                        lambda *a, **k: QSettings(str(tmp_path / "q.ini"), QSettings.IniFormat))
    shown = []
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name,
                            staticmethod(lambda *a, _n=name, **k: shown.append((_n, a[1:]))))
    return shown


class FakeSetup:
    """The Amplifier tab's getters the loop tab uses."""
    def __init__(self, mains=50.0):
        self.lim, self.pmax, self.mains = 12.0, 15.0, mains

    def load_ohm(self):
        return 8.0

    def max_power_w(self):
        return self.pmax

    def gen_limit_vpk(self):
        return self.lim

    def mains_hz(self):
        return self.mains

    def dut_name(self):
        return "Test amp"

    def dut_notes(self):
        return ""


def make_tab(ppd=12, wiring=loop_tab.OPEN_W, mains=50.0, **sim):
    t = loop_tab.LoopTab()
    t.setup = FakeSetup(mains)
    t.update_from_setup()
    t.simulate.setChecked(True)
    t.ppd.setValue(ppd)
    t.wiring_sel.setCurrentIndex(wiring)
    t._sim_kw = dict(sim)
    return t


def wait_run(app, t, timeout=240.0):
    t0 = time.monotonic()
    while t.is_running():
        app.processEvents()
        time.sleep(0.003)
        assert time.monotonic() - t0 < timeout, "the run did not finish"
    app.processEvents()


def run(app, t, timeout=240.0, msgs=None):
    t.start()
    if msgs is not None and t.worker is not None:
        t.worker.status.connect(msgs.append)
    wait_run(app, t, timeout)
    gc.collect()                       # here, in the GUI thread, never in the worker


def true_output_log(monkeypatch, hook=None):
    """Every capture's true output (V pk, from the model, clipped at vy_clip) with its
    frequency and whether CH2's lead was off; hook(dev) may change the device first."""
    log = []
    orig = loop_tab.SimLoop.acquire

    def acq(self, fs, n):
        if hook is not None and self.running and self.amp > 0:
            hook(self)
        out = orig(self, fs, n)
        if self.running and self.amp > 0:
            c2 = self.response(self.f)[1]
            log.append((self.f, min(self.amp * self.kdiv() * abs(c2), self.model.vy_clip),
                        self.dead_ch2))
        return out
    monkeypatch.setattr(loop_tab.SimLoop, "acquire", acq)
    return log


def add_ch2(monkeypatch, tones, rng, only_dead=False, at=None):
    """CH2 (and the per-capture log) gets tones [(Hz, V pk)], each at a random phase per capture
    (mains is not locked to the generator), clipped at CH2's range as the instrument would;
    only_dead: only while CH2's lead is off (the floating tip's pickup); at: only at that
    frequency."""
    orig = loop_tab.SimLoop.acquire

    def acq(self, fs, n):
        fs_, x1, x2 = orig(self, fs, n)
        if only_dead and not self.dead_ch2:
            return fs_, x1, x2
        if at is not None and abs(self.f - at) > 0.002 * at:
            return fs_, x1, x2
        tm = np.arange(len(x2)) / fs_
        for hz, v in tones:
            x2 = x2 + v * np.cos(2 * np.pi * hz * tm + rng.uniform(0, 2 * np.pi))
        r = self.rng_v[1]
        x2 = np.clip(x2, -r, r)
        self.last = (fs_, x1, x2)
        if self.caps is not None:
            self.caps[-1] = (fs_, x2)
        return self.last
    monkeypatch.setattr(loop_tab.SimLoop, "acquire", acq)


def lead_off_at(f_off):
    """A hook: CH2's lead comes off at f_off (sweeping down) and stays off."""
    state = dict(off=False)

    def hook(dev):
        if abs(dev.f - f_off) < 0.01 * f_off:
            state["off"] = True
        dev.dead_ch2 = state["off"]
    return hook


# --------------------------------------------------------------------------- FL17-1
@pytest.mark.parametrize("fstart, f_off, hum, wiring, seed, mains_hz, ppd", [
    ("100", 121.15, 0.05, loop_tab.OPEN_W, 1, 100.0, 12),
    ("100", 121.15, 0.05, loop_tab.OPEN_W, 2, 100.0, 12),
    ("90", 121.15, 0.05, loop_tab.OPEN_W, 2, 100.0, 12),
    ("100", 121.15, 0.1, loop_tab.FOOT_W, 1, 100.0, 12),
    ("100", 100.0, 0.1, loop_tab.OPEN_W, 1, 100.0, 12),
    ("50", 63.1, 0.05, loop_tab.OPEN_W, 1, 50.0, 10)])
def test_fl17_1_lead_off_near_the_end_does_not_drive_the_refinement(
        app, monkeypatch, fstart, f_off, hum, wiring, seed, mains_hz, ppd):
    """CH2's lead comes off within the last points of a sweep that ends on (or just below) a
    mains harmonic, and its floating tip picks up hum_vpk of it, above a tenth of the expected
    output. That point was kept with a false T (−8 … −13 dB, real 18.7 dB), the refinement
    found a false crossing next to it and drove its point at the false T with no cap: the
    unwatched output reached 4.3-8.7 V pk (1.5-3.1 × Vy max; 4.88 V pk with the lead off at the
    100 Hz point alone). Now that point is measured again at half the level, its 'output'
    does not fall (hum alone), it has no valid T, and nothing goes above twice the target."""
    log = true_output_log(monkeypatch, lead_off_at(f_off))
    add_ch2(monkeypatch, [(mains_hz, hum)], np.random.default_rng(seed), only_dead=True)
    t = make_tab(wiring=wiring, ppd=ppd)
    t.fstart.setText(fstart)
    t.fstop.setText("20k")
    run(app, t)
    st = t.status.text()
    worst = max(v for _, v, _ in log)
    assert worst <= loop_tab.VY_HIGH * t.cfg.vy_target_pk, (worst, st)
    hum_pts = [p for p in t.points if abs(p["freq_hz"] - mains_hz) < 0.2]
    assert hum_pts and all(not math.isfinite(p["gain_db"]) for p in hum_pts), \
        [(p["freq_hz"], p["gain_db"]) for p in hum_pts]
    assert t.worker.dev.amp == 0.0


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fl17_1_series_injection_does_not_keep_the_false_point(app, monkeypatch, seed):
    """Series injection with the same setup ended 'Done … 1 point(s) without a valid T' with the
    100 Hz point kept as valid at T 6.4-12.3 dB (real 18.7 dB) though CH2's lead was off."""
    log = true_output_log(monkeypatch, lead_off_at(121.15))
    add_ch2(monkeypatch, [(100.0, 0.05)], np.random.default_rng(seed), only_dead=True)
    t = make_tab(wiring=loop_tab.SERIES_W)
    t.fstart.setText("100")
    t.fstop.setText("20k")
    run(app, t)
    st = t.status.text()
    p100 = [p for p in t.points if abs(p["freq_hz"] - 100.0) < 0.01]
    assert p100 and not math.isfinite(p100[0]["gain_db"]) and p100[0]["dead_ch2"], st
    assert max(v for _, v, _ in log) <= loop_tab.VY_HIGH * t.cfg.vy_target_pk


def test_fl17_1_a_point_whose_output_follows_the_level_is_kept(app, monkeypatch):
    """CH2's lead off at 146.8 and 121.2 Hz only, back for the 100 Hz point (8 mV pk of 100 Hz
    hum at the secondary): that point, read right after two points without CH2, is measured
    again at half the level; its output falls with it, so it is valid (hum_ok), ends the row of
    points without CH2 and the run ends Done."""
    def hook(dev):
        dev.mains = 100.0
        dev.dead_ch2 = 115.0 < dev.f < 150.0
    log = true_output_log(monkeypatch, hook)
    msgs = []
    t = make_tab(hum=0.008)
    t.fstart.setText("20")
    t.fstop.setText("20k")
    run(app, t, msgs=msgs)
    st = t.status.text()
    assert st.startswith("Done"), st
    p100 = [p for p in t.points if abs(p["freq_hz"] - 100.0) < 0.01]
    assert p100 and math.isfinite(p100[0]["gain_db"]) and p100[0]["hum_ok"]
    assert abs(p100[0]["gain_db"] - 18.7) < 1.5, p100[0]["gain_db"]
    assert any("followed the level" in m for m in msgs), msgs
    assert max(v for _, v, _ in log) <= loop_tab.VY_HIGH * t.cfg.vy_target_pk


def _sweep_worker(monkeypatch, points):
    """A LoopWorker whose _measure returns the given points (f → (|T| dB, ∠T, hum_on_f, lost))
    and records the level each was asked for; the run's idle check and device are stubs."""
    c = SimpleNamespace(wiring=loop_tab.OPEN_W, vx_max=1.0, vy_target_pk=0.3 * math.sqrt(2),
                        load_r=8.0, load_c=0.0, rk=220.0, rfb=4700.0, cfb=0.0, simulate=True,
                        gen_limit=12.0, first=1000.0, up=[], vy_cap_pk=2.83, mains=50.0,
                        down=sorted((f for f in points if f != 1000.0), reverse=True))
    w = loop_tab.LoopWorker(c)
    asked = []

    def measure(dev, f, vx_want, kind, rng, first=False, t_exp=None):
        asked.append((round(f, 3), kind, vx_want))
        db, deg, hum, lost = points.get(round(f, 2), (18.7, 180.0, False, False))
        if lost:
            w._dead2_row += 1
            db = deg = float("nan")
        elif not hum:
            w._dead2_row = 0
        return dict(freq_hz=f, gain_db=db, phase_deg=deg, kind=kind, dead_ch1=False,
                    dead_ch2=lost, relevels=0, vy_pk=0.4, vx_pk=0.05, hum_on_f=hum)
    monkeypatch.setattr(w, "_measure", measure)
    monkeypatch.setattr(w, "_idle_check", lambda dev, rng: None)
    monkeypatch.setattr(w, "_check_first", lambda p: None)
    dev = SimpleNamespace(start_generator=lambda f, a: None)
    return w, dev, asked


def test_fl17_1_refinement_drive_capped_as_the_grid(app, monkeypatch):
    """_run_sweep's refinement with a false T at the last point (100 Hz, on a mains harmonic,
    −9 dB where the points off the harmonics read 18.7 dB) after a point without CH2: the
    refinement points were driven at target / |interpolated false T| (up to Vx max). Now no
    higher than the valid points off the mains harmonics give, and halved for the point
    without CH2 still in the row."""
    pts = {1000.0: (18.7, 180.0, False, False), 316.23: (18.7, 180.0, False, False),
           146.78: (18.7, 180.0, True, False), 121.15: (float("nan"), 0.0, False, True),
           100.0: (-9.0, 40.0, True, False)}
    w, dev, asked = _sweep_worker(monkeypatch, pts)
    w._run_sweep(dev, [1.0, 1.0])
    ref = [(f, d) for f, k, d in asked if k == "refine"]
    assert ref, asked
    t_ok = 10 ** (18.7 / 20)
    cap = w._drive_for(-t_ok, 110.0)
    # the first comes right after the point without CH2 (the stub's next points reset the row)
    assert ref[0][1] <= cap * loop_tab.LOST_STEP * 1.001, (ref[0], cap)
    for f, d in ref:
        assert d <= cap * 1.001, (f, d, cap)


def test_fl17_1_live_trim_halves_after_a_point_without_ch2(app, monkeypatch):
    """Live trim: each point without CH2 in a row halves the next level, as in the sweep (the
    trim drove every point at the interpolated T whatever came before)."""
    c = SimpleNamespace(wiring=loop_tab.OPEN_W, vx_max=1.0, vy_target_pk=0.3 * math.sqrt(2),
                        load_r=8.0, load_c=0.0, rk=220.0, rfb=4700.0, cfb=0.0, simulate=True,
                        gen_limit=12.0, vy_cap_pk=2.83, mains=50.0,
                        level_f=np.array([1e3, 1e5]),
                        level_T=np.array([10.0 * cmath.exp(1j * math.pi),
                                          0.5 * cmath.exp(1j * math.pi / 2)]),
                        trim_freqs=[2e4, 3e4, 4e4])
    c.sweep_f, c.sweep_T = c.level_f, c.level_T
    w = loop_tab.LoopWorker(c)
    asked = []

    def measure(dev, f, vx_want, kind, rng, first=False, t_exp=None):
        asked.append((f, vx_want, w._dead2_row))
        if f == 2e4:
            w._dead2_row = 1                    # the first point: no signal at CH2
            return dict(freq_hz=f, gain_db=float("nan"), phase_deg=float("nan"))
        if f == 4e4:
            w._stop = True
        return dict(freq_hz=f, gain_db=10.0, phase_deg=120.0)
    monkeypatch.setattr(w, "_measure", measure)
    monkeypatch.setattr(w, "_idle_check", lambda dev, rng: None)
    w._run_trim(SimpleNamespace(start_generator=lambda f, a: None), [1.0, 1.0])
    for f, d, row in asked[1:]:
        tn = loop_tab.lg.interp_t(c.level_f, c.level_T, [f])[0]
        assert row == 1 and d <= w._drive_for(tn, f) * loop_tab.LOST_STEP * 1.001, (f, d)


def test_fl17_1_t_near():
    """t_near: interpolated between the valid points, the nearest one's T beyond them, NaN
    without any."""
    f = np.array([100.0, 1000.0, 300.0])
    T = np.array([2.0, 10.0, complex(np.nan, np.nan)])
    assert abs(loop_tab.t_near(f, T, 50.0) - 2.0) < 1e-9
    assert abs(loop_tab.t_near(f, T, 5000.0) - 10.0) < 1e-9
    assert 2.0 < abs(loop_tab.t_near(f, T, 316.0)) < 10.0
    assert not cmath.isfinite(loop_tab.t_near(f[:0], T[:0], 100.0))


@pytest.mark.parametrize("poles, ppd, mains", [
    ((300.0, 200.0, 150.0), 3, 50.0), ((300.0, 200.0, 150.0), 10, 50.0),
    ((150.0, 120.0, 100.0), 6, 50.0), ((300.0, 200.0, 150.0), 12, 60.0)])
def test_fl17_1_guard_steep_lf_rolloffs_stay_done(app, poles, ppd, mains):
    """Guard (passes before and after): valid sweeps with steep LF roll-offs, whose points on
    the mains harmonics read far below the last valid T (down to −18.7 dB), end Done with no
    point on a mains harmonic taken for a lead off."""
    t = make_tab(ppd=ppd, mains=mains, lf_poles=poles)
    t.fstart.setText("10")
    t.fstop.setText("20k")
    run(app, t)
    st = t.status.text()
    assert st.startswith("Done"), st
    assert not any(p["dead_ch2"] for p in t.points if p.get("hum_on_f")), st


# --------------------------------------------------------------------------- XC17-1 / FL17-2
def test_xc17_1_an_oscillation_mid_sweep_is_not_called_hum(app, monkeypatch):
    """The simulator's oscillation (0.3 V rms at 1.3 MHz) comes on after 30 captures: the run
    stopped with 'did not fall with the level (300 → 300 mV rms): it is hum or noise at CH2,
    not distortion … raise the Vy target'. Its residual is not at the mains harmonics and
    is nearly ten times the output: d2ee2d4's 'clipping or oscillating' stop."""
    n = dict(k=0)
    orig = loop_tab.SimLoop.acquire

    def acq(self, fs, m):
        n["k"] += 1
        self.osc_v = 0.3 if n["k"] > 30 else 0.0
        return orig(self, fs, m)
    monkeypatch.setattr(loop_tab.SimLoop, "acquire", acq)
    t = make_tab()
    t.fstart.setText("20")
    t.fstop.setText("200k")
    run(app, t)
    st = t.status.text()
    assert "clipping or oscillating" in st and "Lower the Vy target" in st, st
    assert "not distortion" not in st and "raise the Vy target" not in st


def test_xc17_1_an_oscillation_during_live_trim_is_not_called_hum(app, monkeypatch):
    """Live trim: the amplifier starts to oscillate after the first pass (the trimmer turned
    towards instability). The trim ended '799 % residual … it is hum or noise at CH2, not
    distortion'."""
    osc = dict(on=False)
    orig = loop_tab.SimLoop.acquire

    def acq(self, fs, m):
        self.osc_v = 0.3 if osc["on"] else 0.0
        return orig(self, fs, m)
    monkeypatch.setattr(loop_tab.SimLoop, "acquire", acq)
    t = make_tab()
    t.fstart.setText("20")
    t.fstop.setText("200k")
    run(app, t)
    assert t.status.text().startswith("Done"), t.status.text()
    t.mode.setCurrentIndex(1)
    t.start()
    t0 = time.monotonic()
    while t.trim is None and time.monotonic() - t0 < 120:
        app.processEvents()
        time.sleep(0.003)
    assert t.trim is not None
    osc["on"] = True
    wait_run(app, t)
    gc.collect()
    st = t.status.text()
    assert "clipping or oscillating" in st, st
    assert "not distortion" not in st


def test_xc17_1_a_tone_off_the_mains_harmonics_is_not_called_hum(app, monkeypatch):
    """0.1 V pk at 13.3 kHz on CH2 at the 2.154 kHz point (in effect an oscillation; the
    FL16-2 test that pinned the hum wording used it): not hum, the clipping or oscillating
    stop."""
    add_ch2(monkeypatch, [(13.3e3, 0.1)], np.random.default_rng(1), at=2154.43)
    t = make_tab()
    t.fstart.setText("20")
    t.fstop.setText("20k")
    run(app, t)
    st = t.status.text()
    assert "2.154 kHz" in st and "clipping or oscillating" in st, st
    assert "did not fall" not in st


@pytest.mark.parametrize("target, vmax, clip", [(3.0, 7.0, 0.05), (3.0, 7.0, 0.1),
                                                (1.0, 3.0, 0.15)])
def test_xc17_1_hard_clipping_is_not_called_hum(app, target, vmax, clip):
    """An output clipped far below the target keeps its residual volts when the level is
    lowered (they are set by the clip level): 'did not fall with the level … not distortion
    … raise the Vy target' was the opposite of the right advice."""
    t = make_tab(vy_clip=clip)
    t.fstart.setText("20")
    t.fstop.setText("20k")
    t.vy_max.setValue(vmax)
    t.vy_target.setValue(target)
    run(app, t)
    st = t.status.text()
    assert "clipping or oscillating" in st and "Lower the Vy target" in st, st
    assert "not distortion" not in st


@pytest.mark.parametrize("clip", [0.05, 0.1])
def test_xc17_1_an_undistorted_reading_lower_down_is_kept(app, monkeypatch, clip):
    """FL17-2: 1-50 Hz with the output clipping at 50 / 100 mV pk. At 46.42 Hz the point was
    lowered twice to an undistorted reading, then the up re-level raised it back, it distorted
    again and the run stopped 'did not fall with the level … hum or noise at CH2, not
    distortion … raise the Vy target'. It is not raised past a level that distorted: the
    undistorted reading is kept, and the run says the output clipped or distorted at the
    target."""
    msgs = []
    t = make_tab(vy_clip=clip)
    t.fstart.setText("1")
    t.fstop.setText("50")
    run(app, t, msgs=msgs)
    st = t.status.text()
    assert st.startswith("Done") and "clipped or distorted" in st, st
    p = [q for q in t.points if abs(q["freq_hz"] - 46.42) < 0.01]
    assert p and math.isfinite(p[0]["gain_db"]) and p[0]["low_dist"]
    assert p[0]["vy_pk"] <= clip * 1.1 and p[0]["distortion"] <= loop_tab.DIST_MAX
    # never raised again after a lowering for distortion at that point: every re-level there
    # is one of its lowerings, or one of the two raises before them (it starts at the first
    # point's level: that one is on a mains harmonic, review FL19-1)
    seen = [m for m in msgs if m.startswith("46.42 Hz") and "distorted" in m]
    assert 0 < len(seen) <= loop_tab.RELEVEL_TRIES, seen
    assert len(seen) <= p[0]["relevels"] <= len(seen) + 2, (seen, p[0])


class _Last:
    def __init__(self, f, tones, a=0.1, fs=None, n=10000):
        fs = fs or f * n / 20
        tm = np.arange(n) / fs
        x2 = a * np.cos(2 * np.pi * f * tm)
        for hz, v in tones:
            x2 = x2 + v * np.cos(2 * np.pi * hz * tm + 0.7)
        self.last = (fs, None, x2)


def test_xc17_1_hum_verdict_needs_falling_levels_and_mains_harmonics(app):
    """_hum_residual: only a residual at the mains harmonics, over readings at levels at least
    HUM_LEVEL_SPAN apart that kept its volts, from a first residual no larger than the output,
    is hum; a tone at 13.3 kHz, readings at one level (the up re-level put it back) or a first
    residual of 968 % are not."""
    c = SimpleNamespace(wiring=loop_tab.OPEN_W, vx_max=1.0, vy_target_pk=0.42, mains=50.0,
                        rk=220.0, rfb=4700.0, cfb=0.0)
    w = loop_tab.LoopWorker(c)
    hum = _Last(68.13, [(350.0, 0.05), (450.0, 0.03)], a=0.0125)
    res = [(0.02, 0.041, 0.25), (0.01, 0.041, 0.5), (0.005, 0.041, 1.0)]
    assert w._hum_residual(hum, 68.13, res)
    assert not w._hum_residual(hum, 68.13, res[:2])                       # 2 × apart only
    assert not w._hum_residual(hum, 68.13, [(0.02, 0.041, 0.25), (0.02, 0.041, 0.25)])
    assert not w._hum_residual(hum, 68.13, [(0.02, 0.41, 9.7), (0.005, 0.41, 39.0)])
    tone = _Last(2154.43, [(13.3e3, 0.05)], a=0.0125)
    assert not w._hum_residual(tone, 2154.43, res)
    fell = [(0.02, 0.041, 0.25), (0.005, 0.01, 0.25)]
    assert not w._hum_residual(hum, 68.13, fell)
