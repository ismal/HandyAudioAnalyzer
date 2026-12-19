"""Sixteenth review findings for the Feedback loop tab (FL16-1 … FL16-4, XC16-1 = FL16-2).

Simulation only: nothing here opens the HS3. Qt offscreen; the settings store and QSettings
are sandboxed in tmp_path.
"""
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

import bode_hs3                                                      # noqa: E402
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


def run(app, t, timeout=240.0, msgs=None):
    t.start()
    if msgs is not None and t.worker is not None:
        t.worker.status.connect(msgs.append)
    t0 = time.monotonic()
    while t.is_running():
        app.processEvents()
        time.sleep(0.003)
        assert time.monotonic() - t0 < timeout, "the run did not finish"
    app.processEvents()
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


def add_ch2(monkeypatch, tones, rng, only_dead=False):
    """CH2 (and the per-capture log) gets tones [(Hz, V pk)], each at a random phase per capture
    (mains is not locked to the generator), clipped at CH2's range as the instrument would;
    only_dead: only while CH2's lead is off (the floating tip's pickup)."""
    orig = loop_tab.SimLoop.acquire

    def acq(self, fs, n):
        fs_, x1, x2 = orig(self, fs, n)
        if only_dead and not self.dead_ch2:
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


# --------------------------------------------------------------------------- FL16-1
@pytest.mark.parametrize("f_off, hum, wiring", [
    (121.15, 0.001, loop_tab.OPEN_W), (146.78, 0.001, loop_tab.OPEN_W),
    (100.0, 0.0003, loop_tab.OPEN_W), (121.15, 0.05, loop_tab.OPEN_W),
    (146.78, 0.001, loop_tab.FOOT_W), (146.78, 0.001, loop_tab.SERIES_W),
    (121.15, 0.005, loop_tab.SERIES_W)])
def test_fl16_1_lead_off_with_hum_on_the_floating_tip(app, monkeypatch, f_off, hum, wiring):
    """CH2's lead comes off at f_off (sweeping down) and its floating tip picks up hum_vpk of
    100 Hz, the 100 Hz grid point's own frequency: that point is no longer taken as valid
    with |T| −58 … −84 dB and re-levelled to Vx max with the rest of the sweep run unwatched at
    up to 8.8 V pk (opened loop) or 15 V pk (divider foot). The run stops within three points
    with the true output within twice the target."""
    state = dict(off=False)

    def hook(dev):
        if abs(dev.f - f_off) < 0.01 * f_off:
            state["off"] = True
        dev.dead_ch2 = state["off"]
    log = true_output_log(monkeypatch, hook)
    add_ch2(monkeypatch, [(100.0, hum)], np.random.default_rng(1), only_dead=True)
    t = make_tab(wiring=wiring)
    t.fstart.setText("20")
    t.fstop.setText("20k")
    run(app, t)
    st = t.status.text()
    assert st.startswith("Error: No signal at CH2 at 3 points in a row"), st
    worst = max(v for _, v, _ in log)
    assert worst <= loop_tab.VY_HIGH * t.cfg.vy_target_pk, (worst, st)
    assert t.worker.dev.amp == 0.0


@pytest.mark.parametrize("fstop, wiring", [("50", loop_tab.OPEN_W), ("50", loop_tab.SERIES_W),
                                           ("100", loop_tab.OPEN_W)])
def test_fl16_1_lead_off_from_a_first_point_on_a_mains_harmonic(app, monkeypatch, fstop,
                                                                wiring):
    """An LF-only sweep ending on a mains harmonic with CH2's lead off from the start and 1 mV
    pk of that harmonic on the floating tip: the first point is not re-levelled to Vx max on
    the hum (was 7.5 V pk at 50 Hz and 'Done' with 21 points left out, 9.7 V pk in series
    injection), nor does its tiny |T| drive the next points to Vx max (8.4 V pk at 82.5 Hz from
    the 100 Hz first point)."""
    log = true_output_log(monkeypatch, lambda dev: setattr(dev, "dead_ch2", True))
    add_ch2(monkeypatch, [(float(fstop), 0.001)], np.random.default_rng(1), only_dead=True)
    t = make_tab(wiring=wiring)
    t.fstart.setText("1")
    t.fstop.setText(fstop)
    run(app, t)
    st = t.status.text()
    assert st.startswith("Error: No signal at CH2"), st
    worst = max(v for _, v, _ in log)
    assert worst <= loop_tab.VY_HIGH * t.cfg.vy_target_pk, (worst, st)


@pytest.mark.parametrize("wiring", [loop_tab.OPEN_W, loop_tab.SERIES_W, loop_tab.FOOT_W])
def test_fl16_1_lead_off_during_the_100_hz_point(app, monkeypatch, wiring):
    """30 mV pk of 100 Hz ripple at the secondary and on the tip; the lead comes off after the
    100 Hz point's first capture and stays off: that point is not re-levelled up on the
    ripple, and the next ones stay at the target (was 19.75 × the target at 82.5 Hz)."""
    state = dict(n=0, off=False)

    def hook(dev):
        dev.mains = 100.0                          # the simulator's hum at 100 Hz
        if abs(dev.f - 100.0) < 0.05:
            state["n"] += 1
            if state["n"] > 1:
                state["off"] = True
        dev.dead_ch2 = state["off"]
    log = true_output_log(monkeypatch, hook)
    t = make_tab(wiring=wiring, hum=0.03)
    t.fstart.setText("20")
    t.fstop.setText("20k")
    run(app, t)
    st = t.status.text()
    assert st.startswith("Error: No signal at CH2 at 3 points in a row"), st
    worst = max(v for _, v, _ in log)
    assert worst <= loop_tab.VY_HIGH * t.cfg.vy_target_pk, (worst, st)


def test_fl16_1_a_point_with_hum_on_f_does_not_end_a_lost_row(app):
    """_point: a valid point with hum on f does not reset the count of points without CH2; one
    off the mains harmonics does."""
    c = SimpleNamespace(wiring=loop_tab.OPEN_W, vx_max=1.0, vy_target_pk=0.42, load_r=8.0,
                        load_c=0.0, rk=220.0, rfb=4700.0, cfb=0.0, simulate=True)
    w = loop_tab.LoopWorker(c)
    r = dict(vin_pk=0.01, vout_pk=0.08, gain_db=18.0, phase_deg=180.0, range_ch1=0.2,
             range_ch2=0.2, captures=8, clip_ch1=False, clip_ch2=False)
    w._dead2_row = 2
    p = w._point(r, 100.0, 0.02, "sweep", 0, dead2=False, lost2=False, hum_f=True)
    assert w._dead2_row == 2 and p["hum_on_f"] and not p["dead_ch2"]
    w._point(r, 121.15, 0.02, "sweep", 0, dead2=False, lost2=False)
    assert w._dead2_row == 0


# --------------------------------------------------------------------------- FL16-2 / XC16-1
@pytest.mark.parametrize("fstart, fstop, target, tones", [
    ("1", "100", 0.3, [(200.0, 0.004), (300.0, 0.003)]),
    ("1", "100", 0.3, [(100.0, 0.01), (200.0, 0.004), (300.0, 0.003)]),
    ("1", "100", 0.3, [(100.0, 0.03), (200.0, 0.01), (300.0, 0.006)]),
    ("1", "50", 0.3, [(50.0, 0.01), (100.0, 0.01), (150.0, 0.004)]),
    ("20", "20k", 0.05, [(100.0, 0.02), (200.0, 0.006), (300.0, 0.004)]),
    ("20", "20k", 0.05, [(100.0, 0.03), (200.0, 0.01), (300.0, 0.006)]),
    ("20", "20k", 0.1, [(100.0, 0.04), (200.0, 0.013), (300.0, 0.008)])])
def test_fl16_2_ripple_harmonics_are_not_distortion(app, monkeypatch, fstart, fstop, target,
                                                    tones):
    """Rectifier ripple with its 200/300 Hz harmonics (15-33 % / 8-20 %), or 150 Hz at the
    50 Hz point, at a random phase per capture: they stay put when the level is lowered, so
    they are hum, not the output's distortion. LF sweeps and full sweeps at low targets end
    Done (were refused: 'distorted (12 % residual) already at 5.02 mV pk … overloaded or
    oscillating', 'still distorted (25 % residual) … Lower the Vy target')."""
    add_ch2(monkeypatch, tones, np.random.default_rng(1))
    t = make_tab()
    t.fstart.setText(fstart)
    t.fstop.setText(fstop)
    t.vy_target.setValue(target)
    run(app, t)
    st = t.status.text()
    assert st.startswith("Done"), st
    f0 = float(fstop) if fstop in ("50", "100") else 100.0
    p = [q for q in t.points if abs(q["freq_hz"] - f0) < 0.01]
    assert p and math.isfinite(p[0]["gain_db"]) and p[0]["distortion"] <= loop_tab.DIST_MAX


@pytest.mark.parametrize("clip", [0.02, 0.03])
def test_fl16_2_clipping_at_100_hz_with_ripple_is_still_refused(app, monkeypatch, clip):
    """FL15-2 kept with ripple harmonics at CH2: a 100 Hz first point clipped at 20 / 30 mV is
    refused as distorted or clipped; its harmonics fall away when the level is lowered."""
    add_ch2(monkeypatch, [(200.0, 0.003), (300.0, 0.002)], np.random.default_rng(1))
    t = make_tab(vy_clip=clip)
    t.fstart.setText("1")
    t.fstop.setText("100")
    run(app, t)
    st = t.status.text()
    assert st.startswith("Error: The output at 100 Hz is ") and "already at" in st, st
    assert "clipped" in st or "distorted" in st
    assert len(t.points) == 0


def test_fl16_2_a_residual_that_does_not_fall_is_not_called_clipping(app, monkeypatch):
    """A residual of mains hum that grows as the level is lowered (here 0.1 + 0.06 V pk of 350
    and 450 Hz buzz, mains harmonics the distortion fit leaves in, on CH2 at the 68.13 Hz
    point only) is hum: the stop says so and does not advise lowering the Vy target (was 'Is
    the amplifier clipping or oscillating? Lower the Vy target.'). Review XC17-1: this test
    used a 13.3 kHz tone, not hum but in effect an oscillation, which now keeps the clipping
    or oscillating stop (test_fix17_loop)."""
    rng = np.random.default_rng(1)
    orig = loop_tab.SimLoop.acquire

    def acq(self, fs, n):
        fs_, x1, x2 = orig(self, fs, n)
        if abs(self.f - 68.13) < 0.1:
            tm = np.arange(len(x2)) / fs_
            for hz, v in ((350.0, 0.1), (450.0, 0.06)):
                x2 = x2 + v * np.cos(2 * np.pi * hz * tm + rng.uniform(0, 2 * np.pi))
            x2 = np.clip(x2, -self.rng_v[1], self.rng_v[1])
            self.last = (fs_, x1, x2)
            if self.caps is not None:
                self.caps[-1] = (fs_, x2)
        return self.last
    monkeypatch.setattr(loop_tab.SimLoop, "acquire", acq)
    t = make_tab()
    t.fstart.setText("20")
    t.fstop.setText("20k")
    run(app, t)
    st = t.status.text()
    assert "68.13 Hz" in st and "did not fall with the level" in st, st
    assert "not distortion" in st and "Lower the Vy target" not in st


# --------------------------------------------------------------------------- FL16-3
class StepDev:
    """A device whose CH2 sine at f is 0.155 V pk in the autorange captures and 0.205 V pk
    after (hum adding at another phase): the range set from the first capture (0.2 V) clips
    the later ones."""
    rate_grid = False
    sample_rate_max = 1e6

    def __init__(self):
        self.k = 0
        self.rng_v = [8.0, 8.0]
        self.should_stop = None
        self.last_timeout = False

    def ranges(self, ch):
        return [0.2, 0.4, 0.8, 2, 4, 8, 20, 40, 80]

    def set_range(self, ch, r):
        self.rng_v[ch] = min(x for x in self.ranges(ch) if x >= r)
        return self.rng_v[ch]

    def set_trigger_timeout(self, s):
        pass

    def acquire(self, fs, n):
        t = np.arange(n) / fs
        a2 = 0.155 if self.k < 2 else 0.205
        self.k += 1
        x1 = np.cos(2 * np.pi * 50.0 * t)
        x2 = a2 * np.cos(2 * np.pi * 50.0 * t + 0.4)
        return fs, np.clip(x1, -self.rng_v[0], self.rng_v[0]), np.clip(x2, -self.rng_v[1],
                                                                          self.rng_v[1])


@pytest.mark.parametrize("mode", ["transfer", "stereo"])
def test_fl16_3_a_later_capture_that_clips_is_measured_again_on_a_larger_range(mode):
    """bode_hs3.measure_point at an averaged point (50 Hz, on the mains): a later capture that
    clips on the range set from the first is not a clipped point; CH2 goes up a range and the
    point is measured again (was clip_ch2 True: the Feedback loop tab's 'The output at 50 Hz
    is clipped already at 32 mV pk')."""
    dev = StepDev()
    rng = [dev.set_range(0, 8), dev.set_range(1, 8)]
    args = SimpleNamespace(mode=mode, mains=50.0, record_length=10000, periods=20,
                           amplitude=1.0)
    r = bode_hs3.measure_point(dev, 50.0, args, rng)
    assert r["captures"] >= bode_hs3.HUM_AVERAGES
    assert not r["clip_ch1"] and not r["clip_ch2"], r
    assert r["range_ch2"] == 0.4
    vout = r["vout_pk"] if mode == "transfer" else r["vout2_pk"]
    assert abs(vout - 0.205) < 0.002


def test_fl16_3_largest_range_still_clips():
    """Nothing larger to go to: the point stays clipped, as before."""
    dev = StepDev()
    dev.ranges = lambda ch: [0.2]
    rng = [8.0, 0.2]
    dev.rng_v = [8.0, 0.2]
    args = SimpleNamespace(mode="transfer", mains=50.0, record_length=10000, periods=20,
                           amplitude=1.0)
    r = bode_hs3.measure_point(dev, 50.0, args, rng)
    assert r["clip_ch2"]


@pytest.mark.parametrize("seed", [105, 106, 108, 110])
def test_fl16_3_50_hz_first_point_with_hum_is_not_refused_as_clipped(app, monkeypatch, seed):
    """FL15-1's case, a 1–50 Hz sweep with 30 mV pk of 50 Hz hum at CH2: the hum phases that
    clipped a later capture of the re-levelled 50 Hz point ('The output at 50 Hz is clipped
    already at 32 mV pk at X. The amplifier may be overloaded…', 4 of 12 runs) end Done."""
    add_ch2(monkeypatch, [(50.0, 0.03)], np.random.default_rng(seed))
    t = make_tab()
    t.fstart.setText("1")
    t.fstop.setText("50")
    run(app, t)
    st = t.status.text()
    assert st.startswith("Done"), st


# --------------------------------------------------------------------------- FL16-4
@pytest.mark.parametrize("wiring, dead, bound", [
    (loop_tab.SERIES_W, False, "target"), (loop_tab.SERIES_W, True, "target"),
    (loop_tab.FOOT_W, False, "cap")])
def test_fl16_4_first_point_near_a_closed_loop_peaking(app, monkeypatch, wiring, dead, bound):
    """Defaults (0.3 V rms target, 2 V rms Vy max), 30 dB of feedback with almost no phase
    margin, the sweep starting at its peaking (231 kHz): the first point is looked at at
    1/FIRST_PROBE of its level first and sized from the gain seen there (at CH2, or at CH1 in
    series injection with CH2's lead off), so it no longer reaches 5.77 V pk (series) or
    5.25 V pk (foot), twice Vy max."""
    log = true_output_log(monkeypatch)
    t = make_tab(wiring=wiring, dead_ch2=dead, feedback_db=30.0)
    t.fstart.setText("231k")
    t.fstop.setText("2M")
    run(app, t)
    st = t.status.text()
    first = [v for f, v, _ in log if abs(f - 231e3) < 1.0]
    lim = (loop_tab.VY_HIGH * t.cfg.vy_target_pk if bound == "target" else t.cfg.vy_cap_pk)
    assert max(first) <= lim, (first, st)
    assert max(v for _, v, _ in log) <= t.cfg.vy_cap_pk, st
    if dead:
        assert st.startswith("Error: No signal at CH2 at 231 kHz, the first point"), st
    else:
        assert st.startswith("Done"), st


@pytest.mark.parametrize("wiring, fstart, probe", [
    (loop_tab.SERIES_W, "20", False), (loop_tab.FOOT_W, "20", False),
    (loop_tab.OPEN_W, "231k", False), (loop_tab.SERIES_W, "231k", True),
    (loop_tab.FOOT_W, "20k", True)])
def test_fl16_4_probe_only_away_from_mid_band_when_closed(app, monkeypatch, wiring, fstart,
                                                          probe):
    """The look at a lower level is only for series injection and the divider foot away from
    mid-band: a 1 kHz first point, and the opened loop anywhere, start at the first point's
    own level as before."""
    levels = []
    orig = loop_tab.SimLoop.start_generator

    def start(self, f, a):
        levels.append(a)
        return orig(self, f, a)
    monkeypatch.setattr(loop_tab.SimLoop, "start_generator", start)
    t = make_tab(wiring=wiring)
    t.fstart.setText(fstart)
    t.fstop.setText("2M")
    t.start()
    w = t.worker
    d0 = w._first_drive(t.cfg.first)
    t0 = time.monotonic()
    while t.is_running() and not levels and time.monotonic() - t0 < 30:
        app.processEvents()
        time.sleep(0.003)
    t.stop()
    while t.is_running():
        app.processEvents()
        time.sleep(0.003)
    app.processEvents()
    gc.collect()
    want = (d0 / loop_tab.FIRST_PROBE if probe else d0) / loop_tab.KDIV_GUESSES[wiring]
    assert levels and math.isclose(levels[0], want, rel_tol=1e-9), (levels, want)
