"""Fifteenth review findings for the Feedback loop tab (FL15-1 … FL15-4, XC15-2, XC15-3).

Simulation only: nothing here opens the HS3. Qt offscreen; the settings store and QSettings
are sandboxed in tmp_path.
"""
import gc
import math
import os
import sys
import time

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


def run(app, t, timeout=180.0):
    t.start()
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


def add_hum(monkeypatch, hum_vpk, hum_hz, drift=None):
    """CH2 (and the per-capture log) gets hum_vpk of hum at hum_hz: at a random phase in each
    capture, or (drift = (gap s, phase)) locked to CH1's phase and advancing by
    2π (hum_hz − f) per second of captures plus gap, as real hum against the generator."""
    orig = loop_tab.SimLoop.acquire
    clk = [0.0]

    def acq(self, fs, n):
        fs_, x1, x2 = orig(self, fs, n)
        tm = np.arange(len(x2)) / fs_
        if drift is None:
            ph = self.rng.uniform(0, 2 * np.pi)
        else:
            w = 2 * np.pi * self.f * tm
            cc = np.linalg.lstsq(np.c_[np.cos(w), np.sin(w)], x1, rcond=None)[0]
            ph = (math.atan2(-cc[1], cc[0]) + drift[1]
                  + 2 * np.pi * (hum_hz - self.f) * clk[0])
            clk[0] += len(x2) / fs_ + drift[0]
        x2 = x2 + hum_vpk * np.cos(2 * np.pi * hum_hz * tm + ph)
        self.last = (fs_, x1, x2)
        if self.caps is not None:
            self.caps[-1] = (fs_, x2)
        return self.last
    monkeypatch.setattr(loop_tab.SimLoop, "acquire", acq)


# --------------------------------------------------------------------------- FL15-1 / XC15-2
@pytest.mark.parametrize("fstop, hum, hum_hz, true_db", [
    ("50", 0.02, 50.0, 17.4), ("50", 0.03, 50.0, 17.4),
    ("100", 0.03, 100.0, 18.7), ("100", 0.05, 100.0, 18.7)])
def test_fl15_1_first_point_on_a_mains_harmonic(app, monkeypatch, fstop, hum, hum_hz,
                                                true_db):
    """An LF-only sweep whose first point is exactly 50 Hz (50 Hz hum) or 100 Hz (the
    rectifier's 100 Hz ripple) with the opened loop's normal 20–50 mV pk of hum: the hum is in
    f's own term of each averaged capture, so their amplitudes differ 2:1 and more. That is not
    a lead coming and going: the run ends Done with a valid first point (was 'No signal at CH2
    at 50 Hz, the first point (Vy 42.4 mV pk …)' and 'Hardly any loop gain at CH2: |T| at
    100 Hz is no signal (Vy 44.4 mV pk …)')."""
    log = true_output_log(monkeypatch, lambda dev: setattr(dev, "mains", hum_hz))
    t = make_tab(hum=hum)
    t.fstart.setText("1")
    t.fstop.setText(fstop)
    run(app, t)
    st = t.status.text()
    assert st.startswith("Done"), st
    p0 = t.points[0]
    assert abs(p0["freq_hz"] - float(fstop)) < 1e-6 and p0["captures"] > 1
    assert not p0["dead_ch2"] and abs(p0["gain_db"] - true_db) < 3.0, p0["gain_db"]
    assert max(v for _, v, _ in log) <= loop_tab.VY_HIGH * t.cfg.vy_target_pk


@pytest.mark.parametrize("hum, target, drift", [
    (0.06, 0.1, None), (0.2, 0.3, None), (0.06, 0.1, (0.5, 0.0)), (0.06, 0.1, (0.5, 3.0))])
def test_fl15_1_100_hz_grid_point_with_ripple(app, monkeypatch, hum, target, drift):
    """XC15-2: the 100 Hz point (on every grid) with 100 Hz ripple at CH2 near half the output,
    at a random phase per capture or drifting slowly against the generator (mains 0.05 Hz
    high): kept, not 'CH2 came back during the point' and left out as 'no signal at CH1 or
    CH2' (which also halved the next point's level)."""
    add_hum(monkeypatch, hum, 100.0 if drift is None else 100.1, drift)
    t = make_tab()
    t.fstart.setText("20")
    t.fstop.setText("20k")
    t.vy_target.setValue(target)
    msgs = []
    run_start = t.start

    def start():
        run_start()
        t.worker.status.connect(msgs.append)
    t.start = start
    run(app, t)
    st = t.status.text()
    assert st.startswith("Done") and "without a valid T" not in st, st
    p100 = [p for p in t.points if abs(p["freq_hz"] - 100.0) < 0.01]
    assert p100 and not p100[0]["dead_ch2"] and math.isfinite(p100[0]["gain_db"])
    assert not any("came back" in m for m in msgs), msgs


@pytest.mark.parametrize("wiring", [loop_tab.OPEN_W, loop_tab.FOOT_W, loop_tab.SERIES_W])
def test_fl15_1_lead_back_with_hum_on_f_is_still_bounded(app, monkeypatch, wiring):
    """FL14-2 kept where the 2:1 test is now skipped: CH2's lead comes off at 146.8 Hz, picks up
    30 mV pk of 100 Hz hum while off (so no capture of the 100 Hz point is without signal) and
    comes back for the last of its 8 captures. The up re-level is sized from the largest
    capture, so the output stays within twice the target (8 × from the average)."""
    state = dict(off=False, on=0)

    def hook(dev):
        dev.mains = 100.0                         # the simulator's hum at 100 Hz
        if abs(dev.f - 146.78) < 0.1:
            state["off"] = True
        if state["off"] and abs(dev.f - 100.0) < 0.1:
            state["on"] += 1
        dev.dead_ch2 = state["off"] and not state["on"] > 7
    log = true_output_log(monkeypatch, hook)
    t = make_tab(wiring=wiring, hum=0.03)
    t.fstart.setText("20")
    t.fstop.setText("20k")
    run(app, t)
    st = t.status.text()
    worst = max(v for _, v, _ in log)
    assert worst <= loop_tab.VY_HIGH * t.cfg.vy_target_pk, (worst, st)
    assert state["on"] > 8
    assert st.startswith("Done"), st


def test_fl15_1_hum_on_f(app):
    """hum_on_f: a mains harmonic within MIX_HUM_SEP bins of f (50, 100, 51.1, 146.8 Hz), not
    53.6 Hz (1.3 bins: the 2:1 test stays there), 75 Hz or 1 kHz."""
    n = 10000
    for f, near in ((50.0, True), (100.0, True), (51.09, True), (146.78, True),
                    (53.6, False), (75.0, False), (1000.0, False)):
        fs = f * n / 20
        assert loop_tab.hum_on_f(f, fs, n, 50.0) is near, f
    assert not loop_tab.hum_on_f(100.0, 100.0 * n / 20, n, 0.0)


# --------------------------------------------------------------------------- FL15-2
@pytest.mark.parametrize("clip", [0.02, 0.03])
def test_fl15_2_clipping_at_a_100_hz_first_point(app, clip):
    """A 1–100 Hz sweep whose 100 Hz first point is clipped (vy_clip 20 / 30 mV, below its
    44 mV output): refused as distorted, as at 4e33a82 (was accepted with 7.1 % / 3.6 %
    residual and |T| 13.8 / 16.8 dB against a true 18.7 dB: dist_hum fitted 200 and 300 Hz,
    the clipping's own harmonics, as hum)."""
    t = make_tab(vy_clip=clip)
    t.fstart.setText("1")
    t.fstop.setText("100")
    run(app, t)
    st = t.status.text()
    assert st.startswith("Error: The output at 100 Hz is ") and "already at" in st, st
    assert "clipped" in st or "distorted" in st
    assert len(t.points) == 0


def test_fl15_2_harmonics_of_f_are_not_fitted_as_hum(app):
    """dist_hum leaves out a mains harmonic above the 2nd within DIST_HARM_SEP bins of f's
    2nd or 3rd harmonic (100 Hz: 200 and 300 Hz; 120 Hz at 60 Hz mains: 240 and 360 Hz; 50 Hz:
    150 Hz), and the residual of a clipped sine there is read in full again. The mains
    fundamental and 2nd harmonic stay fitted, and so does all hum at 1 kHz (XC14-2)."""
    n = 10000

    def terms(f, mains):
        return loop_tab.dist_hum(f, f * n / 20, n, mains)
    assert terms(100.0, 50.0) == [50.0, 150.0, 250.0]
    assert terms(120.0, 60.0) == [60.0, 180.0, 300.0]
    assert terms(50.0, 50.0) == [100.0, 200.0, 250.0, 300.0]
    assert terms(150.0, 50.0) == [50.0, 100.0, 200.0, 250.0]
    assert 50.0 in terms(10.0, 50.0) and 60.0 in terms(20.0, 60.0)
    assert loop_tab.dist_hum(1000.0, 195312.5, n, 50.0) == [50.0 * k for k in range(1, 7)]
    rng = np.random.default_rng(1)
    for f, mains in ((100.0, 50.0), (120.0, 60.0), (100.0, 60.0), (50.0, 50.0)):
        fs = f * n / 20
        tm = np.arange(n) / fs
        x = np.clip(1.3 * np.cos(2 * np.pi * f * tm + 0.3), -1, 1) + rng.normal(0, 1e-3, n)
        p, sigma = bode_hs3._fit_sine(x, fs, f, loop_tab.dist_hum(f, fs, n, mains))
        assert sigma / (abs(p) / math.sqrt(2)) > 0.95 * loop_tab.DIST_MAX, (f, mains)


@pytest.mark.parametrize("hum_hz", [50.0, 100.0])
def test_fl15_2_strong_hum_at_a_50_hz_first_point_is_not_distortion(app, monkeypatch, hum_hz):
    """The mains fundamental and the 100 Hz ripple stay fitted where they are f's own 2nd
    harmonic: a 1–50 Hz sweep with 30 mV pk of either at CH2 ends Done (XC14-2 kept)."""
    true_output_log(monkeypatch, lambda dev: setattr(dev, "mains", hum_hz))
    t = make_tab(hum=0.03)
    t.fstart.setText("1")
    t.fstop.setText("50")
    run(app, t)
    st = t.status.text()
    assert st.startswith("Done"), st
    assert t.points[0]["distortion"] < 0.5 * loop_tab.DIST_MAX


# --------------------------------------------------------------------------- FL15-3
@pytest.mark.parametrize("fstart, target", [("1M", 0.03), ("1M", 0.1)])
def test_fl15_3_hf_start_at_a_low_target(app, monkeypatch, fstart, target):
    """Loop opened, a 1–2 MHz sweep with a working CH2 at Vy targets 0.03 and 0.1 V rms: |T|
    at 1 MHz (−48 dB) is below what the first point sees, and the blind retry is made (it was
    no higher than the first point for targets up to 0.106 V rms, so the run was refused with
    'No signal at CH2 at 1 MHz, the first point (Vy 0.0209 mV pk …)'). Done, as at 4e33a82."""
    log = true_output_log(monkeypatch)
    t = make_tab()
    t.fstart.setText(fstart)
    t.fstop.setText("2M")
    t.vy_target.setValue(target)
    run(app, t)
    st = t.status.text()
    assert st.startswith("Done"), st
    assert math.isfinite(t.points[0]["gain_db"]) and t.points[0]["relevels"] >= 1
    assert max(v for _, v, _ in log) <= loop_tab.VY_HIGH * t.cfg.vy_target_pk


@pytest.mark.parametrize("target, model", [(0.03, {}), (0.1, {}), (0.03, dict(feedback_db=30.0)),
                                           (0.1, dict(feedback_db=30.0))])
def test_fl15_3_retry_with_ch2_dead_stays_bounded(app, monkeypatch, target, model):
    """The same with CH2's lead off: the one blind retry is made ('even measured once more
    higher'), and the true output stays within twice the larger of the target and 0.3 V rms
    (RETRY_VY_MIN) and within Vy max, also from 12 kHz with 30 dB of feedback (|T| 16)."""
    log = true_output_log(monkeypatch)
    for fstart in ("1M", "12k"):
        t = make_tab(dead_ch2=True, **model)
        t.fstart.setText(fstart)
        t.fstop.setText("2M")
        t.vy_target.setValue(target)
        run(app, t)
        st = t.status.text()
        assert "the first point, even measured once more higher" in st, st
        worst = max(v for _, v, _ in log)
        bound = loop_tab.VY_HIGH * max(t.cfg.vy_target_pk, loop_tab.RETRY_VY_MIN)
        assert worst <= bound and worst <= t.cfg.vy_cap_pk, (worst, bound, st)
        log.clear()
        del t
        gc.collect()


def test_fl15_3_retry_is_sized_from_the_larger_of_target_and_retry_vy_min(app):
    """_first_retry_drive at low targets: above the first point's own level (so it is made),
    at most VY_HIGH × max(target, RETRY_VY_MIN) at GAIN_MAX and never above Vy max; from
    0.3 V rms up as before (VY_HIGH × target / GAIN_MAX)."""
    for rms, cap_rms in ((0.03, 2.0), (0.1, 2.0), (0.3, 2.0), (1.0, 2.0), (0.03, 0.1)):
        c = type("C", (), dict(wiring=loop_tab.OPEN_W, vx_max=1.0,
                               vy_target_pk=rms * math.sqrt(2),
                               vy_cap_pk=cap_rms * math.sqrt(2),
                               rk=220.0, rfb=4700.0, cfb=0.0))()
        w = loop_tab.LoopWorker(c)
        vx = w._first_retry_drive(1e6)
        assert vx > 1.5 * w._first_drive(1e6), rms
        out = vx * loop_tab.GAIN_MAX
        assert out <= loop_tab.VY_HIGH * max(c.vy_target_pk, loop_tab.RETRY_VY_MIN) * 1.0001
        assert out <= c.vy_cap_pk * 1.0001
        if rms >= 0.3:
            assert math.isclose(out, loop_tab.VY_HIGH * c.vy_target_pk, rel_tol=1e-9)


# --------------------------------------------------------------------------- FL15-4 / XC15-3
@pytest.mark.parametrize("wiring", [loop_tab.SERIES_W, loop_tab.FOOT_W])
@pytest.mark.parametrize("target, fstart, model", [
    (3.0, "231k", dict(feedback_db=30.0)),
    (2.0, "100k", dict(c_load=0.47e-6)),
    (3.0, "110k", dict(c_load=0.47e-6))])
def test_fl15_4_closed_loop_never_retries_blind(app, monkeypatch, wiring, target, fstart,
                                                model):
    """Series injection and the divider foot with CH2's lead off, Vy target above 1.2 V rms:
    the first point is not measured again blind (was retried: with 30 dB of feedback, almost no
    phase margin, from 231 kHz at 3 V rms the true output went to 15 V pk, past the 9.19 V pk
    Vy max, unwatched). One generator level only, and the refusal does not say 'even measured
    once more higher'."""
    log = true_output_log(monkeypatch)
    levels = []
    orig_set = loop_tab.SimLoop.set_amplitude

    def set_amp(self, a):
        if a > 0:
            levels.append(round(a, 9))
        return orig_set(self, a)
    monkeypatch.setattr(loop_tab.SimLoop, "set_amplitude", set_amp)
    t = make_tab(wiring=wiring, dead_ch2=True, **model)
    t.fstart.setText(fstart)
    t.fstop.setText("2M")
    t.vy_target.setValue(target)
    t.vy_max.setValue(2 * target + 0.5)
    run(app, t)
    st = t.status.text()
    assert st.startswith(f"Error: No signal at CH2 at {fstart.replace('k', ' kHz')}, the first "
                         "point ("), st
    assert "even measured once more" not in st
    assert len(set(levels)) == 1, levels
    assert max(v for _, v, _ in log) <= t.cfg.vy_cap_pk
    assert t.worker.dev.amp == 0.0
