"""Fourteenth review findings for the Feedback loop tab (FL14-1, FL14-2, XC14-1 … XC14-3).

Simulation only: nothing here opens the HS3. Qt offscreen; the settings store and QSettings
are sandboxed in tmp_path.
"""
import gc
import math
import os
import sys
import time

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
    def __init__(self):
        self.lim, self.pmax = 12.0, 15.0

    def load_ohm(self):
        return 8.0

    def max_power_w(self):
        return self.pmax

    def gen_limit_vpk(self):
        return self.lim

    def mains_hz(self):
        return 50.0

    def dut_name(self):
        return "Test amp"

    def dut_notes(self):
        return ""


def make_tab(ppd=6, wiring=loop_tab.OPEN_W, **sim):
    t = loop_tab.LoopTab()
    t.setup = FakeSetup()
    t.update_from_setup()
    t.simulate.setChecked(True)
    t.ppd.setValue(ppd)
    t.wiring_sel.setCurrentIndex(wiring)
    t._sim_kw = dict(sim)
    return t


def run(app, t, timeout=120.0):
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


LOW_RES = dict(f_hf=100e3, f_res=150e3, extra=((1e9, 200e3),))


# --------------------------------------------------------------------------- FL14-1
@pytest.mark.parametrize("wiring, model, fstart, first", [
    (loop_tab.SERIES_W, dict(c_load=0.47e-6), "100k", "100 kHz"),
    (loop_tab.FOOT_W, dict(c_load=0.47e-6), "100k", "100 kHz"),
    (loop_tab.SERIES_W, LOW_RES, "73.6k", "73.6 kHz"),
    (loop_tab.FOOT_W, dict(c_load=2e-6), "63k", "63 kHz"),
])
def test_fl14_1_closed_loop_first_point_is_not_driven_blind(app, monkeypatch, wiring, model,
                                                            fstart, first):
    """Series injection and the divider foot, CH2's lead off, a sweep starting near the
    closed loop's peaking (a C across the load, a low OPT resonance): the first point is not
    measured once more higher, so the true output stays within twice the target (was 9.1 ×,
    8.3 ×, 27 × and 18 × the target, up to 4 × the Vy max cap)."""
    log = true_output_log(monkeypatch)
    t = make_tab(ppd=12, wiring=wiring, dead_ch2=True, **model)
    t.fstart.setText(fstart)
    t.fstop.setText("2M")
    run(app, t)
    st = t.status.text()
    worst = max(v for _, v, _ in log)
    assert worst <= loop_tab.VY_HIGH * t.cfg.vy_target_pk, (worst, st)
    assert worst <= t.cfg.vy_cap_pk
    assert st.startswith(f"Error: No signal at CH2 at {first}, the first point ("), st
    assert "Either CH2's lead is off, or |T| may be too small there" in st
    assert t.worker.dev.amp == 0.0


def test_fl14_1_retry_is_sized_for_the_largest_plausible_gain(app):
    """The blind retry gives at most twice the target at GAIN_MAX: with the loop closed that
    is below the first point's own level (no retry), with it opened above (FL13-4 kept)."""
    for wiring in (loop_tab.OPEN_W, loop_tab.SERIES_W, loop_tab.FOOT_W):
        c = type("C", (), dict(wiring=wiring, vx_max=1.0, vy_target_pk=0.3 * math.sqrt(2),
                               rk=220.0, rfb=4700.0, cfb=0.0))()
        w = loop_tab.LoopWorker(c)
        zr = w._zr(1e5) if wiring == loop_tab.FOOT_W else 1.0
        vx = w._first_retry_drive(1e5)
        assert vx * loop_tab.GAIN_MAX * zr <= loop_tab.VY_HIGH * c.vy_target_pk * 1.0001
        if wiring == loop_tab.OPEN_W:
            assert vx > 1.5 * w._first_drive(1e5)
        else:
            assert vx < w._first_drive(1e5)


# --------------------------------------------------------------------------- XC14-1
@pytest.mark.parametrize("target, model", [(1.0, dict(feedback_db=30.0)),
                                           (1.0, dict(feedback_db=26.0, cp=100e-12)),
                                           (0.7, dict(feedback_db=30.0))])
def test_xc14_1_opened_loop_retry_with_lots_of_feedback(app, monkeypatch, target, model):
    """Loop opened, 26–30 dB of feedback (|T(12 kHz)| 13–16), a 12 kHz – 2 MHz sweep, CH2's
    lead off: the one blind retry keeps the true output under the target and the Vy max cap
    (was 4.46 V pk, 1.58 × the 2.83 V pk cap, at 1 V rms and 30 dB). The refusal no longer
    claims |T| is small there: the lead may as well be off."""
    log = true_output_log(monkeypatch)
    t = make_tab(ppd=12, dead_ch2=True, **model)
    t.fstart.setText("12k")
    t.fstop.setText("2M")
    t.vy_target.setValue(target)
    t.vy_max.setValue(2.0)
    run(app, t)
    st = t.status.text()
    worst = max(v for _, v, _ in log)
    assert worst <= t.cfg.vy_target_pk, (worst, st)
    assert worst <= 0.5 * t.cfg.vy_cap_pk
    assert st.startswith("Error: No signal at CH2 at 12 kHz, the first point, even measured "
                         "once more higher"), st
    assert "Either CH2's lead is off" in st
    assert t.worker.dev.amp == 0.0


# --------------------------------------------------------------------------- FL14-2
@pytest.mark.parametrize("wiring", [loop_tab.OPEN_W, loop_tab.FOOT_W, loop_tab.SERIES_W])
@pytest.mark.parametrize("alive_last", [1, 2])
def test_fl14_2_lead_back_during_an_averaged_point(app, monkeypatch, wiring, alive_last):
    """CH2's lead comes off at 146.8 Hz and back for the last one or two of the 8 captures
    of the 100 Hz point (averaged: near a mains harmonic). The mixed reading is not re-levelled
    up from: the point is measured once more and the run ends Done at the target (was 8 × the
    target and 'Stopped: the amplifier output reached 2.4 V rms at 100 Hz', opened loop and
    divider foot; 3.4 × series)."""
    state = dict(off=False, on=0)

    def hook(dev):
        if abs(dev.f - 146.78) < 0.1:
            state["off"] = True
        if state["off"] and abs(dev.f - 100.0) < 0.1:
            state["on"] += 1
        dev.dead_ch2 = state["off"] and not state["on"] > 8 - alive_last
    log = true_output_log(monkeypatch, hook)
    t = make_tab(ppd=12, wiring=wiring)
    run(app, t)
    st = t.status.text()
    worst = max(v for _, v, _ in log)
    assert worst <= loop_tab.VY_HIGH * t.cfg.vy_target_pk, (worst, st)
    assert st.startswith("Done"), st
    assert state["on"] > 8                               # it was measured again
    p100 = [p for p in t.points if abs(p["freq_hz"] - 100.0) < 0.1]
    assert p100 and not p100[0]["dead_ch2"] and p100[0]["captures"] > 1
    assert abs(p100[0]["vy_pk"] / t.cfg.vy_target_pk - 1) < 0.2


# --------------------------------------------------------------------------- XC14-2
@pytest.mark.parametrize("wiring", [loop_tab.OPEN_W, loop_tab.SERIES_W, loop_tab.FOOT_W])
@pytest.mark.parametrize("hum", [0.005, 0.03])
def test_xc14_2_mains_hum_is_not_distortion(app, wiring, hum):
    """5–30 mV pk of 50 Hz hum at CH2 (the opened loop's secondary): the sweep runs, with the
    distortion residual near the hum-free value (was: 'The output at 1 kHz is distorted (11 %
    residual) already at 5.03 mV pk at X' at 5 mV pk, 53–65 % at 30 mV pk)."""
    t = make_tab(wiring=wiring, hum=hum)
    run(app, t)
    st = t.status.text()
    assert st.startswith("Done"), st
    assert max(p["distortion"] for p in t.points) < 0.3 * loop_tab.DIST_MAX
    # an output that clips is still refused with that hum
    del t
    gc.collect()
    t = make_tab(wiring=wiring, hum=hum, vy_clip=0.02)
    run(app, t)
    st = t.status.text()
    assert "already at" in st and ("clipped" in st or "distorted" in st), st
    assert len(t.points) == 0


@pytest.mark.parametrize("target, hum", [(0.05, 0.02), (0.03, 0.03)])
def test_xc14_2_near_hum_at_averaged_points(app, target, hum):
    """Hum within 1.5 bins of a point (48.7, 51.1 and 53.6 Hz: averaged) is fitted for the
    residual as well (was: 'Stopped: the output at 53.6 Hz was still distorted (64 % residual)
    after lowering the injected level 3 times' at Vy target 0.05 V rms and 20 mV pk of hum;
    at 51.09 Hz with 111 % at 0.03 V rms and 30 mV pk). With hum near the output's size the
    captures of an averaged point differ by the hum alone, which FL14-2's per-capture test
    fits away: no point is taken for a lead coming and going."""
    t = make_tab(ppd=48, hum=hum)
    t.fstart.setText("20")
    t.fstop.setText("300")
    t.vy_target.setValue(target)
    run(app, t)
    st = t.status.text()
    assert st.startswith("Done"), st
    near = [q for q in t.points if 48 < q["freq_hz"] < 54]
    assert len(near) == 3 and all(q["captures"] > 1 for q in near)
    assert max(q["distortion"] for q in near) < 0.3 * loop_tab.DIST_MAX
    assert sum(q["captures"] > 1 for q in t.points) >= 10
    assert not any(q["dead_ch2"] for q in t.points)


def test_xc14_2_hum_terms_of_the_residual(app):
    """dist_hum: every mains harmonic up to DIST_HUM_HARMONICS, far or near, not one within
    DIST_HUM_SEP bins of f; bode_hs3.hum_terms itself is unchanged."""
    import bode_hs3
    fs, n = 195312.5, 10000                       # 1 kHz, 16 bit: T = 51.2 ms
    assert loop_tab.dist_hum(1000.0, fs, n, 50.0) == [50.0 * k for k in range(1, 7)]
    assert bode_hs3.hum_terms(1000.0, fs, n, 50.0)[0] == [250.0]
    t_rec = 20 / 53.6
    near = loop_tab.dist_hum(53.6, 53.6 * n / 20, n, 50.0)
    assert 50.0 in near and abs(53.6 - 50.0) * t_rec < 1.5
    assert 100.0 not in loop_tab.dist_hum(100.0, 100.0 * n / 20, n, 50.0)
    assert loop_tab.dist_hum(1000.0, fs, n, 0.0) == []


# --------------------------------------------------------------------------- XC14-3
@pytest.mark.parametrize("fstart, fstop, first", [("1", "50", "50 Hz"), ("2", "60", "60 Hz")])
def test_xc14_3_lf_only_sweep_with_ch2_off(app, fstart, fstop, first):
    """A sweep wholly below mid-band with CH2 off: the refusal names the lead and the wiring,
    not '|T| may be too small there … start the sweep nearer 1 kHz' (|T(50 Hz)| is about 7.5).
    Far above mid-band the sentence stays (FL13-4)."""
    t = make_tab(dead_ch2=True)
    t.fstart.setText(fstart)
    t.fstop.setText(fstop)
    run(app, t)
    st = t.status.text()
    assert st.startswith(f"Error: No signal at CH2 at {first}, the first point (Vy "), st
    assert "may be too small" not in st and "nearer 1 kHz" not in st
    assert "Check that CH2 is on the secondary tap" in st
