"""Regressions for the sixth-review Bode / Oscilloscope findings (LIM6-7, LIM6-11,
LIM6-12, BOD6-1 … BOD6-8). Simulation and fake workers only; the HS3 is never opened."""
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                # noqa: E402
import pytest                                                     # noqa: E402
from PySide6.QtWidgets import QApplication                        # noqa: E402

import bode_cal                                                   # noqa: E402
import bode_hs3                                                   # noqa: E402
import scope_tab                                                  # noqa: E402
import tiepie_gui                                                 # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _no_dialogs(monkeypatch):
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(tiepie_gui.QMessageBox, name, staticmethod(lambda *a, **k: None))


def wait_until(app, cond, timeout=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    app.processEvents()
    return cond()


class _FakeScopeWorker:
    def __init__(self):
        self.settings = []

    def isRunning(self):
        return True

    def update_settings(self, s):
        self.settings.append(s)


# ---- LIM6-7: lowered limit pushed when the slider is already below it ----------- #
def test_scope_lowered_limit_reaches_worker_when_slider_already_low(app):
    tab = scope_tab.ScopeTab()
    tab.gen_amp.setValue(4.0)
    tab._set_gen_button(True)
    tab._last_settings = tab.settings()
    fake = _FakeScopeWorker()
    tab.worker = fake
    tab.span.setCurrentText("abc")
    tab._push()
    assert fake.settings == []
    tab.gen_amp.setValue(0.5)          # invalid span: not pushed, worker stays at 4 V
    assert fake.settings == []
    assert tab.gen_amp.value() == pytest.approx(0.5)
    tab.set_gen_amp_limit(1.0)         # slider value (0.5) is not clamped by the limit
    assert fake.settings and fake.settings[-1].gen_amp == pytest.approx(1.0)
    assert fake.settings[-1].gen_on is True
    assert tab._last_settings.gen_amp == pytest.approx(1.0)
    # the fallback also works when no parsed settings are stored yet (never silent)
    tab._last_settings = None
    n = len(fake.settings)
    tab._push_amp_limit(0.3)
    assert len(fake.settings) == n + 1
    assert fake.settings[-1].gen_amp == pytest.approx(0.3)
    tab.close()


# ---- LIM6-11: lowered limit reaches the generator during wait / measure_point -- #
def _bode_cfg(amp=5.0, freqs=(1e3, 2e3)):
    freqs = np.asarray(freqs, float)
    return SimpleNamespace(freqs=freqs, fstart=float(freqs[0]), fstop=float(freqs[-1]),
                           amplitude=amp, resolution=12, simulate=True, mode="transfer",
                           record_length=10000, periods=20, mains=50.0,
                           settle=0.0, settle_periods=0)


def test_bode_lowered_limit_lowers_at_once_during_wait(app, monkeypatch):
    cfg = _bode_cfg(5.0)
    w = tiepie_gui.SweepWorker(cfg)
    devs, sets = [], []
    OrigSim = tiepie_gui.bode_hs3.Simulated

    class HookSim(OrigSim):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            devs.append(self)

        def set_amplitude(self, a):
            sets.append(a)
            return super().set_amplitude(a)

    monkeypatch.setattr(tiepie_gui.bode_hs3, "Simulated", HookSim)
    state = {"triggered": False}
    real_wait = tiepie_gui.wait

    def fake_wait(seconds, should_stop=None):
        if not state["triggered"] and devs[0].amp > 0.5:
            state["triggered"] = True
            w.set_amplitude(0.5)
            aborted = should_stop()
            assert devs[0].amp == pytest.approx(0.5)   # lowered at once
            assert aborted
            raise tiepie_gui.Aborted
        real_wait(0.0, should_stop)

    monkeypatch.setattr(tiepie_gui, "wait", fake_wait)
    pts, failed = [], []
    w.point.connect(pts.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed, failed
    assert state["triggered"]
    assert len(pts) == 2
    assert all(p["vin_pk"] == pytest.approx(0.5, abs=0.02) for p in pts)
    assert sets and sets[-1] == pytest.approx(0.5)


def test_bode_lowered_limit_lowers_at_once_during_measure_point(app, monkeypatch):
    cfg = _bode_cfg(5.0)
    w = tiepie_gui.SweepWorker(cfg)
    sets = []
    state = {"triggered": False}
    OrigSim = tiepie_gui.bode_hs3.Simulated

    class HookSim(OrigSim):
        def set_amplitude(self, a):
            sets.append(a)
            return super().set_amplitude(a)

        def acquire(self, fs, n):
            if not state["triggered"] and self.amp > 0.5:
                state["triggered"] = True
                w.set_amplitude(0.5)       # lowered during the point's capture
            return super().acquire(fs, n)

    monkeypatch.setattr(tiepie_gui.bode_hs3, "Simulated", HookSim)
    monkeypatch.setattr(tiepie_gui, "wait", lambda seconds, should_stop=None: None)
    pts, failed = [], []
    w.point.connect(pts.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed, failed
    assert state["triggered"]
    assert len(pts) == 2
    assert all(p["vin_pk"] == pytest.approx(0.5, abs=0.02) for p in pts)
    assert sets and sets[-1] == pytest.approx(0.5)


# ---- LIM6-12: a calibration sweep with a changed amplitude is not stored ------- #
def test_bode_calibration_refused_when_amplitude_changed_mid_sweep(app, monkeypatch):
    class HookWorker(tiepie_gui.SweepWorker):
        def __init__(self, cfg):
            super().__init__(cfg)
            self._n = 0
            self.point.connect(self._after_point)

        def _after_point(self, r):
            self._n += 1
            if self._n == 1:
                self.set_amplitude(0.5)     # Amplifier limit lowered after point 1

    monkeypatch.setattr(tiepie_gui, "SweepWorker", HookWorker)
    tab = tiepie_gui.BodeTab()
    tab.simulate.setChecked(True)
    tab.fstart.setText("100")
    tab.fstop.setText("1k")
    tab.points.setValue(2)
    tab.start_sweep(calibrate=True)
    assert wait_until(app, lambda: not tab.is_running() and not tab._calibrating, 15)
    for _ in range(10):
        app.processEvents()
        time.sleep(0.005)
    st = tab.status.text()
    assert "Calibration not stored" in st and "amplitude" in st, st
    assert tab.cal == {}
    used = [r["vin_pk"] for r in tab.results]
    assert used and used[0] == pytest.approx(1.0, abs=0.02)
    assert any(v == pytest.approx(0.5, abs=0.02) for v in used[1:]), used
    tab.close()


# ---- BOD6-1: Stop while "Opening instrument…" never starts the generator ------- #
@pytest.mark.parametrize("where", ["open", "setup"])
def test_bode_stop_while_opening_skips_the_generator(app, monkeypatch, where):
    holder = {}

    class FakeSim:
        def __init__(self, resolution=12):
            self.closed = False
            self.generator_started = False
            holder["dev"] = self
            if where == "open":
                holder["w"].stop()

        def set_range(self, ch, r):
            return r

        def set_generator_trigger(self, on):
            if where == "setup":
                holder["w"].stop()

        def start_generator(self, f, a):
            self.generator_started = True
            return f

        def set_frequency(self, f):
            return f

        def set_amplitude(self, a):
            return a

        def close(self):
            self.closed = True

    monkeypatch.setattr(tiepie_gui.bode_hs3, "Simulated", FakeSim)
    w = tiepie_gui.SweepWorker(_bode_cfg(1.0))
    holder["w"] = w
    statuses, failed = [], []
    w.status.connect(statuses.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed, failed
    assert "Stopped" in statuses
    assert not any("Sweeping" in s for s in statuses)
    dev = holder["dev"]
    assert not dev.generator_started
    assert dev.closed


# ---- BOD6-2: singular frequencies refused at Start; empty Nyquist note omitted -- #
def test_bode_refuses_singular_frequency_at_start(app, monkeypatch):
    shown = []
    monkeypatch.setattr(tiepie_gui.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: shown.append(a)))
    tab = tiepie_gui.BodeTab()
    tab.simulate.setChecked(True)
    tab.mode.setCurrentText(tiepie_gui.MODE_TRANSFER)
    tab.resolution.setCurrentText("16")
    tab.fstart.setText("97.65625k")
    tab.fstop.setText("100k")
    tab.points.setValue(1)
    tab.start_sweep()
    assert shown, "the singular frequency was not refused at Start"
    msg = shown[-1][2]
    assert "97.65625" in msg and "16 bit" in msg and "12 bit" in msg
    assert tab.worker is None
    cfg = SimpleNamespace(resolution=16, record_length=10000, periods=20,
                          freqs=[97656.25])
    assert tiepie_gui.BodeTab._singular_frequency(cfg) == pytest.approx(97656.25)
    cfg.resolution = 12
    assert tiepie_gui.BodeTab._singular_frequency(cfg) is None
    tab.close()


def test_bode_finished_does_not_append_an_empty_nyquist_note(app):
    tab = tiepie_gui.BodeTab()
    tab.raw_results[:] = [dict(freq_hz=97656.25, aliased=True,
                               clip_ch1=False, clip_ch2=False)]
    tab._cfg = SimpleNamespace(mode="transfer", resolution=16, fstop=97656.25)
    tab.status.setText("Done")
    tab._on_finished()
    assert tab.status.text() == "Done"
    tab._cfg = SimpleNamespace(mode="transfer", resolution=16, fstop=200e3)
    tab.status.setText("Done")
    tab._on_finished()
    assert "⚠ 1 point(s)" in tab.status.text() and "aliasing" in tab.status.text()
    tab._cfg = None
    tab.raw_results.clear()
    tab.close()


# ---- BOD6-3: normalised view keeps CH2's clip and uncalibrated marks ----------- #
def _stereo_points():
    base = dict(range_ch1=2.0, range_ch2=2.0, calibrated=False, mode="stereo",
                vin_pk=1.0, vout_pk=0.9, vout2_pk=0.8, captures=1, clip_ch1=False)
    pts = []
    for f, g, g2, clip in ((100.0, -1.0, -4.0, True), (1000.0, -2.0, -6.0, False),
                           (3000.0, -3.0, -8.0, False)):
        pts.append(dict(base, freq_hz=f, gain_db=g, phase_deg=0.0, gain2_db=g2,
                        phase2_deg=1.0, clip_ch2=clip))
    return pts


def _feed(tab, points):
    tab.raw_results.clear()
    tab.results.clear()
    tab._cfg = SimpleNamespace(simulate=True, mode=points[0]["mode"])
    for p in points:
        tab._on_point(dict(p))


def test_bode_normalised_view_draws_ch2_clip_marks_on_main_axes(app):
    tab = tiepie_gui.BodeTab()
    tab.ref_freq.setText("1k")
    _feed(tab, _stereo_points())
    tab.view.setCurrentIndex(tiepie_gui.VIEW_NORM)
    app.processEvents()
    gain_mark = tab.clip_marks_norm[tab.gain_plot]
    phase_mark = tab.clip_marks_norm[tab.phase_plot]
    assert gain_mark in tab.gain_plot.getPlotItem().items
    assert phase_mark in tab.phase_plot.getPlotItem().items
    off = tab._summ[1].gain_db
    for mark in (gain_mark, phase_mark):
        xs, ys = mark.getData()
        assert list(xs) == [pytest.approx(np.log10(100.0))]
    assert gain_mark.getData()[1][0] == pytest.approx(-4.0 - off)
    assert phase_mark.getData()[1][0] == pytest.approx(1.0)
    # the hidden CH2 axes carry no stale side-1 marks in this view
    assert len(tab.clip_marks[tab.gain_plot, 1].getData()[0]) == 0
    tab.close()


def test_bode_normalised_view_draws_ch2_uncal_marks_on_main_axes(app):
    tab = tiepie_gui.BodeTab()
    tab.ref_freq.setText("1k")
    cal = bode_cal.Calibration("stereo", [
        dict(freq_hz=f, gain_db=0.0, phase_deg=0.0, gain2_db=0.0, phase2_deg=0.0,
             range_ch1=2.0, range_ch2=2.0) for f in (100.0, 500.0)],
        1.0, 12, simulated=True)
    tab.cal["stereo-sim"] = cal
    tab.apply_cal.setChecked(True)
    _feed(tab, _stereo_points())
    tab.view.setCurrentIndex(tiepie_gui.VIEW_NORM)
    app.processEvents()
    off = tab._summ[1].gain_db
    gain_mark = tab.uncal_marks_norm[tab.gain_plot]
    phase_mark = tab.uncal_marks_norm[tab.phase_plot]
    assert gain_mark in tab.gain_plot.getPlotItem().items
    assert phase_mark in tab.phase_plot.getPlotItem().items
    xs, ys = gain_mark.getData()
    assert [float(v) for v in xs] == pytest.approx([np.log10(1000.0), np.log10(3000.0)])
    assert [float(v) for v in ys] == pytest.approx([-6.0 - off, -8.0 - off])
    xs, ys = phase_mark.getData()
    assert [float(v) for v in xs] == pytest.approx([np.log10(1000.0), np.log10(3000.0)])
    assert [float(v) for v in ys] == pytest.approx([1.0, 1.0])
    assert len(tab.uncal_marks[tab.gain_plot, 1].getData()[0]) == 0
    tab.close()


# ---- BOD6-4: CSV columns in the documented order -------------------------------- #
def test_bode_csv_columns_follow_the_documented_order(app, tmp_path):
    tab = tiepie_gui.BodeTab()
    cal = bode_cal.Calibration("stereo", [
        dict(freq_hz=f, gain_db=0.0, phase_deg=0.0, gain2_db=0.0, phase2_deg=0.0,
             range_ch1=2.0, range_ch2=2.0) for f in (100.0, 1000.0)],
        1.0, 12, simulated=True)
    tab.cal["stereo-sim"] = cal
    tab.apply_cal.setChecked(True)
    tab._cfg = SimpleNamespace(simulate=True, mode="stereo", amplitude=1.0)
    raw = dict(freq_hz=500.0, gain_db=-1.0, phase_deg=2.0, gain2_db=-3.0, phase2_deg=4.0,
               vin_pk=1.0, vout_pk=0.9, vout2_pk=0.8, fs=1e6, range_ch1=2.0,
               range_ch2=2.0, captures=1, clip_ch1=False, clip_ch2=False,
               trigger_timeouts=0, aliased=False)
    tab._on_point(raw)
    path = str(tmp_path / "bode.csv")
    bode_hs3.save_csv(tab.results, path)
    with open(path, encoding="utf-8") as fh:
        header = fh.readline().strip().split(",")
    assert header == [
        "freq_hz", "gain_db", "phase_deg", "vin_pk", "vout_pk", "fs",
        "range_ch1", "range_ch2", "captures", "clip_ch1", "clip_ch2",
        "gain2_db", "phase2_deg", "vout2_pk", "mode", "calibrated",
        "cal_range_differs", "aliased", "trigger_timeouts"]
    tab.close()


# ---- BOD6-5: Stop Generator with an invalid field keeps the error status -------- #
def test_scope_stop_generator_keeps_the_parse_error_status(app):
    tab = scope_tab.ScopeTab()
    tab.simulate.setChecked(True)
    tab.gen_btn.setChecked(True)
    try:
        assert wait_until(app, lambda: tab.is_running() and
                          "Output:" in tab.gen_actual.text(), 10)
        tab.span.setCurrentText("abc")
        tab._on_gen_toggled(False)
        assert tab._status_is_error()
        assert "Can't read time" in tab.status.text()
        # the worker applies gen_on=False and reports "Running…" again
        for _ in range(50):
            app.processEvents()
            time.sleep(0.01)
        assert tab._status_is_error()
        assert "Can't read time" in tab.status.text()
    finally:
        tab.stop_acquisition(wait=True)
        app.processEvents()
        tab.close()


# ---- BOD6-6: failed Start Generator reverts the button ------------------------- #
def test_scope_start_generator_reverts_the_button_on_a_parse_error(app):
    tab = scope_tab.ScopeTab()
    fake = _FakeScopeWorker()
    tab.worker = fake
    tab._last_settings = scope_tab.ScopeSettings(gen_on=False)
    tab.span.setCurrentText("abc")
    tab.gen_btn.setChecked(True)        # Start Generator while running
    assert not tab.gen_btn.isChecked()
    assert tab.gen_btn.text() == "Start Generator"
    assert fake.settings == []
    assert tab._status_is_error()
    tab.close()


# ---- BOD6-7: DC/Noise ignore a stale invalid Frequency field -------------------- #
@pytest.mark.parametrize("wave", ["DC", "Noise"])
def test_scope_dc_and_noise_ignore_an_invalid_frequency_field(app, wave):
    tab = scope_tab.ScopeTab()
    tab.gen_wave.setCurrentText(wave)
    assert not tab.gen_freq.isEnabled()
    tab.gen_freq.setText("abc")
    fake = _FakeScopeWorker()
    tab.worker = fake
    tab._last_settings = scope_tab.ScopeSettings(gen_wave=wave, gen_on=True)
    s = tab.settings()
    assert s.gen_wave == wave and isinstance(s.gen_freq, float)
    tab._on_gen_toggled(True)
    assert fake.settings and fake.settings[-1].gen_wave == wave
    tab.gen_wave.setCurrentText("Sine")                 # Sine still validates it
    with pytest.raises(ValueError):
        tab.settings()
    tab.close()


# ---- BOD6-8: one channel's range / toggle resets only its own Y axis ----------- #
def _yr(vb):
    lo, hi = vb.viewRange()[1]
    return lo, hi


def test_scope_channel_range_and_toggle_reset_only_that_axis(app):
    tab = scope_tab.ScopeTab()
    tab.vb1.setYRange(-1.0, 1.0, padding=0)
    tab.vb2.setYRange(-2.0, 2.0, padding=0)
    tab.ch_range[0].setCurrentIndex(0)                  # CH1 to ±0.2 V
    lo1, hi1 = _yr(tab.vb1)
    lo2, hi2 = _yr(tab.vb2)
    assert hi1 == pytest.approx(0.2 * 1.04, rel=1e-3) and lo1 == pytest.approx(-hi1)
    assert (lo2, hi2) == (pytest.approx(-2.0), pytest.approx(2.0))

    tab.vb1.setYRange(-0.5, 0.5, padding=0)
    tab.vb2.setYRange(-3.0, 3.0, padding=0)
    tab.ch_en[1].setChecked(False)                      # toggling CH2 resets only CH2
    assert _yr(tab.vb1) == (pytest.approx(-0.5), pytest.approx(0.5))
    lo2, hi2 = _yr(tab.vb2)
    assert hi2 == pytest.approx(8.0 * 1.04, rel=1e-3) and lo2 == pytest.approx(-hi2)

    tab.vb1.setYRange(-0.4, 0.4, padding=0)
    tab.vb2.setYRange(-4.0, 4.0, padding=0)
    tab.reset_y_btn.click()                             # Reset Y axes resets both
    lo1, hi1 = _yr(tab.vb1)
    lo2, hi2 = _yr(tab.vb2)
    assert hi1 == pytest.approx(0.2 * 1.04, rel=1e-3) and lo1 == pytest.approx(-hi1)
    assert hi2 == pytest.approx(8.0 * 1.04, rel=1e-3) and lo2 == pytest.approx(-hi2)
    tab.close()
