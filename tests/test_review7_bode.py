"""Regressions for the seventh-review Oscilloscope / Bode / DSP findings
(BOD7-1 … BOD7-6, DSP7-1 … DSP7-4, DSP7-8 … DSP7-10, SH7-9).
Simulation and fake workers/devices only; the HS3 is never opened."""
import math
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                # noqa: E402
import pytest                                                     # noqa: E402
from PySide6.QtWidgets import QApplication, QDoubleSpinBox        # noqa: E402

import bode_balance as bb                                         # noqa: E402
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


def wait_until(app, cond, timeout=15.0):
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


# --------------------------------------------------------------------------- BOD7-1
def test_bod7_1_lowered_limit_after_stop_with_invalid_field_stays_off(app):
    tab = scope_tab.ScopeTab()
    try:
        tab.gen_amp.setValue(4.0)
        tab._set_gen_button(True)
        tab._last_settings = tab.settings()
        fake = _FakeScopeWorker()
        tab.worker = fake
        tab.span.setCurrentText("abc")
        tab._on_gen_toggled(False)                  # Stop Generator, span still invalid
        assert fake.settings and fake.settings[-1].gen_on is False
        assert tab._last_settings.gen_on is False
        assert not tab.gen_btn.isChecked() and tab.gen_btn.text() == "Start Generator"
        tab.set_gen_amp_limit(0.5)                  # fallback push while field invalid
        assert fake.settings[-1].gen_on is False    # must not restart the generator
        assert fake.settings[-1].gen_amp == pytest.approx(0.5)
        assert not tab.gen_btn.isChecked()
    finally:
        tab.worker = None
        tab.close()


# --------------------------------------------------------------------------- BOD7-2
def test_bod7_2_dc_offset_clamped_to_generator_limit(app):
    tab = scope_tab.ScopeTab()
    try:
        tab.set_gen_amp_limit(2.0)
        tab.gen_wave.setCurrentText("DC")
        tab.gen_offset.setValue(5.0)
        assert tab.gen_offset.value() == pytest.approx(2.0)
        assert tab.settings().gen_offset == pytest.approx(2.0)
        tab.gen_offset.setValue(-5.0)
        assert tab.settings().gen_offset == pytest.approx(-2.0)
        assert "2" in tab.gen_offset.toolTip() and "generator limit" in \
            tab.gen_offset.toolTip().lower()
    finally:
        tab.close()


def test_bod7_2_waveform_amplitude_plus_offset_stays_within_limit(app):
    tab = scope_tab.ScopeTab()
    try:
        tab.set_gen_amp_limit(4.0)
        tab.gen_amp.setValue(3.0)
        tab.gen_offset.setValue(3.0)                # only 1 V of offset is left
        assert tab.gen_amp.value() == pytest.approx(3.0)
        assert tab.gen_offset.value() == pytest.approx(1.0)
        s = tab.settings()
        assert s.gen_amp + abs(s.gen_offset) <= 4.0 + 1e-9
        # lowering the limit while running pushes the capped offset too
        tab.set_gen_amp_limit(12.0)
        tab.gen_amp.setValue(0.5)
        tab.gen_offset.setValue(5.0)
        tab._set_gen_button(True)
        tab._last_settings = tab.settings()
        fake = _FakeScopeWorker()
        tab.worker = fake
        tab.set_gen_amp_limit(2.0)
        assert fake.settings and fake.settings[-1].gen_offset == pytest.approx(1.5)
        assert fake.settings[-1].gen_amp + abs(fake.settings[-1].gen_offset) \
            <= 2.0 + 1e-9
    finally:
        tab.worker = None
        tab.close()


# --------------------------------------------------------------------------- BOD7-3
def _cal_points():
    return [dict(freq_hz=f, gain_db=-0.05, phase_deg=0.2, range_ch1=2.0, range_ch2=2.0)
            for f in (100.0, 1e3, 1e4)]


def test_bod7_3_probe_snapshot_used_for_derive_and_calibration(app, monkeypatch, tmp_path):
    tab = tiepie_gui.BodeTab()
    try:
        tab.simulate.setChecked(False)
        tab.mode.setCurrentText(tiepie_gui.MODE_TRANSFER)
        tab.cal_folder = str(tmp_path)
        cal = bode_cal.Calibration("transfer", _cal_points(), tab.amplitude.value(), 12,
                                   probes=(1.0, 10.0))
        tab.cal["transfer"] = cal
        # the sweep measured with probes (1, 10); the Amplifier tab now says (10, 1)
        tab._sweep_probes = (1.0, 10.0)
        tab._cfg = SimpleNamespace(simulate=False, mode="transfer", amplitude=1.0,
                                   resolution=12)
        monkeypatch.setattr(tiepie_gui, "probe_factors", lambda: (10.0, 1.0))
        raw = dict(freq_hz=1e3, gain_db=0.95, phase_deg=0.4, vin_pk=1.0, vout_pk=1.0,
                   range_ch1=2.0, range_ch2=2.0, captures=1, clip_ch1=False,
                   clip_ch2=False, mode="transfer")
        tab.raw_results[:] = [raw]
        tab._derive()
        r = tab.results[0]
        assert r["calibrated"] and not r.get("cal_probe_differs")
        assert r["gain_db"] == pytest.approx(1.0, abs=1e-6)
        # label while that sweep is running uses the snapshot too
        tab._running = True
        tab._update_cal_label()
        assert "current probes are ×10" not in tab.cal_label.text()
        tab._running = False
        # storing the calibration records the sweep's probes, not the live ones
        class _FakeSweep:
            _first_amp = 1.0
            _amp_changed = False
        tab.worker = _FakeSweep()
        tab.raw_results[:] = [dict(raw, freq_hz=f) for f in (100.0, 1e3, 1e4)]
        tab._cfg = SimpleNamespace(simulate=False, mode="transfer", amplitude=1.0,
                                   resolution=12, freqs=[100.0, 1e3, 1e4])
        tab._calibrating = True
        tab._store_calibration()
        stored = tab.cal["transfer"]
        assert stored.probes == (1.0, 10.0)
    finally:
        tab.worker = None
        tab.close()


def test_bod7_3_worker_passes_probe_snapshot_to_the_device(app, monkeypatch):
    seen = {}

    class FakeHS3(bode_hs3.Simulated):
        def __init__(self, resolution=12, probes=None):
            seen["probes"] = probes
            super().__init__(noise=0.0, resolution=resolution)

    monkeypatch.setattr(tiepie_gui.bode_hs3, "HS3", FakeHS3)
    monkeypatch.setattr(tiepie_gui, "probe_factors", lambda: (99.0, 99.0))
    cfg = SimpleNamespace(freqs=np.array([1e3]), fstart=1e3, fstop=1e3, amplitude=0.5,
                          resolution=12, simulate=False, mode="transfer", mains=50.0,
                          record_length=10000, periods=20, settle=0.0, settle_periods=0,
                          probes=(1.0, 10.0))
    w = tiepie_gui.SweepWorker(cfg)
    failed, pts = [], []
    w.failed.connect(failed.append)
    w.point.connect(pts.append)
    w.run()
    assert not failed, failed
    assert pts and seen["probes"] == (1.0, 10.0)


# --------------------------------------------------------------------------- BOD7-4
def test_bod7_4_correcting_a_field_clears_the_parse_error_status(app):
    tab = scope_tab.ScopeTab()
    try:
        tab._set_gen_button(True)
        tab._last_settings = tab.settings()
        fake = _FakeScopeWorker()
        tab.worker = fake
        tab.span.setCurrentText("abc")
        tab._on_span_edited()
        assert tab._status_is_error()
        tab.span.setCurrentText("5 ms")
        tab._on_span_edited()
        assert not tab._status_is_error()
        tab._on_worker_status("Running…")
        assert tab.status.text() == "Running…"
        # a clamps notice stays after its own push but is cleared by the next one
        tab.gen_freq.setText("3M")
        tab._on_gen_freq_edited()
        assert tab._status_is_error() and "limited to 2 MHz" in tab.status.text()
        tab.gen_amp.setValue(0.5)
        assert not tab._status_is_error()
    finally:
        tab.worker = None
        tab.close()


# --------------------------------------------------------------------------- BOD7-5
def test_bod7_5_resolution_and_probe_changes_refresh_cal_label(app, monkeypatch):
    tab = tiepie_gui.BodeTab()
    try:
        tab.simulate.setChecked(False)
        tab.mode.setCurrentText(tiepie_gui.MODE_TRANSFER)
        tab.cal["transfer"] = bode_cal.Calibration(
            "transfer", _cal_points(), tab.amplitude.value(), 12, probes=(1.0, 10.0))
        monkeypatch.setattr(tiepie_gui, "probe_factors", lambda: (1.0, 10.0))
        tab._update_cal_label()
        assert "current probes" not in tab.cal_label.text()
        assert "made at 12 bit" not in tab.cal_label.text()
        # Resolution change updates the label immediately
        tab.resolution.setCurrentText("16")
        app.processEvents()
        text = tab.cal_label.text()
        assert "made at 12 bit" in text and "at 16 bit" in text
        # probe factors changed on the Amplifier tab, through MainWindow._apply_setup
        monkeypatch.setattr(tiepie_gui, "probe_factors", lambda: (1.0, 1.0))

        class _Amp:
            def gen_limit_vpk(self):
                return 12.0

            def probe_factors(self):
                return (1.0, 1.0)

        class _Scope:
            def set_gen_amp_limit(self, v):
                pass

            def set_probe_factors(self, k):
                pass

        class _Dist:
            def __init__(self):
                self.amp = QDoubleSpinBox()

            def set_probe_factors(self, k):
                pass

            def update_from_setup(self):
                pass

        class _Other:
            def update_from_setup(self):
                pass

        dummy_spin = QDoubleSpinBox()
        hub = SimpleNamespace(
            amp=_Amp(), bode=tab, scope=_Scope(), dist=_Dist(),
            thd=SimpleNamespace(amplitude=dummy_spin),
            balance=SimpleNamespace(amplitude=dummy_spin, update_from_setup=lambda: None),
            hum=_Other(), power=_Other(), zout=_Other(), xtalk=_Other(), imd=_Other(),
            freq=_Other(), step=_Other(), xy=_Other(), seq=_Other())
        tiepie_gui.MainWindow._apply_setup(hub)
        assert "current probes are ×1" in tab.cal_label.text()
    finally:
        tab.close()


# --------------------------------------------------------------------------- BOD7-6
def test_bod7_6_limit_lowered_while_opening_does_not_refuse_calibration(app, monkeypatch,
                                                                        tmp_path):
    holder = {}
    orig_sim = tiepie_gui.bode_hs3.Simulated

    class HookWorker(tiepie_gui.SweepWorker):
        def __init__(self, cfg):
            super().__init__(cfg)
            holder["w"] = self

    class HookSim(orig_sim):
        def __init__(self, resolution=12):
            super().__init__(resolution=resolution)
            holder["w"].set_amplitude(0.5)          # lowered while opening

    monkeypatch.setattr(tiepie_gui, "SweepWorker", HookWorker)
    monkeypatch.setattr(tiepie_gui.bode_hs3, "Simulated", HookSim)
    tab = tiepie_gui.BodeTab()
    try:
        tab.simulate.setChecked(True)
        tab.cal_folder = str(tmp_path)
        tab.fstart.setText("100")
        tab.fstop.setText("1k")
        tab.points.setValue(2)
        tab.start_sweep(calibrate=True)
        assert wait_until(app, lambda: not tab.is_running() and not tab._calibrating)
        for _ in range(10):
            app.processEvents()
            time.sleep(0.005)
        st = tab.status.text()
        assert "Calibration not stored" not in st, st
        assert tab.cal.get("transfer-sim") is not None
        assert all(r["vin_pk"] == pytest.approx(0.5, abs=0.02) for r in tab.results)
    finally:
        tab.close()


# --------------------------------------------------------------------------- DSP7-1
def test_dsp7_1_balance_polarity_from_relative_reference_phase():
    f = [500.0, 1000.0, 2000.0]
    g = [0.0, 0.0, 0.0]
    p1 = [-91.6, -91.6, -91.6]
    p2 = [-88.4, -88.4, -88.4]
    b = bb.balance_summary(f, g, p1, g, p2, 1e3)
    assert not b.opposite_polarity
    assert abs(b.max_deg) == pytest.approx(3.2, abs=1e-6)
    # a real 180° difference is still opposite polarity with the 180° removed
    b2 = bb.balance_summary(f, g, p1, g, [88.4, 88.4, 88.4], 1e3)
    assert b2.opposite_polarity
    assert abs(b2.max_deg) < 1e-6


# --------------------------------------------------------------------------- DSP7-2
class _JitterSim(bode_hs3.Simulated):
    """Stereo device whose captures start at a random point within ±0.5 sample."""

    def __init__(self, resolution=12):
        super().__init__(noise=0.0, resolution=resolution)
        self.jrng = np.random.default_rng(1234)

    def acquire(self, fs, n):
        if not self.stereo:
            return super().acquire(fs, n)
        delta = self.jrng.uniform(-0.5, 0.5)
        t = (np.arange(n) + delta) / fs
        w = 2 * np.pi * self.f * t
        x1 = 0.5 * np.sin(w + 0.3)
        x2 = 0.5 * np.sin(w + 0.3 + 0.7)
        return fs, x1, x2


def test_dsp7_2_stereo_jitter_does_not_attenuate_gain():
    dev = _JitterSim(resolution=16)
    dev.set_generator_trigger(True)
    dev.set_frequency(80e3)
    args = SimpleNamespace(amplitude=0.5, mode="stereo", mains=0, record_length=10000,
                           periods=20)
    r = bode_hs3.measure_point(dev, 80e3, args,
                               [dev.set_range(0, 8), dev.set_range(1, 8)])
    # old phasor averaging lost about 2.1 dB at 80 kHz / 16 bit
    assert r["gain_db"] == pytest.approx(0.0, abs=0.15)
    assert r["gain2_db"] == pytest.approx(0.0, abs=0.15)
    assert r["vout_pk"] == pytest.approx(0.5, rel=0.01)


# --------------------------------------------------------------------------- DSP7-3
class _TimeoutSim(bode_hs3.Simulated):
    def __init__(self, timeout_every=0, **kw):
        super().__init__(noise=0.0, **kw)
        self.last_timeout = False
        self.n_acq = 0
        self.timeout_every = timeout_every       # 0: every capture times out

    def acquire(self, fs, n):
        fs2, x1, x2 = super().acquire(fs, n)
        self.n_acq += 1
        self.last_timeout = (self.timeout_every == 0
                             or self.n_acq % self.timeout_every == 0)
        if self.last_timeout:
            # a timed-out capture starts at a random phase: rotate both channels alike
            th = 2 * np.pi * self.rng.uniform(0, 1)
            x1, x2 = (x1 * math.cos(th) + x2 * math.sin(th),
                      x2 * math.cos(th) - x1 * math.sin(th))
        return fs2, x1, x2


def test_dsp7_3_all_timed_out_stereo_point_is_invalid():
    dev = _TimeoutSim(resolution=12)
    dev.set_generator_trigger(True)
    dev.set_frequency(1e3)
    args = SimpleNamespace(amplitude=1.0, mode="stereo", mains=0, record_length=10000,
                           periods=20)
    r = bode_hs3.measure_point(dev, 1e3, args,
                               [dev.set_range(0, 8), dev.set_range(1, 8)])
    assert r.get("trigger_failed") is True
    assert r["captures"] == 0 and r["trigger_timeouts"] >= 1
    assert math.isnan(r["gain_db"]) and math.isnan(r["phase_deg"])


def test_dsp7_3_partial_timeouts_are_skipped_not_averaged():
    dev = _TimeoutSim(timeout_every=3, resolution=12)
    dev.set_generator_trigger(True)
    dev.set_frequency(30e3)
    args = SimpleNamespace(amplitude=1.0, mode="stereo", mains=0, record_length=10000,
                           periods=20)
    r = bode_hs3.measure_point(dev, 30e3, args,
                               [dev.set_range(0, 8), dev.set_range(1, 8)])
    assert not r.get("trigger_failed")
    assert r["trigger_timeouts"] >= 1
    # at 30 kHz the simulated stereo channel has a finite gain; the key check is that
    # skipping timed-out captures keeps it in the right range (not a collapsed mean)
    ref = _TimeoutSim(timeout_every=10**9, resolution=12)
    ref.set_generator_trigger(True)
    ref.set_frequency(30e3)
    r_ref = bode_hs3.measure_point(ref, 30e3, args,
                                   [ref.set_range(0, 8), ref.set_range(1, 8)])
    assert not r_ref["trigger_timeouts"] and not r_ref.get("trigger_failed")
    assert r["gain_db"] == pytest.approx(r_ref["gain_db"], abs=0.5)
    assert r["vout_pk"] == pytest.approx(r_ref["vout_pk"], rel=0.05)


def test_dsp7_3_failed_point_excluded_from_bode_summary(app, tmp_path):
    tab = tiepie_gui.BodeTab()
    try:
        good = [dict(freq_hz=f, gain_db=0.0, phase_deg=0.0, vin_pk=1.0, vout_pk=1.0,
                     range_ch1=2.0, range_ch2=2.0, captures=1, clip_ch1=False,
                     clip_ch2=False, mode="transfer") for f in (100.0, 1e3, 10e3)]
        bad = dict(good[1], freq_hz=2e3, gain_db=float("nan"), phase_deg=float("nan"),
                   trigger_failed=True, trigger_timeouts=8, captures=0)
        tab._cfg = SimpleNamespace(simulate=False, mode="transfer")
        tab._sweep_probes = (1.0, 1.0)
        tab.results[:] = good + [bad]
        tab.raw_results[:] = [dict(r) for r in tab.results]
        tab._update_summary()
        assert tab._summ[0] is not None
        assert tab._summ[0].gain_db == pytest.approx(0.0, abs=1e-6)
        path = str(tmp_path / "failed.csv")
        bode_hs3.save_csv(tab.results, path)
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        assert "trigger_failed" in lines[0].split(",")
    finally:
        tab.close()


# --------------------------------------------------------------------------- DSP7-4
def test_dsp7_4_channel_summary_unwraps_phase_before_interpolation():
    s = bb.channel_summary([500.0, 2000.0], [0.0, 0.0], [170.0, -170.0], ref_hz=1000.0)
    assert s.phase_deg == pytest.approx(180.0, abs=0.1)
    assert s.inverted
    s3 = bb.channel_summary([500.0, 1000.0, 2000.0], [0.0, 0.0, 0.0],
                            [170.0, 179.0, -170.0], ref_hz=1000.0)
    assert s3.phase_deg == pytest.approx(179.0, abs=0.1)
    assert s3.inverted


# --------------------------------------------------------------------------- DSP7-8
def test_dsp7_8_gain_only_calibration_is_not_reported_calibrated():
    pts = [dict(freq_hz=f, gain_db=1.0, range_ch1=2.0, range_ch2=2.0)
           for f in (100.0, 1000.0, 10000.0)]
    cal = bode_cal.Calibration("transfer", pts, 1.0, 12)
    r = dict(freq_hz=1000.0, gain_db=2.0, phase_deg=5.0, range_ch1=2.0, range_ch2=2.0)
    out = cal.correct(r)
    assert out["calibrated"] is False and out.get("cal_incomplete")
    assert out["gain_db"] == pytest.approx(2.0)
    # partial stereo calibration (no CH2 curves) does not claim CH2 was corrected
    pts = [dict(freq_hz=f, gain_db=0.0, phase_deg=0.0, range_ch1=2.0, range_ch2=2.0)
           for f in (100.0, 10000.0)]
    cal = bode_cal.Calibration("stereo", pts, 1.0, 12)
    r2 = dict(freq_hz=1000.0, gain_db=1.0, phase_deg=1.0, gain2_db=2.0, phase2_deg=2.0,
              range_ch1=2.0, range_ch2=2.0)
    out2 = cal.correct(r2)
    assert out2["calibrated"] is False and out2.get("cal_incomplete")


# --------------------------------------------------------------------------- DSP7-9
def test_dsp7_9_simulated_quantises_at_the_requested_resolution():
    for bits in (12, 14, 16):
        dev = bode_hs3.Simulated(noise=0.0, resolution=bits)
        dev.set_range(0, 8)
        dev.set_range(1, 8)
        dev.set_frequency(1000.0)
        dev.set_amplitude(1.0)
        fs, x1, x2 = dev.acquire(1e6, 1000)
        q = 2 * 8.0 / 2 ** bits
        assert np.max(np.abs(x1 / q - np.round(x1 / q))) < 1e-9
    # 16-bit points are not all multiples of the old 12-bit step
    q12 = 2 * 8.0 / 2 ** 12
    dev = bode_hs3.Simulated(noise=0.0, resolution=16)
    dev.set_range(0, 8)
    dev.set_range(1, 8)
    dev.set_frequency(1000.0)
    dev.set_amplitude(1.0)
    _fs, x1, _x2 = dev.acquire(1e6, 1000)
    assert np.any(np.abs(x1 / q12 - np.round(x1 / q12)) > 0.01)


# --------------------------------------------------------------------------- DSP7-10
class _DeadCh1Sim(bode_hs3.Simulated):
    def __init__(self, with_noise=False, **kw):
        super().__init__(noise=2e-3 if with_noise else 0.0, **kw)
        self.with_noise = with_noise

    def acquire(self, fs, n):
        t = np.arange(n) / fs
        x1 = np.zeros(n)
        if self.with_noise:
            x1 = self.rng.normal(0, self.noise, n)
        x2 = self.amp * np.cos(2 * np.pi * self.f * t)
        return fs, x1, x2


@pytest.mark.parametrize("with_noise", [False, True])
def test_dsp7_10_dead_ch1_is_flagged_and_not_a_fixed_phasor(with_noise):
    dev = _DeadCh1Sim(with_noise=with_noise, resolution=12)
    dev.set_frequency(1e3)
    dev.set_amplitude(1.0)
    args = SimpleNamespace(amplitude=1.0, mode="transfer", mains=0, record_length=10000,
                           periods=20)
    r = bode_hs3.measure_point(dev, 1e3, args,
                               [dev.set_range(0, 8), dev.set_range(1, 8)])
    assert r.get("dead_ch1") is True
    assert math.isnan(r["gain_db"]) and math.isnan(r["phase_deg"])


def test_dsp7_10_dead_point_is_a_gap_in_the_csv_and_not_in_the_summary(app, tmp_path):
    dead = dict(freq_hz=2e3, gain_db=float("nan"), phase_deg=float("nan"), vin_pk=0.0,
                vout_pk=1.0, fs=1e6, range_ch1=0.2, range_ch2=2.0, captures=1,
                clip_ch1=False, clip_ch2=False, aliased=False, dead_ch1=True,
                mode="transfer")
    good = dict(freq_hz=1e3, gain_db=0.0, phase_deg=0.0, vin_pk=1.0, vout_pk=1.0,
                fs=1e6, range_ch1=2.0, range_ch2=2.0, captures=1, clip_ch1=False,
                clip_ch2=False, aliased=False, mode="transfer")
    good2 = dict(good, freq_hz=4e3, gain_db=-1.0, phase_deg=-2.0)
    path = str(tmp_path / "dead.csv")
    bode_hs3.save_csv([dead, good], path)
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    # an empty cell, never 'nan': a gap that is there after loading too (FL24-6)
    assert "nan" not in text and [ln for ln in text.splitlines() if ln.startswith("2000.0,,,")]
    assert "\n1000.0,0.0," in text
    tab = tiepie_gui.BodeTab()
    try:
        tab._cfg = SimpleNamespace(simulate=True, mode="transfer")
        tab._sweep_probes = (1.0, 1.0)
        tab.results[:] = [good, good2, dead]
        tab.raw_results[:] = [dict(good), dict(good2), dict(dead)]
        tab._update_summary()
        assert tab._summ[0] is not None
        assert tab._summ[0].gain_db == pytest.approx(0.0, abs=1e-6)
    finally:
        tab.close()


# --------------------------------------------------------------------------- SH7-9
def test_sh7_9_csv_header_is_globally_ordered(tmp_path):
    pts = [
        dict(freq_hz=100.0, gain_db=0.0, phase_deg=0.0, aliased=False,
             trigger_timeouts=0, custom="x"),
        dict(freq_hz=1000.0, gain_db=0.1, phase_deg=1.0, aliased=False,
             trigger_timeouts=0, cal_range_differs=True, cal_probe_differs=True),
    ]
    path = str(tmp_path / "order.csv")
    bode_hs3.save_csv(pts, path)
    with open(path, encoding="utf-8") as fh:
        header = fh.readline().strip().split(",")
    assert header == [
        "freq_hz", "gain_db", "phase_deg", "cal_range_differs", "cal_probe_differs",
        "aliased", "trigger_timeouts", "custom"]


# ---- verification follow-up: NaN points (DSP7-3 / DSP7-10) must not break a sweep ----
def test_dsp7_3_partial_timeouts_below_need_are_left_out(monkeypatch):
    monkeypatch.setattr(bode_hs3, "TIMEOUT_RETRIES", 0)
    monkeypatch.setattr(bode_hs3, "MIN_VALID_FRACTION", 0.75)   # 3 of 4 needed
    dev = _TimeoutSim(timeout_every=2, resolution=12)          # 2 valid, 2 timed out
    dev.set_generator_trigger(True)
    dev.set_frequency(30e3)
    args = SimpleNamespace(amplitude=1.0, mode="stereo", mains=0, record_length=10000,
                           periods=20)
    r = bode_hs3.measure_point(dev, 30e3, args,
                               [dev.set_range(0, 8), dev.set_range(1, 8)])
    assert r.get("trigger_failed") is True and 0 < r["captures"] < 4
    assert math.isnan(r["gain_db"]) and math.isnan(r["phase_deg"])
    assert math.isnan(r["gain2_db"]) and math.isnan(r["phase2_deg"])


def test_unwrap_deg_leaves_nan_points_out():
    import numpy as np
    ph = bode_hs3.unwrap_deg([170.0, float("nan"), -170.0], [500.0, 1000.0, 2000.0],
                             ref_hz=500.0)
    # (up to 90° at the reference: review OD21-4)
    assert ph[0] == pytest.approx(-190.0, abs=0.1) and math.isnan(ph[1])
    assert ph[2] == pytest.approx(-170.0, abs=0.1)      # unwrapped through the finite ones
    allNan = bode_hs3.unwrap_deg([float("nan"), float("nan")], [1.0, 2.0])
    assert np.all(np.isnan(allNan))


def test_dsp7_10_dead_point_in_bode_tab_does_not_break_derive_or_curves(app):
    tab = tiepie_gui.BodeTab()
    try:
        tab._cfg = SimpleNamespace(simulate=True, mode="transfer")
        tab._sweep_probes = (1.0, 1.0)
        good = dict(freq_hz=1e3, gain_db=0.0, phase_deg=0.0, vin_pk=1.0, vout_pk=1.0,
                    fs=1e6, range_ch1=2.0, range_ch2=2.0, captures=1, clip_ch1=False,
                    clip_ch2=False, aliased=False, mode="transfer")
        dead = dict(good, freq_hz=2e3, gain_db=float("nan"), phase_deg=float("nan"),
                    dead_ch1=True)
        good2 = dict(good, freq_hz=4e3, gain_db=-1.0, phase_deg=-2.0)
        tab.raw_results[:] = [good, dead, good2]
        tab._derive()
        assert tab.results[1].get("dead_ch1") and math.isnan(tab.results[1]["phase_deg"])
        assert tab.results[2]["phase_deg"] == pytest.approx(-2.0, abs=1e-6)
        f, g, p, bad = tab._side_data(0)
        assert f == [1e3, 4e3]                        # the NaN point is left out of the curve
        tab._update_summary()
        assert tab._summ[0] is not None
        tab._draw_results()                           # no crash
    finally:
        tab.close()
