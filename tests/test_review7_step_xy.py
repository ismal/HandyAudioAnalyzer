"""Seventh review (2026-12) fixes for Square & stability, XY transfer and step_analysis:

HIS7-1  Square, XY and oscillation records discard a partial average when the drive
        amplitude or setup changes mid-average (no old/new amplitude mixing)
HIS7-2  XY checks power/load/max_power changes after every capture and restarts the
        round at the fresh target (drives lowered, labels match captures)
HIS7-4  Stop during "Opening instrument…" or right before standard()/arbitrary() does
        not start the generator (Aborted)
HIS7-6  Overload recovery follows a raised Load / Max. output power: rebuilds at the
        new target, or reports the delivered overdrive and quiet level relative to
        the current power limit (key, summary, CSV)
HIS7-7  The clipped-verdict explanation matches what oscillation() does
HIS7-8  Amplifier-clipped driven waveforms are detected from the waveform itself and
        get the clipped verdict even when the scope range has headroom
DSP7-5  _sideband_window does not include a quiet trailing shell

Simulation only: nothing here opens the HS3.
"""
import math
import os
import re
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                             # noqa: E402
import pytest                                                  # noqa: E402
from PySide6.QtWidgets import QApplication                     # noqa: E402

import step_analysis as sa                                     # noqa: E402
import step_tab as st                                          # noqa: E402
import xy_tab                                                  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


# --------------------------------------------------------------------------- helpers
def _square_cfg(**kw):
    c = dict(run=1, mode=0, simulate=True, gen_limit=12.0, level=2.0, channels=[0],
             freq=1000.0, averages=3, repeat=False, load=8.0, max_power=15.0,
             load_note="8")
    c.update(kw)
    return SimpleNamespace(**c)


def _osc_cfg(**kw):
    c = dict(run=1, mode=1, simulate=True, gen_limit=12.0, level=2.0, channels=[0],
             osc_freq=1000.0, freq=1000.0, averages=1, repeat=False, load=8.0,
             max_power=15.0, load_note="8")
    c.update(kw)
    return SimpleNamespace(**c)


def _rec_cfg(**kw):
    c = dict(run=1, mode=2, simulate=True, gen_limit=12.0, channels=[0], level=2.0,
             burst_ms=50, rec_freq=1000.0, max_power=15.0, load=8.0, overdrive=6,
             averages=1, load_note="8")
    c.update(kw)
    return SimpleNamespace(**c)


def _xy_cfg(**kw):
    c = dict(run=1, mode=0, freq=1000.0, power=4.0, averages=3, repeat=False,
             channels=[1], load=8.0, max_power=15.0, gen_limit=12.0, simulate=True)
    c.update(kw)
    return SimpleNamespace(**c)


def _tail_peak(buf):
    return float(np.max(np.abs(np.asarray(buf, float)[len(buf) // 2:])))


# --------------------------------------------------------------------------- HIS7-1
def test_his7_1_xy_mid_average_change_restarts_at_new_amplitude():
    """Lowering the power after the first of three averaged captures must discard that
    capture and label the result with the amplitude every capture was actually taken at
    (the folded output peak matches gain x the new amplitude, not an old/new mix)."""
    cfg = _xy_cfg(power=4.0, averages=3)
    w = xy_tab.XYWorker(cfg)
    dev = xy_tab.SimXY(cfg)
    dev.should_stop = lambda: False
    results = []
    w.result.connect(results.append)
    state = {"avg": 0, "amps": []}
    orig_cap = w._capture

    def capture(dev_, *a, **k):
        out = orig_cap(dev_, *a, **k)
        if k.get("autorange", True) is False:
            state["avg"] += 1
            state["amps"].append(float(dev_.amp))
            if state["avg"] == 1:
                w.set_setup(power=1.0, max_power=15.0, load=8.0)
        return out

    w._capture = capture
    w._measure(dev)
    r = results[-1]
    fresh = math.sqrt(2 * 1.0 * 8.0) / r["gain"]
    # the gain is read at each level (SQ24-1): it is 8 % lower at 4 W than at 1 W here
    old = math.sqrt(2 * 4.0 * 8.0) / r["gain"]
    assert old < state["amps"][0] < 1.12 * old
    assert r["amp"] == pytest.approx(fresh, rel=0.02)
    assert r["power"] == pytest.approx(1.0)
    assert r["power_achieved"] == pytest.approx(1.0, rel=0.05)
    # the restarted average has exactly the new number of captures, all at the new level
    after = state["amps"][1:]
    assert len(after) == 3 and all(a == pytest.approx(fresh, rel=0.02) for a in after)
    # the folded output peak is that of the new amplitude, not the old/new average
    peak = max(abs(r["chans"][1]["t"]["y"]))
    assert peak == pytest.approx(r["gain"] * fresh, rel=0.05)
    assert peak < 0.7 * r["gain"] * (fresh + old) / 2 + 0.2 * r["gain"] * fresh


def test_his7_1_square_mid_average_change_restarts_at_new_amplitude():
    """Lowering the generator limit after the first of three square-wave captures must
    discard the partial average: result amp and the folded peak agree (no 0.04 V pk label
    on 1.1-1.7 V pk metrics)."""
    cfg = _square_cfg(level=2.0, averages=3)
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    dev.rng = np.random.default_rng(1)
    results = []
    w.result.connect(results.append)
    state = {"avg": 0, "amps": []}
    orig_cap = w._capture

    def capture(dev_, *a, **k):
        out = orig_cap(dev_, *a, **k)
        if k.get("autorange", True) is False:
            state["avg"] += 1
            state["amps"].append(float(dev_.amp))
            if state["avg"] == 1:
                w.set_gen_limit(0.05)
        return out

    w._capture = capture
    w._square(dev)
    r = results[-1]
    assert state["amps"][0] > 0.09
    assert r["amp"] == pytest.approx(0.05)
    after = state["amps"][1:]
    assert len(after) == 3 and all(a == pytest.approx(0.05) for a in after)
    m = r["chans"][0]["metrics"]
    assert m["pp"] / 2 == pytest.approx(r["amp"] * r["gain"], rel=0.03)


def test_his7_1_oscillation_records_restart_on_amplitude_change():
    """Lowering the limit after the first driven record must discard the partial record
    set and collect all records of the result at the new amplitude."""
    cfg = _osc_cfg(osc_freq=1000.0, level=2.0, channels=[0])
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    dev.rng = np.random.default_rng(1)
    results = []
    w.result.connect(results.append)
    state = {"driven": 0, "amps": []}
    orig_cap = w._capture

    def capture(dev_, *a, **k):
        out = orig_cap(dev_, *a, **k)
        if "autorange" in k:                   # a driven oscillation-check record
            state["driven"] += 1
            state["amps"].append(float(dev_.amp))
            if state["driven"] == 1:
                w.set_gen_limit(0.05)
        return out

    w._capture = capture
    w._oscillation(dev)
    r = results[-1]
    assert state["amps"][0] > 0.08
    assert r["amp"] == pytest.approx(0.05)
    after = state["amps"][1:]
    assert len(after) >= 2 and all(a == pytest.approx(0.05) for a in after)


# --------------------------------------------------------------------------- HIS7-2
@pytest.mark.parametrize("change", [
    dict(max_power=2.0, power=2.0, load=4.0),
    dict(load=4.0),
])
def test_his7_2_xy_setup_change_during_final_capture_restarts_and_lowers(change):
    """Max. output power / Load / target power changed during the final capture: the
    round restarts at the fresh target, the drive is lowered at once and the labels agree
    with the captures (no achieved power from the old drive)."""
    cfg = _xy_cfg(averages=1, power=4.0)
    w = xy_tab.XYWorker(cfg)
    dev = xy_tab.SimXY(cfg)
    dev.should_stop = lambda: False
    results, levels = [], []
    w.result.connect(results.append)
    w.level.connect(lambda a, g: levels.append(float(a)))
    state = {"done": False, "amps": [], "after": []}
    orig_cap = w._capture

    def capture(dev_, *a, **k):
        if state["done"]:                      # captures of the restarted round
            state["after"].append(float(dev_.amp))
        out = orig_cap(dev_, *a, **k)
        state["amps"].append(float(dev_.amp))
        if not state["done"] and k.get("autorange", True) is False:
            state["done"] = True
            w.set_setup(**change)
        return out

    w._capture = capture
    w._measure(dev)
    r = results[-1]
    load = change.get("load", 8.0)
    power = change.get("power", 4.0)
    fresh = math.sqrt(2 * power * load) / r["gain"]
    old = math.sqrt(2 * 4.0 * 8.0) / r["gain"]
    assert r["load"] == pytest.approx(load)
    assert r["power"] == pytest.approx(power)
    assert r["amp"] == pytest.approx(fresh, rel=0.02) and r["amp"] < 0.8 * old
    assert r["power_achieved"] == pytest.approx(power, rel=0.05)
    assert dev.amp == pytest.approx(fresh, rel=0.02)
    assert levels and min(levels) == pytest.approx(fresh, rel=0.02)
    assert state["after"] and all(a <= fresh * 1.02 for a in state["after"])
    assert state["after"][-1] == pytest.approx(fresh, rel=0.02)
    peak = max(abs(r["chans"][1]["t"]["y"]))
    assert peak == pytest.approx(r["gain"] * fresh, rel=0.05)


# --------------------------------------------------------------------------- HIS7-4
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_his7_4_step_stop_after_open_starts_no_generator(app, monkeypatch, mode):
    cfg = _square_cfg(mode=mode)
    if mode == 2:
        cfg = _rec_cfg(mode=2)
    w = st.StepWorker(cfg)
    calls, statuses = [], []
    w.status.connect(statuses.append)

    class StoppedAtOpen(st.SimStep):
        def __init__(self, cfg_):
            super().__init__(cfg_)
            w.stop()

        def standard(self, *a, **k):
            calls.append("standard")
            return super().standard(*a, **k)

        def arbitrary(self, *a, **k):
            calls.append("arbitrary")
            return super().arbitrary(*a, **k)

    monkeypatch.setattr(st, "SimStep", StoppedAtOpen)
    w.run()
    assert calls == []
    assert statuses and statuses[-1] == "Stopped"


def test_his7_4_xy_stop_after_open_starts_no_generator(app, monkeypatch):
    cfg = _xy_cfg(mode=0)
    w = xy_tab.XYWorker(cfg)
    calls, statuses = [], []
    w.status.connect(statuses.append)

    class StoppedAtOpen(xy_tab.SimXY):
        def __init__(self, cfg_):
            super().__init__(cfg_)
            w.stop()

        def standard(self, *a, **k):
            calls.append("standard")
            return super().standard(*a, **k)

    monkeypatch.setattr(xy_tab, "SimXY", StoppedAtOpen)
    w.run()
    assert calls == []
    assert statuses and statuses[-1] == "Stopped"


def _stop_before_start_dev(w, module, base_cls, calls):
    class Dev(base_cls):
        def __init__(self, cfg_):
            super().__init__(cfg_)
            self.should_stop = lambda: False

        def set_resolution(self, bits):
            out = base_cls.set_resolution(self, bits)
            w.stop()                           # Stop arrives while configuring the device
            return out

        def standard(self, *a, **k):
            calls.append("standard")
            return base_cls.standard(self, *a, **k)

        def arbitrary(self, *a, **k):
            calls.append("arbitrary")
            return base_cls.arbitrary(self, *a, **k)

    return Dev


def test_his7_4_step_stop_before_generator_start_raises_aborted(monkeypatch):
    calls = []
    for mode, method in ((0, "_square"), (1, "_oscillation"), (2, "_recovery")):
        cfg = _rec_cfg(mode=2) if mode == 2 else (
            _osc_cfg(mode=1) if mode == 1 else _square_cfg(mode=0))
        w = st.StepWorker(cfg)
        Dev = _stop_before_start_dev(w, st, st.SimStep, calls)
        with pytest.raises(st.Aborted):
            getattr(w, method)(Dev(cfg))
    assert calls == []


def test_his7_4_xy_stop_before_standard_raises_aborted(monkeypatch):
    calls = []
    cfg = _xy_cfg()
    w = xy_tab.XYWorker(cfg)
    Dev = _stop_before_start_dev(w, xy_tab, xy_tab.SimXY, calls)
    with pytest.raises(xy_tab.Aborted):
        w._measure(Dev(cfg))
    assert calls == []


# --------------------------------------------------------------------------- HIS7-6
def _recovery_with_trigger(trigger, on_acquire=None, **cfg_kw):
    cfg = _rec_cfg(**cfg_kw)
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    dev.rng = np.random.default_rng(1)
    drives = []
    orig = dev.arbitrary

    def arbitrary(buf, fa, amplitude):
        arr = np.asarray(buf, float)
        drives.append((float(amplitude), arr.copy()))
        out = orig(buf, fa, amplitude)
        if len(drives) == 3 and trigger is not None:
            trigger(w)
        return out

    dev.arbitrary = arbitrary
    if on_acquire is not None:
        orig_acq = dev.acquire
        state = {"done": False}

        def acquire(fs, n):
            out = orig_acq(fs, n)
            if not state["done"]:
                state["done"] = on_acquire(w, dev, drives) or False
            return out

        dev.acquire = acquire
    out = []
    w.result.connect(out.append)
    w._recovery(dev)
    return w, dev, drives, out[-1] if out else None


def test_his7_6_raised_load_rebuilds_burst_and_reports_actual_levels():
    """Load raised from 8 to 16 ohm before the bursts: the burst and buffer are rebuilt
    at the new target (tail stays at the quiet reference), and the reported overdrive and
    quiet level are relative to the current power limit (quiet is now -23 dB, not -20)."""
    w, dev, drives, r = _recovery_with_trigger(lambda w: w.set_setup(load=16.0))
    quiet_ref = drives[1][0]
    old_burst = drives[2][0]
    new_amp, buf = drives[-1]
    assert len(drives) >= 4
    assert new_amp == pytest.approx(old_burst * math.sqrt(2.0), rel=0.02)
    assert new_amp * _tail_peak(buf) == pytest.approx(quiet_ref, rel=0.02)
    vin_lim = math.sqrt(2 * 15.0 * 16.0) / r["gain"]
    assert r["amp"] == pytest.approx(new_amp, rel=0.02)
    assert r["overdrive"] == pytest.approx(20 * math.log10(new_amp / vin_lim), abs=0.05)
    assert r["overdrive"] == pytest.approx(6.0, abs=0.05)
    assert r["quiet_db"] == pytest.approx(20 * math.log10(quiet_ref / vin_lim), abs=0.05)
    assert r["quiet_db"] == pytest.approx(-23.01, abs=0.1)


@pytest.mark.parametrize("change", [dict(load=16.0), dict(max_power=30.0)])
def test_his7_6_change_during_final_capture_reports_delivered_values(change):
    """Load or Max. output power raised during the final burst capture: the result
    reports the delivered overdrive (about +3 dB, not the requested +6) and the quiet
    level relative to the current power limit (about -23 dB, not the hard-coded -20)."""
    def after_burst_started(w, dev, drives):
        if dev.amp > 1.0:                      # the burst is being captured
            w.set_setup(**change)
            return True
        return False

    w, dev, drives, r = _recovery_with_trigger(None, on_acquire=after_burst_started,
                                                averages=1)
    load = change.get("load", 8.0)
    max_p = change.get("max_power", 15.0)
    vin_lim = math.sqrt(2 * max_p * load) / r["gain"]
    quiet_ref = drives[1][0]
    assert r["amp"] == pytest.approx(drives[2][0], rel=0.02)
    expect_od = 20 * math.log10(r["amp"] / vin_lim)
    assert expect_od == pytest.approx(3.0, abs=0.1)
    assert r["overdrive"] == pytest.approx(expect_od, abs=0.05)
    assert r["quiet_db"] == pytest.approx(
        20 * math.log10(quiet_ref / vin_lim), abs=0.05)
    assert r["quiet_db"] == pytest.approx(-23.01, abs=0.1)


def test_his7_6_values_used_in_key_summary_and_csv(app, monkeypatch, tmp_path):
    import settings_store
    _, _, _, r = _recovery_with_trigger(lambda w: w.set_setup(load=16.0))
    assert r["quiet_db"] < -22.0 and r["overdrive"] > 5.5
    tab = st.StepTab()
    tab._draw_recovery(r)
    key = re.sub("<[^>]+>", "", tab.key.text())
    summ = re.sub("<[^>]+>", "", tab.summary.text())
    assert f"{r['overdrive']:+.1f} dB" in key
    assert f"{r['quiet_db']:g} dB" in key
    assert "quiet tone" in summ and f"{r['quiet_db']:g} dB" in summ
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    monkeypatch.setattr(st.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "rec.csv"), "CSV")))
    tab.result = r
    tab.export_csv()
    text = (tmp_path / "rec.csv").read_text(encoding="utf-8")
    assert f"burst overdrive {r['overdrive']:+.2f} dB" in text
    assert f"quiet tone {r['quiet_db']:.2f} dB" in text
    tab.close()


# --------------------------------------------------------------------------- HIS7-7
def test_his7_7_clipped_verdict_text_matches_analysis(app):
    tab = st.StepTab()
    r = {"mode": 1, "f": 1000.0, "fs": 10e6, "round": 1, "chans": {0: {
        "idle_plot": (np.array([1e4]), np.array([1e-6])),
        "plot": (np.array([1e4]), np.array([1e-6])),
        "residual": np.zeros(4),
        "idle": {"verdict": "ok", "level": 0.0, "line_v": 0.0, "line_f": 1e5,
                 "band_rms": 0.0},
        "driven": {"verdict": "clipped", "level": 0.0, "line_v": 0.0, "line_f": None,
                   "band_rms": 0.0},
        "clip": True}}}
    tab._draw_osc(r)
    text = re.sub("<[^>]+>", "", tab.summary.text())
    assert "no verdict" in text and "output clipped" in text
    assert "cannot be told from an oscillation" in text
    assert "not masked" not in text
    assert "cannot be told from an oscillation" in sa.oscillation.__doc__
    tab.close()


# --------------------------------------------------------------------------- HIS7-8
def test_his7_8_waveform_clipping_detection_and_worker_verdict(app):
    fs, n = 10e6, 131072
    t = np.arange(n) / fs + 0.37
    rng = np.random.default_rng(1)
    clean = 5 * np.sin(2 * np.pi * 500.0 * t) + rng.normal(0, 0.3e-3, n)
    assert sa.waveform_clipped(clean) is False
    harm = clean + 0.1 * np.sin(4 * np.pi * 500.0 * t) + 0.06 * np.sin(6 * np.pi * 500.0 * t)
    assert sa.waveform_clipped(harm) is False
    sq = 5 * np.sign(np.sin(2 * np.pi * 500.0 * t)) + 3e-4 * np.sin(2 * np.pi * 1e6 * t)
    assert sa.waveform_clipped(sq) is True
    for c in (0.8, 0.6, 0.4):
        clipped = 5 * np.clip(np.sin(2 * np.pi * 500.0 * t), -c, c) / c
        assert sa.waveform_clipped(clipped) is True
    # raw analysis without the clipped flag would flag the clipped square's harmonics
    raw = sa.oscillation(sq, fs, 500.0)
    assert raw["verdict"] == "oscillation" and raw["level"] > sa.OSC_WARN

    # through the worker: a 500 Hz clipped 5 V pk square with scope-range headroom
    class SquareSim(st.SimStep):
        def _channel(self, ch, fs_, n_, t0):
            if self.kind == "Sine":
                tt = t0 + np.arange(n_) / fs_
                return (5.0 * np.sign(np.sin(2 * np.pi * self.f * tt))
                        + 3e-4 * np.sin(2 * np.pi * 1.0e6 * tt))
            return super()._channel(ch, fs_, n_, t0)

    cfg = _osc_cfg(osc_freq=500.0, level=7.0, channels=[0])
    w = st.StepWorker(cfg)
    dev = SquareSim(cfg)
    dev.should_stop = lambda: False
    dev.rng = np.random.default_rng(1)
    out = []
    w.result.connect(out.append)
    w._oscillation(dev)
    d = out[-1]["chans"][0]
    assert d["range"] * st.CLIP_FRACTION > 5.0      # the scope range did not clip
    assert d["clip"] is True
    assert d["driven"]["verdict"] == "clipped"

    # a clean low-frequency sine is unaffected
    cfg2 = _osc_cfg(osc_freq=500.0, level=2.0, channels=[0])
    w2 = st.StepWorker(cfg2)
    dev2 = st.SimStep(cfg2)
    dev2.should_stop = lambda: False
    dev2.rng = np.random.default_rng(1)
    out2 = []
    w2.result.connect(out2.append)
    w2._oscillation(dev2)
    d2 = out2[-1]["chans"][0]
    assert d2["clip"] is False and d2["driven"]["verdict"] == "ok"


# --------------------------------------------------------------------------- DSP7-5
def test_dsp7_5_sideband_window_excludes_quiet_shell():
    """A noise-only spectrum must return the base window, not base + one quiet shell;
    a significant shell is still followed, and the window stops before quiet shells."""
    n = 4096
    df, f0, floor, base, i = 100.0, 20000.0, 1e-3, 10, 1000
    spec = np.full(n // 2 + 1, floor)
    sel = np.ones(len(spec), bool)
    lo, hi = sa._sideband_window(spec, sel, i, df, f0, floor, base)
    assert (lo, hi) == (i - base, i + base)
    assert hi - lo + 1 == 2 * base + 1

    # one shell with a strong line is included; the following quiet shells are not
    step = int(round(f0 / df))
    spec2 = spec.copy()
    spec2[i + base + step // 2] = 1.0
    lo2, hi2 = sa._sideband_window(spec2, sel, i, df, f0, floor, base)
    assert (lo2, hi2) == (i - base - step, i + base + step)


def test_dsp7_5_clean_noise_at_large_f0_no_longer_over_read():
    fs, n = 10e6, 131072
    x = np.random.default_rng(0).normal(0, 5e-3, n)
    r = sa.oscillation(x, fs, 20000.0)
    assert r["verdict"] == "ok"
    # was 0.919 mV with one quiet shell included; base window reads about 0.79 mV
    assert 0.70e-3 < r["level"] < 0.85e-3
