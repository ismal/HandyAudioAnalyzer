"""Fixes from the second review for the Square & stability tab (oscillation check: harmonic
mask, low tones, gain; overload recovery: guard at low tones) and the Bias & balance tab
(a refused start keeps the results)."""

import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import step_analysis as sa  # noqa: E402

FS, N = 10e6, 131072


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def tone_rec(f0, t0, extra=None, rng=None, amp=2.0):
    t = np.arange(N) / FS + t0
    x = amp * np.sin(2 * np.pi * f0 * t)
    if extra is not None:
        x = x + extra(t, x / amp)
    if rng is not None:
        x = x + rng.normal(0, 0.3e-3, N)
    return x


def gated(f_osc, vpk=0.05):
    """An oscillation on the positive peaks of the tone (s: the tone at peak 1)."""
    return lambda t, s: vpk * np.clip(s - 0.05, 0, 1) / 0.95 * np.sin(2 * np.pi * f_osc * t)


def gated_rms(vpk=0.05):
    s = np.sin(2 * np.pi * np.arange(200000) / 200000)
    return vpk * math.sqrt(np.mean((np.clip(s - 0.05, 0, 1) / 0.95) ** 2)) / math.sqrt(2)


def records(f0):
    """As StepWorker._oscillation: records covering OSC_PERIODS periods."""
    import step_tab as st
    return int(min(st.OSC_MAX_RECORDS, math.ceil(st.OSC_PERIODS * FS / (N * f0))))


# ---- STEP-1: the harmonic mask ------------------------------------------------------------ #
@pytest.mark.parametrize("f_line", [337.05e3, 336.9e3, 337.5e3])
def test_line_between_harmonics_is_found_at_its_level(f_line):
    """Before: a 35 mV line 50 Hz from the 337th harmonic of 1 kHz read 'ok' at 0.25 mV."""
    rng = np.random.default_rng(1)
    line = lambda t, s: 0.035 * math.sqrt(2) * np.sin(2 * np.pi * f_line * t)  # noqa: E731
    r = sa.oscillation(tone_rec(1000, 0.3, line, rng), FS, 1000)
    assert r["verdict"] == "oscillation"
    assert r["level"] == pytest.approx(0.035, rel=0.03)
    assert r["line_f"] == pytest.approx(f_line, abs=2 * FS / N)


@pytest.mark.parametrize("f0", [100, 1000, 10000])
@pytest.mark.parametrize("f_osc", [1250.1e3, 1250.0e3])
def test_gated_oscillation_found_at_its_level(f0, f_osc):
    """1250.0 kHz is a harmonic of every tone here: a burst locked to the cycle."""
    rng = np.random.default_rng(2)
    xs = [tone_rec(f0, rng.uniform(0, 1), gated(f_osc), rng) for _ in range(records(f0))]
    r = sa.oscillation(xs, FS, f0)
    assert r["verdict"] == "oscillation"
    assert r["level"] == pytest.approx(gated_rms(), rel=0.2)
    assert r["line_f"] == pytest.approx(f_osc, abs=3e3)


@pytest.mark.parametrize("f0", [100, 200, 400, 1000, 10000])
def test_clean_amplifier_is_ok_and_never_at_0_hz(f0):
    """Before: 400 Hz and 200 Hz read '⚠ oscillation ~120 mV at 0 Hz' on a clean sine."""
    rng = np.random.default_rng(3)
    def harm(t, s):
        return 0.02 * np.sin(4 * np.pi * f0 * t) + 0.012 * np.sin(6 * np.pi * f0 * t)
    r = sa.oscillation(tone_rec(f0, 0.7, harm, rng), FS, f0)
    assert r["verdict"] == "ok"
    assert r["line_f"] >= sa.OSC_BAND[0]
    assert r["level"] < 0.5e-3


def test_only_harmonics_that_are_there_are_masked():
    rng = np.random.default_rng(4)
    clean = sa.oscillation(tone_rec(1000, 0.1, None, rng), FS, 1000)
    assert clean["masked"] == 0.0
    # 10 kHz: H2 … H5 (20 … 50 kHz) of 20, 12, 5 mV stand out and are masked, not flagged
    def harm(t, s):
        w = 2 * np.pi * 1e4 * t
        return 0.02 * np.sin(2 * w) + 0.012 * np.sin(3 * w) + 0.005 * np.sin(5 * w)
    r = sa.oscillation(tone_rec(1e4, 0.1, harm, rng), FS, 1e4)
    assert r["verdict"] == "ok" and 0 < r["masked"] < 0.001


def test_whole_band_masked_gives_no_verdict():
    rng = np.random.default_rng(5)
    harm = lambda t, s: 0.02 * np.sin(4 * np.pi * 1e4 * t)  # noqa: E731
    r = sa.oscillation(tone_rec(1e4, 0.1, harm, rng), FS, 1e4, band=(19.95e3, 20.05e3))
    assert r["verdict"] == "masked" and r["line_f"] is None and r["level"] == 0.0


def test_line_on_the_comb_is_labelled():
    rng = np.random.default_rng(6)
    r = sa.oscillation(tone_rec(1000, 0.2, gated(1250.0e3), rng), FS, 1000)
    assert r["line_harm"] == 1250
    r = sa.oscillation(tone_rec(1000, 0.2, gated(1250.4e3), rng), FS, 1000)
    assert r["line_harm"] is None


# ---- STEP-3: bounded and fast at any tone ------------------------------------------------- #
@pytest.mark.parametrize("f0", [20, 100, 1000])
def test_analysis_is_fast_at_low_tones(f0):
    """Before: the harmonic fit took 330 s and 5 GB at 100 Hz."""
    rng = np.random.default_rng(7)
    xs = [tone_rec(f0, rng.uniform(0, 1), None, rng).astype(np.float32)
          for _ in range(records(f0))]
    t0 = time.perf_counter()
    sa.oscillation(xs, FS, f0)
    assert time.perf_counter() - t0 < 2.0


def _osc_worker(f, **kw):
    import step_tab as st
    cfg = SimpleNamespace(run=1, mode=1, osc_freq=f, level=2.0, channels=[0, 1], repeat=False,
                          load_note="8", load=8.0, max_power=15.0, gen_limit=5.0, simulate=True)
    for k, v in kw.items():
        setattr(cfg, k, v)
    w = st.StepWorker(cfg)
    out, lv = [], []
    w.result.connect(out.append)
    w.level.connect(lambda a, g: lv.append((a, g)))
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    return w, dev, out, lv


@pytest.mark.parametrize("f", [100, 400, 1000])
def test_simulated_oscillation_check(app, f):
    """SimStep: CH2 oscillates at 1.25 MHz on the peaks (25 mV rms), CH1 is clean."""
    w, dev, out, _ = _osc_worker(f)
    w._oscillation(dev)
    chans = out[-1]["chans"]
    assert chans[0]["driven"]["verdict"] == "ok"
    assert chans[0]["driven"]["line_f"] > 20e3
    d = chans[1]["driven"]
    assert d["verdict"] == "oscillation"
    assert d["line_f"] == pytest.approx(1.25e6, abs=2e3)
    assert 0.015 < d["level"] < 0.03
    assert dev.amp == 0.0                       # generator off once captured


# ---- STEP-2: gain from whole periods, power check ----------------------------------------- #
@pytest.mark.parametrize("f", [20, 50])
def test_gain_at_low_tones(app, f):
    """Before: at 20 Hz the gain read 2.7 … 12.6 (true 20) and the generator went to 0.74 V
    instead of 0.10 V."""
    import step_tab as st
    for _ in range(3):
        w, dev, out, lv = _osc_worker(f)
        orig = dev.acquire

        def acq(fs, n, orig=orig, lv=lv):
            if lv:
                raise st.Aborted                # stop once the gain is known
            return orig(fs, n)
        dev.acquire = acq
        with pytest.raises(st.Aborted):
            w._oscillation(dev)
        amp, gain = lv[0]
        assert gain == pytest.approx(20 * 12 * math.tanh(1 / 12), rel=0.01)   # CH1, 1 V out
        assert amp <= 2.0 / gain * 1.001


def test_driven_output_above_the_power_limit_stops(app):
    w, dev, out, _ = _osc_worker(1000, level=8.0, max_power=1.0)
    with pytest.raises(RuntimeError, match="power limit"):
        w._oscillation(dev)
    assert not out


# ---- STEP-4: guard after the burst at low tones ------------------------------------------- #
def test_guard_follows_the_envelope_window():
    assert sa.envelope_guard(1000) == sa.GUARD_S
    assert sa.envelope_guard(100) == pytest.approx(0.0205)
    assert sa.min_burst(100) == pytest.approx(0.041)
    assert sa.min_burst(1000) < 0.02


def _rec_worker(f, burst_ms, block):
    import step_tab as st
    cfg = SimpleNamespace(run=1, mode=2, simulate=True, gen_limit=5.0, channels=[0], level=2.0,
                          burst_ms=burst_ms, rec_freq=f, max_power=8.0, load=8.0, overdrive=6,
                          averages=1, load_note="")
    w = st.StepWorker(cfg)
    out = []
    w.result.connect(out.append)
    dev = st.SimStep(cfg)
    dev.CH = [dict(p, block=block) for p in st.SimStep.CH]
    dev.should_stop = lambda: False
    return w, dev, out


def test_no_blocking_reads_no_recovery_at_100_hz(app):
    """Before: an amplifier without grid blocking read 'within 1 dB after 9 ms, 0.2 dB after
    11 ms', gain at 5 ms +4.7 dB and an LF shift of 0.58 V at 100 Hz."""
    w, dev, out = _rec_worker(100, 50, 0.0)
    w._recovery(dev)
    m = out[0]["chans"][0]["metrics"]
    assert m["t_1db"] == 0.0 and m["t_02db"] == 0.0
    assert m["at5ms"] is None                   # inside the 20.5 ms guard
    assert abs(m["dip_db"]) < 0.1 and m["lf_shift"] < 0.01
    assert m["burst_db"] is not None


def test_burst_shorter_than_the_window_is_refused(app, monkeypatch):
    import step_tab as st
    w, dev, out = _rec_worker(100, 20, 0.6)
    with pytest.raises(RuntimeError, match="too short"):
        w._recovery(dev)
    tab = st.StepTab()
    msgs = []
    monkeypatch.setattr(st.QMessageBox, "warning", staticmethod(lambda *a: msgs.append(a[2])))
    tab.mode.setCurrentIndex(2)
    tab.simulate.setChecked(True)
    tab.rec_freq.setText("100")
    tab.burst.setCurrentIndex(0)                # 20 ms
    tab.start()
    assert msgs and "at least 41 ms" in msgs[0] and not tab.is_running()


# ---- BAL-1: a refused start keeps the results ------------------------------------------- #
def _wait(app, tab):
    t0 = time.time()
    while tab.is_running() and time.time() - t0 < 60:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()


def test_refused_start_keeps_the_sweep_and_export(app, monkeypatch):
    import balance_tab as bt
    from scope_tab import DeviceGuard
    monkeypatch.setattr(bt.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    g = DeviceGuard()
    tab = bt.BalanceTab(g)
    tab.mode.setCurrentIndex(1)
    tab.simulate.setChecked(True)
    tab.ppd.setValue(2)
    tab.start()
    _wait(app, tab)
    n = len(tab.points[1])
    assert n > 0 and tab.export_btn.isEnabled()
    assert g.acquire("Oscilloscope")
    tab.simulate.setChecked(False)
    tab.start()                                 # refused: no device is opened
    assert not tab.is_running()
    assert len(tab.points[1]) == n and tab.export_btn.isEnabled()
    assert "in use" in tab.status.text()
    tab.mode.setCurrentIndex(2)                 # export writes the shown mode: nothing there
    assert not tab.export_btn.isEnabled()
    tab.mode.setCurrentIndex(1)
    assert tab.export_btn.isEnabled()
    # bias mode: the readings stay too
    tab.mode.setCurrentIndex(0)
    tab.history.append(dict(t=0.0, chans={}))
    tab.start()
    assert len(tab.history) == 1 and not tab.is_running()
