"""Fixes from the third review: square-wave metrics with heavy ringing (STEP-R1) and the
ringing frequency from adjacent lobes only (STEP-R2), the oscillation check's range below
76 Hz (STEP-R3), the input impedance outside the open calibration (BAL-R1), the Bode sine fit
near k·fs/2 (BODE-R1) and the Bode calibration label (BODE-R2)."""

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

HS3 = {16: 195312.5, 14: 3.125e6, 12: 10e6}


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def square(f, f0, zeta, seed=0, gain=10.0, f_l=3.0, vpk=1.0, folded=False):
    """As the HS3 records it: ±vpk·gain/10 square through the amplifier, 0.3 mV noise,
    quantised on the ±4 V range at the resolution square_capture() picks, folded."""
    n = 131072
    bits, fs = sa.square_capture(f, HS3, n)
    h = lambda fr: sa.amp_response(fr, f_l, f0, zeta, gain)   # noqa: E731
    rng = np.random.default_rng(seed)
    x = 0.1 * vpk * sa.periodic_square(h, f, fs, n, rng.uniform()) + rng.normal(0, 0.3e-3, n)
    q = 8 / 2 ** bits
    x = np.clip(np.round(x / q) * q, -4, 4 - q)
    t0, p = sa.period_fit(sa.edges(x))
    assert p == pytest.approx(fs / f, rel=1e-5)
    y = sa.fold(x, t0, p, sa.fold_bins(p))
    m = sa.square_metrics(y, p / fs)
    return (m, y, p / fs) if folded else m


def overshoot(zeta):
    return 100 * math.exp(-math.pi * zeta / math.sqrt(1 - zeta ** 2))


# ---- STEP-R1: heavy ringing ---------------------------------------------------------------- #
@pytest.mark.parametrize("f, zeta", [(1000, 0.05), (1000, 0.08), (1000, 0.1), (100, 0.03),
                                     (100, 0.1), (1000, 0.12)])
def test_heavy_ringing_is_measured(f, zeta):
    """Before: ζ 0.1 read overshoot 9.8 %, no ringing, tilt 153 %, duty 0.017 (the first
    ringing trough taken for the falling edge); ζ 0.05 crashed or read 125 %."""
    f0 = 45e3
    for seed in range(3):
        m = square(f, f0, zeta, seed)
        assert m["duty"] == pytest.approx(0.5, abs=0.005)
        assert m["overshoot"] == pytest.approx(overshoot(zeta), abs=max(2.0, 0.05 * overshoot(zeta)))
        assert m["undershoot"] == pytest.approx(m["overshoot"], abs=2.0)
        assert m["ring_hz"] == pytest.approx(f0 * math.sqrt(1 - zeta ** 2), rel=0.02)
        assert m["zeta"] == pytest.approx(zeta, abs=0.01)
        assert m["pp"] == pytest.approx(2.0, rel=0.03)       # the 3 Hz tilt at 100 Hz
        assert m["ring_left"] < sa.RING_LEFT_WARN
        if f <= sa.TILT_MAX_F:
            tilt = 100 * math.tanh(math.pi * 3.0 / f / 2)     # 0.47 % at 1 kHz; was 153 %
            assert m["tilt"] == pytest.approx(tilt, abs=1.5)


def test_edges_ignore_the_ringing_trough():
    """ζ 0.05: the trough after the 85 % overshoot is 27 % of the step above the low level -
    with ±10 % hysteresis it was a falling edge and the next lobe another rising one."""
    fs, f, n = 10e6, 1000, 131072
    h = lambda fr: sa.amp_response(fr, 3.0, 45e3, 0.05, 1.0)   # noqa: E731
    x = sa.periodic_square(h, f, fs, n, 0.3)
    e = sa.edges(x)
    assert len(e) == pytest.approx(n * f / fs, abs=1)
    assert np.allclose(np.diff(e), fs / f, atol=0.5)
    assert len(sa.edges(x, rising=False)) == len(e)


def test_ringing_into_the_next_edge_is_flagged():
    """10 kHz, ζ 0.05 at 45 kHz: the ringing has not died away by the next edge, so overshoot
    and ζ are not those of one step - flagged instead of a plain 'no ringing'."""
    m = square(10e3, 45e3, 0.05)
    assert m["ring_left"] > sa.RING_LEFT_WARN
    m = square(10e3, 70e3, 0.5)
    assert m["ring_left"] < 1.0


def test_summary_flags_unsettled_ringing(app):
    import re
    import step_tab as st
    tab = st.StepTab()
    m, y, period = square(10e3, 45e3, 0.03, folded=True)
    r = dict(run=1, mode=0, f=10e3, fs=10e6, bits=12, period=period, round=1, load="8",
             amp=0.1, gain=20.0, chans={0: dict(y=y, metrics=m, clip=False, range=4)})
    tab._draw_square(r)
    text = re.sub("<[^>]+>", "", tab.summary.text())
    assert "still ringing at the next edge" in text
    assert "no ringing" not in text


# ---- STEP-R2: ringing frequency from adjacent lobes --------------------------------------- #
@pytest.mark.parametrize("f0, zeta", [(70e3, 0.5), (45e3, 0.2)])
def test_ringing_frequency_at_10_khz_does_not_depend_on_the_noise(f0, zeta):
    """Before: 10 kHz, f0 70 kHz, ζ 0.5 read 61.4 / 23.8 / 23.8 / 61.4 / 23.8 … kHz over
    noise seeds (a lost lobe and the next edge joined into the run)."""
    fr = f0 * math.sqrt(1 - zeta ** 2)
    for seed in range(8):
        m = square(10e3, f0, zeta, seed, gain=20.0)          # ±2 V, no clipping
        assert m["ring_hz"] == pytest.approx(fr, rel=0.02)
        assert m["zeta"] == pytest.approx(zeta, abs=0.02)


def test_run_ends_at_a_gap():
    """Lobes at 0, 80, 160 bins, the next one lost in the noise, then something at 400:
    the frequency is from the first three only."""
    k = np.arange(600)
    r = np.exp(-k / 60) * np.cos(np.pi * k / 80)
    r[230:] = 0.0005 * np.sin(k[230:] / 3)            # below the noise
    r[380:420] -= 0.05                                # the next edge starting
    f, z = sa._ringing(r, 0.01)
    assert 1 / (2 * f) == pytest.approx(80, abs=1.5)


def test_sample_at_the_plateau_level_does_not_merge_lobes():
    """A residual exactly 0 at a crossing: np.sign() gave 0 there, the crossing was lost."""
    k = np.arange(400)
    r = np.exp(-k / 120) * np.cos(np.pi * k / 80)
    r[np.abs(r) < 0.02] = 0.0                         # quantised flat at the crossings
    f, z = sa._ringing(r, 0.01)
    assert f is not None and 1 / (2 * f) == pytest.approx(80, abs=2)


def test_tilted_plateau_is_not_ringing():
    """10 Hz at 327 kSa/s: the bow left by a line fitted to a tilted plateau read as a
    23 Hz 'ringing'."""
    m = square(10, 70e3, 0.5, gain=20.0)
    assert m["ring_hz"] is None
    assert m["tilt"] == pytest.approx(100 * math.tanh(math.pi * 3 / 10 / 2), abs=1.0)


# ---- STEP-R3: range of the oscillation check below 76 Hz ---------------------------------- #
def test_low_tone_oscillation_check_does_not_clip(app, monkeypatch):
    """Before: 20 Hz, 2.1 V pk, both channels: 4 runs in 10 autoranged onto 2 V from a
    record holding 94° of the cycle, and every later record clipped (start phase 4 here
    did; 2 records instead of 32 to keep it quick)."""
    import step_tab as st
    monkeypatch.setattr(st, "OSC_MAX_RECORDS", 2)
    for seed in (3, 4, 5):
        cfg = SimpleNamespace(run=1, mode=1, osc_freq=20.0, level=2.1, channels=[0, 1],
                              repeat=False, load_note="8", load=8.0, max_power=15.0,
                              gen_limit=5.0, simulate=True)
        w = st.StepWorker(cfg)
        out = []
        w.result.connect(out.append)
        dev = st.SimStep(cfg)
        dev.should_stop = lambda: False
        dev.rng = np.random.default_rng(seed)
        w._oscillation(dev)
        c = out[0]["chans"][0]
        assert not c["clip"] and c["range"] == 4


def test_power_limit_from_the_gain_before_driving(app):
    """The power check no longer depends on where a part-period record falls: it is made
    from the gain capture, before the generator is turned up."""
    import step_tab as st
    cfg = SimpleNamespace(run=1, mode=1, osc_freq=20.0, level=8.0, channels=[0], repeat=False,
                          load_note="8", load=8.0, max_power=2.0, gen_limit=5.0, simulate=True)
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    levels = []
    orig = dev.set_amplitude
    dev.set_amplitude = lambda a: (levels.append(a), orig(a))[1]
    with pytest.raises(RuntimeError, match="would reach .* power limit"):
        w._oscillation(dev)
    assert not any(a > 0 for a in levels)


# ---- BAL-R1: outside the open calibration --------------------------------------------------- #
def test_open_calibration_is_extended_as_r_parallel_c():
    """Before: Im Y held at its 100 kHz value - 0.10 × the true one at 1 MHz, 10 × at 100 Hz."""
    import balance_tab as bt
    c = 140e-12
    y = lambda f: 1e-6 + 2j * math.pi * f * c          # noqa: E731
    cal = [(f, y(f)) for f in np.logspace(3, 5, 11)]
    for f in (100.0, 1.47e5, 4.64e5, 1e6, 1e4):      # outside, and a calibrated one
        assert bt.scope_admittance(f, 0, cal) == pytest.approx(y(f), rel=1e-6)
    assert bt.open_cal_covers(1.01e5, cal) and bt.open_cal_covers(1e3, cal)
    assert not bt.open_cal_covers(1.5e5, cal) and not bt.open_cal_covers(500, cal)
    assert bt.open_cal_covers(1e6, None)


def _balance_run(freqs, open_cal=None, calibrating=False):
    import balance_tab as bt
    cfg = SimpleNamespace(run=1, mode=2, freqs=list(freqs), amplitude=0.2, rs=100e3,
                          c_in=100e-12, open_cal=open_cal, calibrating=calibrating, probe1=1,
                          probe2=1, averages=1, resolution=12, mains=50.0, simulate=True,
                          record_length=10000, periods=20)
    w = bt.SweepWorker(cfg)
    pts = []
    w.point.connect(pts.append)
    w.run()
    return pts


def test_input_impedance_beyond_the_open_calibration(app):
    """Simulated 100 kΩ ∥ 120 pF, calibrated over 1 … 100 kHz, swept to 1 MHz: before,
    |Zin| read 21 … 43 % low above 100 kHz and nothing said so."""
    cal = [(p["freq"], p["y_open"]) for p in _balance_run(np.geomspace(1e3, 1e5, 5),
                                                          calibrating=True)]
    pts = _balance_run(np.geomspace(1e3, 1e6, 7), open_cal=cal)
    for p in pts:
        zt = 1 / (1 / 100e3 + 2j * math.pi * p["freq"] * 120e-12)
        assert abs(p["z"]) == pytest.approx(abs(zt), rel=0.02)
        assert p["outside_cal"] == (p["freq"] > 1.02e5)


def test_summary_names_the_points_outside(app):
    import balance_tab as bt
    tab = bt.BalanceTab()
    tab.mode.setCurrentIndex(2)
    tab.open_cal = [(1e3, 1e-6 + 1e-6j), (1e5, 1e-6 + 1e-4j)]
    tab.points[2] = [dict(freq=f, H=0.5 + 0j, clip=False, v1=0.2, v2=0.1, calibrating=False,
                          z=1e4 + 0j, outside_cal=f > 1e5) for f in (1e4, 1e5, 1e6)]
    text = tab._sweep_summary(2)
    assert "1 point(s) outside the open calibration" in text


# ---- BODE-R1: near k·fs/2 ------------------------------------------------------------------ #
@pytest.mark.parametrize("bits, f", [(14, 1.5625e6), (16, 97656.25), (16, 195312.5),
                                     (16, 390625.0), (16, 585937.5), (14, 1.5e6), (12, 1e6)])
def test_bode_point_at_a_multiple_of_half_the_sample_rate(bits, f):
    """Before: 14 bit 1.5625 MHz read −47.29 dB / −180° (true −43.88 dB / −89.63°), 16 bit
    195.3 kHz read +17.7 dB (true −25.8 dB)."""
    import bode_hs3 as bh
    dev = bh.Simulated(resolution=bits)
    args = SimpleNamespace(amplitude=1.0, mode="transfer", mains=50.0, record_length=10000,
                           periods=20)
    dev.set_frequency(f)
    r = bh.measure_point(dev, f, args, [dev.set_range(0, 8), dev.set_range(1, 8)])
    h = dev.transfer_h(f)
    assert r["gain_db"] == pytest.approx(20 * math.log10(abs(h)), abs=0.3)
    assert r["phase_deg"] == pytest.approx(math.degrees(np.angle(h)), abs=1.0)
    assert bh.nyquist_clear(f, r["fs"], 10000) >= bh.NYQ_CLEAR
    assert r["aliased"] == (f > r["fs"] / 2)


def test_clear_rate():
    import bode_hs3 as bh
    assert bh.clear_rate(1e3, 1e6, 10000) == 1e6
    fs = bh.clear_rate(1.5625e6, 3.125e6, 10000)
    assert fs < 3.125e6 and bh.nyquist_clear(1.5625e6, fs, 10000) >= bh.NYQ_CLEAR
    assert bh.nyquist_clear(1.5625e6, 3.125e6, 10000) == pytest.approx(0, abs=1e-9)


def test_stereo_above_half_the_sample_rate_is_refused():
    import bode_hs3 as bh
    dev = bh.Simulated(resolution=16)
    dev.set_generator_trigger(True)
    args = SimpleNamespace(amplitude=1.0, mode="stereo", mains=50.0, record_length=10000,
                           periods=20)
    dev.set_frequency(195312.5)
    with pytest.raises(RuntimeError, match="above half the sample rate"):
        bh.measure_point(dev, 195312.5, args, [8, 8])
    dev.set_frequency(50e3)
    r = bh.measure_point(dev, 50e3, args, [dev.set_range(0, 8), dev.set_range(1, 8)])
    assert not r["aliased"]


# ---- BODE-R2: calibration label ------------------------------------------------------------ #
def test_cal_label_after_calibration_and_apply(app, monkeypatch, tmp_path):
    """Before: right after 'Measure calibration…' and after re-ticking 'Apply', the label
    said all 7 points were outside the calibrated frequencies (they were all corrected)."""
    import settings_store
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    import tiepie_gui as tg
    ok = staticmethod(lambda *a, **k: tg.QMessageBox.Ok)     # the loop-back prompt
    monkeypatch.setattr(tg.QMessageBox, "question", ok)
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(tg.QMessageBox, name, staticmethod(lambda *a, **k: None))

    def wait(tab):
        t0 = time.time()
        while tab.is_running() and time.time() - t0 < 60:
            app.processEvents()
            time.sleep(0.01)
        for _ in range(10):
            app.processEvents()

    b = tg.BodeTab()
    b.simulate.setChecked(True)
    b.fstart.setText("100")
    b.fstop.setText("10k")
    b.points.setValue(3)
    b.measure_calibration()
    wait(b)
    assert "outside the calibrated" not in b.cal_label.text()
    b.start_sweep()
    wait(b)
    assert all(r["calibrated"] for r in b.results)
    b.apply_cal.setChecked(False)
    app.processEvents()
    b.apply_cal.setChecked(True)
    app.processEvents()
    assert all(r["calibrated"] for r in b.results)
    assert "outside the calibrated" not in b.cal_label.text()
