"""Fixes from the fourth review for the Bias & balance and Output impedance tabs
(BAL4-1 … BAL4-10)."""

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import balance_tab as bt  # noqa: E402
import impedance_tab as it  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _reading(run, dc, rng, *, zero=False, i=None):
    return dict(run=run, t=0.0, zero=zero,
                chans={0: dict(dc=dc, i=i if i is not None else dc / 10.0, ripple1=0.0,
                               ripple2=0.0, ripple=0.0, clip=False, range=rng)})


# ---- BAL4-1: an open R2 above a safe level is refused before any drive ------------------- #
def test_open_load_is_refused_at_a_high_amplitude(app, monkeypatch):
    """Before: start() ran sweep 2 with R2 = none at the set amplitude (2 V pk)."""
    msgs = []
    monkeypatch.setattr(it.QMessageBox, "warning", staticmethod(lambda *a: msgs.append(a[2])))
    tab = it.ZoutTab()
    tab.method.setCurrentIndex(it.TWO_LOADS)
    tab.r2.setValue(0.0)
    tab.amplitude.setValue(2.0)
    tab.simulate.setChecked(True)
    tab.start()
    assert not tab.is_running() and tab.worker is None
    assert msgs and "open" in msgs[0].lower() and "load" in msgs[0].lower()


# ---- BAL4-2: the primary voltage n · generator is checked after the first point ----------- #
def test_transformer_ratio_over_the_range_stops_the_sweep(app):
    """Before: 25:1 at 4 V pk put about 100 V pk on CH2 (80 V range / 200 V rating) and the
    sweep went on; clipping was reported only at the end."""
    cfg = SimpleNamespace(run=1, mode=3, freqs=[20.0, 100.0, 1e3], amplitude=4.0,
                          rs=100e3, c_in=100e-12, open_cal=None, calibrating=False,
                          probe1=1, probe2=1, averages=1, resolution=12, mains=50.0,
                          simulate=True, record_length=10000, periods=20)
    w = bt.SweepWorker(cfg)
    failed, pts = [], []
    w.failed.connect(failed.append)
    w.point.connect(pts.append)
    w.run()
    assert failed and "primary" in failed[0].lower() and "80 V" in failed[0]
    assert not pts                       # stopped before emitting the first point


# ---- BOD4-2 (shared): lowering the generator limit lowers a running Balance sweep -------- #
def test_running_sweep_amplitude_can_be_lowered(app, monkeypatch):
    """Before: the worker kept c.amplitude, so a limit lowered mid-sweep did not lower the
    drive (the Balance tab shares the Bode defect)."""
    cfg = SimpleNamespace(run=1, mode=1, freqs=[20.0, 100.0, 1e3], amplitude=0.5,
                          rs=100e3, c_in=100e-12, open_cal=None, calibrating=False,
                          probe1=1, probe2=1, averages=1, resolution=12, mains=50.0,
                          simulate=True, record_length=10000, periods=20)
    w = bt.SweepWorker(cfg)
    pts = []
    w.point.connect(pts.append)
    w.failed.connect(lambda m: pytest.fail(m))
    orig = bt.SimBalance.set_frequency

    def set_frequency(dev, f):
        if f >= 100.0 and cfg.amplitude == 0.5:
            w.set_amplitude(0.1)          # what the Amplifier tab's lower limit sends
        return orig(dev, f)

    monkeypatch.setattr(bt.SimBalance, "set_frequency", set_frequency)
    w.run()
    assert cfg.amplitude == pytest.approx(0.1)
    # BIC7-3: the point in hand is re-measured at the lowered level (as the Bode tab),
    # not kept at the old 0.5 V pk
    assert [p["v1"] for p in pts] == pytest.approx([0.5, 0.1, 0.1], rel=0.01)


# ---- BAL4-3: a pending zero does not survive start --------------------------------------- #
def test_pending_zero_is_cleared_by_start(app, monkeypatch):
    """Before: Zero, Stop, Start, then the first live reading became the offset."""
    monkeypatch.setattr(bt.BiasWorker, "start", lambda self: None)
    tab = bt.BalanceTab()
    tab.mode.setCurrentIndex(0)
    tab.simulate.setChecked(True)
    tab._zero_next = True
    tab.start()
    assert not tab._zero_next
    tab._on_reading(_reading(tab._run, 0.35, 0.8))
    assert tab.last and tab.last[0]["dc"] == pytest.approx(0.35)
    assert tab.zero[0] == {}             # the reading was measured, not stored as the offset


# ---- BAL4-4: clipped points are left out of the curves, summary and interpolation -------- #
def test_clipped_points_are_left_out_of_the_numbers(app):
    """Before: a clipped 250:1 point at 100 Hz gave a 137:1 ratio at 1 kHz and a
    'resonance 100 Hz, +20 dB'."""
    tab = bt.BalanceTab()
    pts = [dict(freq=20.0, H=25 + 0j, clip=False, v1=0.5, v2=12.5, calibrating=False),
           dict(freq=100.0, H=250 + 0j, clip=True, v1=0.5, v2=125.0, calibrating=False),
           dict(freq=10e3, H=25 + 0j, clip=False, v1=0.5, v2=12.5, calibrating=False)]
    tab.points[3] = pts
    assert bt.interp_complex(pts, 1e3, "H") == pytest.approx(25.0, rel=0.01)
    f, _mag, _ph = tab._series(3, pts)
    assert list(f) == [20.0, 10e3]
    text = tab._sweep_summary(3)
    assert "resonance" not in text
    assert "an input clipped at some points" in text


# ---- BAL4-5: the input-impedance model follows the CH2 probe ----------------------------- #
def test_input_impedance_scales_the_scope_model_by_the_probe():
    """Before: with a ×10 probe a 1 MΩ input read about 10 MΩ (at 20 Hz the cable
    capacitance is negligible, so the 1 MΩ / 40 pF model alone shows the error)."""
    f, rs = 20.0, 100e3
    y10 = bt.scope_admittance(f, 100e-12, probe=10)
    zin = 1e6 + 0j
    zn = 1 / (1 / zin + y10)
    H = zn / (rs + zn)
    z = bt.input_impedance(H, rs, y10)
    assert abs(z) == pytest.approx(1e6, rel=2e-3)
    # the ×1 model ignores the probe and reads about 10 MΩ
    assert abs(bt.input_impedance(H, rs, bt.scope_admittance(f, 100e-12))) > 5e6


def test_open_calibration_is_scaled_to_the_probe_in_use():
    f = 1e3
    cal = [(f, 1e-6 + 1e-9j)]
    y = bt.scope_admittance(f, 0, cal, probe=10, cal_probe=10)
    assert y == pytest.approx(1e-6 + 1e-9j)
    assert bt.scope_admittance(f, 0, cal, probe=1, cal_probe=10) == pytest.approx(
        10 * (1e-6 + 1e-9j))


def test_open_calibration_records_its_probe(app):
    tab = bt.BalanceTab()
    tab.cfg = SimpleNamespace(mode=2, calibrating=True, probe2=10)
    tab._cal_points = [dict(freq=1e3, H=0.5, y_open=1e-6 + 1e-9j),
                       dict(freq=10e3, H=0.5, y_open=1e-6 + 1e-8j)]
    tab.status.setText("Open calibration stored")
    tab._on_finished()
    assert tab.open_cal is not None and tab.open_cal_probe == 10


# ---- BAL4-6: no signal at CH2 is reported, not a few mΩ ---------------------------------- #
def test_no_signal_at_ch2_is_detected():
    """H ≈ 1e-5 (dead or swapped CH2) used to give about 0.2 mΩ and a DF of thousands."""
    assert not it.ch2_signal(2.0, 2e-5)          # H = 1e-5
    assert it.ch2_signal(2.0, 9e-5)              # H = 4.5e-5: a 1 mΩ Zout is real
    z = it.output_impedance(1e-5 + 0j, 22.0, 8.0)
    assert z is not None and abs(z) < 0.01       # the old path: a few mΩ


def test_dead_ch2_point_is_rejected_and_reported(app, monkeypatch):
    """The point is not turned into a few mΩ: zout stays unset and no_ch2 is flagged."""
    monkeypatch.setattr(it.SimInjection, "transfer_h", lambda self, f: 0j)
    cfg = SimpleNamespace(method=it.INJECTION, r1=8.0, r2=16.0, rs=22.0, load=8.0,
                          channel=0, run=1, freqs=[1e3], amplitude=2.0, averages=1,
                          resolution=14, simulate=True, mode="transfer", mains=50.0,
                          record_length=10000, periods=20)
    w = it.ZoutWorker(cfg)
    pts = []
    w.point.connect(pts.append)
    w.failed.connect(lambda m: pytest.fail(m))
    w.run()
    assert len(pts) == 1
    assert pts[0]["no_ch2"] and pts[0]["zout"] is None


# ---- BAL4-7: zeros are stored per range -------------------------------------------------- #
def test_zero_taken_on_one_range_applies_only_on_that_range(app):
    tab = bt.BalanceTab()
    tab.cfg = SimpleNamespace(mode=0, r_ohm=[10.0, 10.0])
    tab._run = 7
    tab.smooth.setValue(1)
    tab._zero_next = True
    tab._on_reading(_reading(7, 0.005, 0.8, zero=True))
    assert tab._zero_next is False
    assert tab.zero[0][0.8] == pytest.approx(0.005)
    tab._on_reading(_reading(7, 0.355, 0.8))
    assert tab.last[0]["dc"] == pytest.approx(0.350)
    tab._on_reading(_reading(7, 0.355, 2.0))
    assert tab.last[0]["dc"] == pytest.approx(0.355)      # no offset on this range


# ---- BAL4-8: the threshold is on the current, not a fixed 10 mV -------------------------- #
def test_small_sense_resistor_keeps_the_match_and_ripple(app):
    """0.1 Ω at 35 mA is 3.5 mV: before, it read 'hardly any DC' and lost both."""
    tab = bt.BalanceTab()
    tab.last = {
        0: dict(dc=0.0035, i=0.035, ripple1=5e-4, ripple2=2e-4, ripple=3e-4, clip=False),
        1: dict(dc=0.00381, i=0.0381, ripple1=5e-4, ripple2=2.2e-4, ripple=3.1e-4,
                clip=False)}
    _big, text = tab._bias_text()
    assert "hardly any DC" not in text
    assert "Difference CH2 − CH1" in text
    assert "%" in text                     # the ripple percentage is shown


# ---- BAL4-9: no centre-tap (half-primary) wiring is offered ------------------------------ #
def test_transformer_wiring_has_no_centre_tap(app):
    tab = bt.BalanceTab()
    tab.mode.setCurrentIndex(3)
    text = tab.wiring.text().lower()
    assert "centre tap" not in text and "center tap" not in text
    assert "plate to plate" in text


# ---- BAL4-10: a zero clears the stale display -------------------------------------------- #
def test_zero_clears_the_display(app):
    tab = bt.BalanceTab()
    tab.cfg = SimpleNamespace(mode=0, r_ohm=[10.0, 10.0])
    tab._run = 3
    tab.smooth.setValue(1)
    tab.last = {0: dict(dc=0.35, i=0.035, ripple1=0, ripple2=0, ripple=0, clip=False)}
    tab._zero_next = True
    tab._on_reading(_reading(3, 0.005, 0.8, zero=True))
    assert tab.last is None
    assert "Start to read" in tab.big.text()
