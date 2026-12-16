"""Eighth review findings for the Bias & balance tab (BIC8-1, BIC8-3 balance part, BIC8-4,
BIC8-6, BIC8-7).

Simulation only: nothing here opens the HS3.
"""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import balance_tab as bt  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _no_dialogs(monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))


def _cfg(mode, **kw):
    d = dict(run=1, mode=mode, freqs=list(np.geomspace(20, 200e3, 9)), amplitude=0.1,
             rs=1e5, c_in=1e-10, open_cal=None, open_cal_probe=1, calibrating=False,
             probe1=1, probe2=10 if mode == 3 else 1, averages=1, resolution=12,
             mains=50.0, simulate=True, record_length=10000, periods=20)
    d.update(kw)
    return SimpleNamespace(**d)


def _run(cfg):
    w = bt.SweepWorker(cfg)
    out = dict(status=[], failed=[], points=[])
    w.status.connect(out["status"].append)
    w.failed.connect(out["failed"].append)
    w.point.connect(out["points"].append)
    w.run()
    return out


def _resonant_sim(monkeypatch, dead_when):
    """n = 35 with a Q = 8 resonance at 45 kHz (the reviewer's case); CH1 reads only
    noise while dead_when(sim) is true. Logs the true voltage at the HS3 CH2 input."""
    log = []

    class Sim(bt.SimBalance):
        def transfer_h(self, f):
            u = f / 45e3
            h = 35.0 / (1 - u * u + 1j * u / 8.0)
            return h * self.cfg.probe1 / self.cfg.probe2

        def acquire(self, fs, n):
            log.append(self.amp * abs(self.transfer_h(self.f)))
            fs, x1, x2 = super().acquire(fs, n)
            if dead_when(self):
                x1 = self.rng.normal(0, 0.2e-3, len(x1))
            return fs, x1, x2

    monkeypatch.setattr(bt, "SimBalance", Sim)
    return log


# --------------------------------------------------------------------------- BIC8-1
def test_bic8_1_dead_ch1_in_low_level_scan_is_fatal(monkeypatch):
    """Before: max(n_max, nan) kept 0, safe = inf, and the sweep drove 12 V pk into the
    resonance: 288 V pk at the HS3 CH2 input."""
    log = _resonant_sim(monkeypatch, lambda s: True)
    out = _run(_cfg(3, amplitude=12.0, freqs=list(np.geomspace(20, 200e3, 25))))
    assert out["failed"] and "No signal on CH1" in out["failed"][0]
    assert "CH1 wiring" in out["failed"][0]
    assert not out["points"]
    assert max(log) < bt.TRANSFORMER_CEILING_VPK


def test_bic8_1_dead_ch1_in_main_sweep_is_fatal(monkeypatch):
    """CH1 drops out after the low-level scan: the main sweep's NaN ratio passed the
    ceiling check (NaN > ceiling is False) and the run ended 'Done' with NaN points."""
    _resonant_sim(monkeypatch, lambda s: s.amp > bt.TRANSFORMER_PROBE_VPK * 1.01)
    out = _run(_cfg(3, amplitude=0.5))
    assert out["failed"] and "No signal on CH1" in out["failed"][0]
    assert not out["points"]
    assert "Done" not in out["status"]


def test_bic8_1_non_finite_ratio_without_flag_is_dead():
    r = dict(gain_db=float("nan"), phase_deg=0.0)
    assert bt.point_dead(r)
    assert bt.point_dead(dict(gain_db=0.0, phase_deg=0.0, dead_ch1=True))
    assert not bt.point_dead(dict(gain_db=-6.0, phase_deg=10.0))


# --------------------------------------------------------------------------- BIC8-3
def test_bic8_3_balance_sweep_with_dead_ch1_is_not_done(monkeypatch):
    """Push-pull balance with CH1 dead above 1 kHz: no NaN points, no plain 'Done'."""
    class Sim(bt.SimBalance):
        def acquire(self, fs, n):
            fs, x1, x2 = super().acquire(fs, n)
            if self.f > 1e3:
                x1 = self.rng.normal(0, 0.2e-3, len(x1))
            return fs, x1, x2

    monkeypatch.setattr(bt, "SimBalance", Sim)
    out = _run(_cfg(1, probe1=10, probe2=10))
    assert not out["failed"]
    assert out["points"]
    assert all(np.isfinite(abs(p["H"])) for p in out["points"])
    assert out["status"][-1] != "Done"
    assert "no signal at ch1" in out["status"][-1].lower()


def test_bic8_3_measure_open_with_dead_ch1_is_refused(monkeypatch):
    class Sim(bt.SimBalance):
        def acquire(self, fs, n):
            fs, x1, x2 = super().acquire(fs, n)
            if self.f > 1e3:
                x1 = self.rng.normal(0, 0.2e-3, len(x1))
            return fs, x1, x2

    monkeypatch.setattr(bt, "SimBalance", Sim)
    out = _run(_cfg(2, calibrating=True))
    assert out["status"][-1].startswith("Calibration not stored")


def test_bic8_3_all_dead_is_a_failure(monkeypatch):
    class Sim(bt.SimBalance):
        def acquire(self, fs, n):
            fs, x1, x2 = super().acquire(fs, n)
            return fs, self.rng.normal(0, 0.2e-3, len(x1)), x2

    monkeypatch.setattr(bt, "SimBalance", Sim)
    out = _run(_cfg(2, freqs=[100.0, 1e3]))
    assert out["failed"] and "No signal on CH1" in out["failed"][0]
    assert not out["points"]


def _pt(mode, f, H, **kw):
    d = dict(run=1, mode=mode, freq=f, H=H, clip=False, v1=0.1, v2=0.1,
             calibrating=False)
    d.update(kw)
    return d


def test_bic8_3_summaries_skip_nan_points(app):
    tab = bt.BalanceTab()
    nan = complex(float("nan"), float("nan"))
    tab.points[1] = [_pt(1, f, -1.02 + 0.01j) for f in (20.0, 1e3, 20e3)]
    tab.points[1].insert(1, _pt(1, 500.0, nan))
    s1 = tab._sweep_summary(1)
    assert "nan" not in s1.lower() and "largest phase error" in s1
    assert "500 Hz" not in s1.split("largest phase error")[1].split("<br>")[0]
    tab.points[2] = [_pt(2, f, 0.5 + 0j, z=1e5 + 0j) for f in (20.0, 1e3, 20e3)]
    tab.points[2].insert(1, _pt(2, 500.0, nan, z=nan))
    s2 = tab._sweep_summary(2)
    assert "nan" not in s2.lower() and "|Z|" in s2
    tab.close()


def test_bic8_3_measure_open_never_stores_nan(app):
    """Before: NaN is truthy, so a NaN y_open entered the calibration and poisoned every
    later input-impedance sweep through np.interp."""
    tab = bt.BalanceTab()
    tab.cfg = _cfg(2, calibrating=True)
    nan = complex(float("nan"), float("nan"))
    y = 1e-6 + 2j * math.pi * 1e3 * 100e-12
    tab._cal_points = [dict(freq=f, H=0.9 + 0j, y_open=y) for f in (20.0, 1e3, 20e3)]
    tab._cal_points.append(dict(freq=50e3, H=nan, y_open=nan))
    tab.status.setText("Open calibration stored")
    tab._on_finished()
    assert tab.open_cal and len(tab.open_cal) == 3
    assert all(np.isfinite(abs(v)) for _, v in tab.open_cal)
    # too few finite points: refused
    tab.open_cal = None
    tab._cal_points = [dict(freq=20.0, H=0.9 + 0j, y_open=y),
                       dict(freq=1e3, H=nan, y_open=nan)]
    tab.status.setText("Open calibration stored")
    tab._on_finished()
    assert tab.open_cal is None
    assert tab.status.text().startswith("Calibration not stored")
    tab.close()


# --------------------------------------------------------------------------- BIC8-4
def test_bic8_4_zero_applies_to_the_resistor_reading_range(app, monkeypatch):
    """The documented workflow: read across the resistors, short the tips (autoranges
    down to ±0.2 V), click Zero, then back on the resistors (±0.4 V when coming from
    below). Before: the zero was stored for ±0.2 V only; readings stayed 3 mV off."""
    state = {"n": 0}

    class Sim(bt.SimBias):
        def _channel(self, ch, fs, n, t0):
            if 2 <= state["n"] <= 5:
                return np.full(n, 0.003)
            return super()._channel(ch, fs, n, t0) + 0.003

    monkeypatch.setattr(bt, "SimBias", Sim)
    cfg = SimpleNamespace(run=1, mode=0, channels=[0, 1], probes=[1, 1],
                          r_ohm=[10.0, 10.0], mains=50.0, simulate=True)
    w = bt.BiasWorker(cfg)
    out = []

    def on(r):
        out.append(r)
        state["n"] += 1
        if state["n"] == 4:
            w.zero_pending.set()
        if state["n"] >= 9:
            w.stop()

    w.reading.connect(on)
    w.run()
    zi = [i for i, r in enumerate(out) if r["zero"]]
    assert len(zi) == 1
    zeros = out[zi[0]]["chans"][0]["zeros"]
    later = [r for r in out[zi[0] + 1:] if r["chans"][0]["dc"] > 0.1]
    assert later
    for r in later:
        assert r["chans"][0]["range"] in zeros
        assert zeros[r["chans"][0]["range"]] == pytest.approx(0.003, abs=2e-4)

    # the tab takes the offset off those readings
    tab = bt.BalanceTab()
    tab._run = 1
    tab.cfg = cfg
    tab._zero_next = True
    tab._on_reading(out[zi[0]])
    r = later[-1]
    raw = r["chans"][0]["dc"]
    tab._on_reading(r)
    assert tab.history[-1]["chans"][0]["dc"] == pytest.approx(raw - 0.003, abs=2e-4)
    tab.close()


# --------------------------------------------------------------------------- BIC8-6
def test_bic8_6_pending_limit_not_written_before_ceiling_check(monkeypatch):
    """A limit pushed right after the low-level scan was written to the generator by
    _adopt_amp(dev) before the ceiling check refused it."""
    amps = []

    def transfer_h(self, f):
        return 75.0 * self.cfg.probe1 / self.cfg.probe2      # safe = 9.6 V pk

    orig_set = bt.SimBalance.set_amplitude

    def set_amplitude(self, a):
        amps.append(a)
        return orig_set(self, a)

    monkeypatch.setattr(bt.SimBalance, "transfer_h", transfer_h)
    monkeypatch.setattr(bt.SimBalance, "set_amplitude", set_amplitude)
    cfg = _cfg(3, amplitude=5.0, freqs=[20.0, 1e3])
    w = bt.SweepWorker(cfg)
    orig_low = w._low_level_sweep

    def low(*a, **k):
        n = orig_low(*a, **k)
        w.set_amplitude(12.0)                  # pushed by the Amplifier tab just now
        return n

    w._low_level_sweep = low
    failed, pts = [], []
    w.failed.connect(failed.append)
    w.point.connect(pts.append)
    w.run()
    assert failed and "above the safe ceiling" in failed[0]
    assert not pts
    assert all(a <= bt.TRANSFORMER_PROBE_VPK + 1e-9 for a in amps)


# --------------------------------------------------------------------------- BIC8-7
def test_bic8_7_advice_depends_on_ch2_probe():
    assert "×10 probe" in bt.ch2_advice(1)
    # no ×100 advice either: through ×10 the primary is already far above its 100 V pk
    # limit when the HS3 input is at its ceiling (updated for review BIC9-2)
    assert "×10 probe" not in bt.ch2_advice(10) and "×100" not in bt.ch2_advice(10)
    assert "probe" not in bt.ch2_advice(100)


def test_bic8_7_transformer_error_with_x10_does_not_advise_x10(monkeypatch):
    def transfer_h(self, f):
        return 75.0 * self.cfg.probe1 / self.cfg.probe2

    monkeypatch.setattr(bt.SimBalance, "transfer_h", transfer_h)
    out = _run(_cfg(3, amplitude=12.0, freqs=[20.0, 100.0]))
    assert out["failed"]
    assert "×10 probe on CH2" not in out["failed"][0]
    # 900 V pk on the primary: a ×100 probe would not help (updated for review BIC9-2)
    assert "×100 probe" not in out["failed"][0]
    assert "lower the generator amplitude" in out["failed"][0]
