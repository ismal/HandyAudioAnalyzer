"""Eighth review (2026-12), THD vs power / THD vs frequency findings FFT8-1 ... FFT8-3.
Simulation only: nothing here opens the HS3."""
import csv
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                   # noqa: E402
import pytest                                        # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox   # noqa: E402

import freq_tab                                      # noqa: E402
import power_tab                                     # noqa: E402
import settings_store                                # noqa: E402
import thd_tab                                       # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    """No settling waits, no simulated capture time."""
    clock = SimpleNamespace(sleep=lambda s: None, monotonic=time.monotonic, time=time.time,
                            strftime=time.strftime)
    monkeypatch.setattr(power_tab, "time", clock)
    monkeypatch.setattr(thd_tab, "time", clock)
    monkeypatch.setattr(power_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(freq_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(thd_tab, "wait", lambda *a, **k: None)


@pytest.fixture(autouse=True)
def no_dialogs(monkeypatch, tmp_path):
    out = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: out.append(a[2])))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: out.append(a[2])))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    return out


def _cfg(**kw):
    c = dict(run=1, mode=0, freqs=[997.0], channels=[0, 1], power=1.0, level=1.0,
             p_start=0.01, ppd=6, n_harm=10, n_avg=1, bandwidth=80e3, record_length=65536,
             load=8.0, max_power=15.0, max_thd=10.0, gen_limit=12.0, simulate=True,
             open_timeout=1.0)
    c.update(kw)
    return SimpleNamespace(**c)


class SeededAmp(power_tab.SimAmp):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.rng = np.random.default_rng(1)


class CappedAmp(SeededAmp):
    """Hard compression in front of the amplifier: above an input of CAP V pk (~2 W) the
    input rises only as the 0.3th power of the drive, so the limit stays out of reach
    however far the generator is turned up. (It was a flat cap; since review FFT9-5 an
    output that no longer follows the drive at all ends the ramp before the limit tries.)"""
    CAP = 0.3

    def capture(self, should_stop=None):
        amp = self.amp
        self.amp = amp if amp <= self.CAP else self.CAP * (amp / self.CAP) ** 0.3
        try:
            return super().capture(should_stop)
        finally:
            self.amp = amp


def _run(worker, monkeypatch, amp_cls=SeededAmp):
    monkeypatch.setattr(power_tab, "SimAmp", amp_cls)
    monkeypatch.setattr(freq_tab, "SimAmp", amp_cls)
    pts, st = [], []
    worker.point.connect(pts.append)
    worker.status.connect(st.append)
    worker.failed.connect(lambda m: st.append("FAIL " + m))
    worker.run()                                    # synchronously, in this thread
    return pts, st


# --------------------------------------------------------------------------- FFT8-1
def test_fft8_1_ramp_reaims_at_max_power_with_fresh_gain(app, monkeypatch):
    """The compressing simulated amplifier landed at 7.36 W of 8.5 W on the one step aimed
    at Max. output power and the ramp ended "power limit reached". Now it re-aims with the
    measured gain and really gets close to the limit, never above 1.05x."""
    cfg = _cfg(max_power=8.5, max_thd=50.0)
    w = power_tab.PowerSweepWorker(cfg)
    pts, st = _run(w, monkeypatch)
    (f, reason), = w.reasons
    assert reason == "power limit 8.5 W reached", st
    top = max(max(p["power"][ch] for ch in cfg.channels) for p in pts)
    assert 0.95 * 8.5 <= top <= 1.05 * 8.5, top


def test_fft8_1_p_at_max_thd_found_below_the_limit(app, monkeypatch):
    """The reviewer's case: Max. THD 10 % lies at ~7.9 W, just under the limit; the ramp
    must reach it (P at 10 % CH1 was "> 7.36 W", not found)."""
    cfg = _cfg(max_power=8.5, max_thd=10.0)
    w = power_tab.PowerSweepWorker(cfg)
    pts, st = _run(w, monkeypatch)
    assert w.reasons[0][1] == "THD limit 10 % reached", st
    assert power_tab.power_at_thd(pts, 0, 10.0) is not None
    assert max(max(p["power"]) for p in pts) <= 1.05 * 8.5


def test_fft8_1_limit_tries_are_bounded(app, monkeypatch):
    """An amplifier that cannot reach the limit at all ends after a few tries aimed at it,
    with a reason that says how far it got."""
    cfg = _cfg(max_power=15.0, max_thd=50.0, p_start=0.5, ppd=3, gen_limit=100.0)
    w = power_tab.PowerSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, CappedAmp)
    reason = w.reasons[0][1]
    assert reason.startswith("power limit: reached only "), (reason, st)
    aimed = [p for p in pts if p["target"] == pytest.approx(15.0) and not p["levelling"]]
    assert len(aimed) == power_tab.LIMIT_TRIES
    assert max(max(p["power"]) for p in pts) < 0.95 * 15.0


def test_fft8_1_power_bandwidth_ramp_reaches_the_limit(app, monkeypatch):
    """Power bandwidth uses the same ramp: with the THD level out of reach it ends close
    to Max. output power, not at the first short step."""
    cfg = _cfg(mode=1, max_power=8.5, max_thd=50.0, level=40.0, p_start=0.01, ppd=6)
    w = freq_tab.FreqSweepWorker(cfg)
    pts, st = _run(w, monkeypatch)
    assert len(pts) == 1, st
    p = pts[0]
    assert p["reason"] == "power limit 8.5 W reached", st
    assert 0.95 * 8.5 <= max(r for r in p["reached"] if r is not None) <= 1.05 * 8.5


# --------------------------------------------------------------------------- FFT8-2
def _lowered_fixed_power_run(monkeypatch):
    """A fixed-power run at 1 W whose Max. output power is lowered to 0.2 W mid-run."""
    cfg = _cfg(freqs=[997.0, 2000.0], power=1.0, max_power=15.0, max_thd=50.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = SeededAmp(cfg)
    state = {"trig": False}

    def fake_wait(seconds, should_stop=None):
        if not state["trig"] and dev.amp > 0.15:
            state["trig"] = True
            w.set_limits(max_power=0.2)
            if should_stop:
                should_stop()

    monkeypatch.setattr(freq_tab, "wait", fake_wait)
    pts = []
    w.point.connect(pts.append)
    w._fixed_power(dev, dev.rates())
    assert state["trig"] and len(pts) == 2
    return cfg, pts


def test_fft8_2_reference_and_csv_use_the_power_run_at(app, monkeypatch, tmp_path):
    cfg, pts = _lowered_fixed_power_run(monkeypatch)
    assert cfg.run_powers == pytest.approx((0.2, 0.2))
    tab = freq_tab.FreqTab()
    tab.cfg, tab.mode_of_points, tab.points = cfg, 0, pts
    tab._toggle_reference()
    assert tab.ref_settings["power"] == pytest.approx(0.2)
    assert "0.2 W" in tab._reference_text() and "1 W" not in tab._reference_text()

    # a new run really at 0.2 W matches the reference ...
    tab.cfg = _cfg(power=0.2)
    assert not tab._reference_mismatch()
    # ... one at the 1 W originally requested does not
    tab.cfg = _cfg(power=1.0)
    assert tab._reference_mismatch()

    tab.cfg = cfg
    path = str(tmp_path / "thd_vs_frequency.csv")
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    tab.export_csv()
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    head = next(r for r in rows if r and r[0].startswith("# THD at fixed power"))
    assert "power 0.2 W" in head, head


def test_fft8_2_mixed_powers_are_shown_as_a_range(app):
    cfg = _cfg(power=1.0, run_powers=(0.2, 1.0))
    tab = freq_tab.FreqTab()
    tab.cfg, tab.mode_of_points = cfg, 0
    tab.points = [dict(freq=997.0, chs=[])]
    tab._toggle_reference()
    assert "0.2–1 W" in tab._reference_text()
    tab.cfg = _cfg(power=1.0)                      # a run all at 1 W: other settings
    assert tab._reference_mismatch()
    tab.cfg = _cfg(power=1.0, run_powers=(0.2, 1.0))
    assert not tab._reference_mismatch()


# --------------------------------------------------------------------------- FFT8-3
class StopDuringSetup(SeededAmp):
    """Stop pressed while the instrument is being configured (after the worker's own
    stop check before the first frequency)."""
    worker = None
    started = []

    def configure(self, *a, **k):
        StopDuringSetup.worker.stop()
        return super().configure(*a, **k)

    def start_gen(self, kind, f, amplitude):
        StopDuringSetup.started.append(amplitude)
        return super().start_gen(kind, f, amplitude)


@pytest.mark.parametrize("worker_cls,mode", [(power_tab.PowerSweepWorker, 0),
                                             (freq_tab.FreqSweepWorker, 0),
                                             (freq_tab.FreqSweepWorker, 1)])
def test_fft8_3_stop_before_first_start_gen(app, monkeypatch, worker_cls, mode):
    cfg = _cfg(mode=mode)
    w = worker_cls(cfg)
    StopDuringSetup.worker, StopDuringSetup.started = w, []
    pts, st = _run(w, monkeypatch, StopDuringSetup)
    assert StopDuringSetup.started == []
    assert st[-1] == "Stopped", st
    assert not pts
