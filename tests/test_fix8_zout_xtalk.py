"""Eighth review findings for the Crosstalk and Output impedance tabs (BIC8-2, BIC8-3
(Output impedance part), BIC8-5).

Simulation only: nothing here opens the HS3.
"""
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import crosstalk_tab as ct  # noqa: E402
import impedance_tab as it  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _no_dialogs(monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))


def wait_until(app, cond, timeout=20.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    app.processEvents()
    return cond()


class FakeSetup:
    def __init__(self, gen=12.0, load=8.0, maxp=15.0, mains=50.0):
        self.gen, self.load, self.maxp, self.mains = gen, load, maxp, mains

    def gen_limit_vpk(self):
        return self.gen

    def load_ohm(self):
        return self.load

    def max_power_w(self):
        return self.maxp

    def mains_hz(self):
        return self.mains


# --------------------------------------------------------------------------- BIC8-2
def _xt_cfg(**kw):
    cfg = dict(freqs=list(np.geomspace(20, 20e3, 13)), direction=0, power=1.0,
               max_power=5.0, load=8.0, gen_limit=12.0, averages=2, resolution=14,
               simulate=True, mode="transfer", mains=50.0, record_length=10000,
               periods=20, run=1)
    cfg.update(kw)
    return SimpleNamespace(**cfg)


def _run_xt(monkeypatch, sim_cls, cfg):
    amps = []

    class Logged(sim_cls):
        def start_generator(self, f, a):
            amps.append(a)
            return super().start_generator(f, a)

        def set_amplitude(self, a):
            amps.append(a)
            return super().set_amplitude(a)

    monkeypatch.setattr(ct, "SimCrosstalk", Logged)
    w = ct.CrosstalkWorker(cfg)
    msgs, failed, pts = [], [], []
    w.status.connect(msgs.append)
    w.failed.connect(failed.append)
    w.point.connect(pts.append)
    w.run()
    return amps, msgs, failed, pts


def test_bic8_2_crosstalk_dead_ch1_aborts_without_driving_to_limit(monkeypatch):
    class DeadAbove(ct.SimCrosstalk):
        def acquire(self, fs, n):
            fs, x1, x2 = super().acquire(fs, n)
            if self.f > 1500:                    # CH1 probe slips off after 1 kHz
                x1 = self.rng.normal(0, 60e-6, len(x1))
            return fs, x1, x2

    cfg = _xt_cfg()
    amps, msgs, failed, pts = _run_xt(monkeypatch, DeadAbove, cfg)
    level = amps[1]                              # the level set after the gain probe
    assert max(amps) <= level * 1.5, amps        # never chased the dead channel
    assert failed and "no signal on ch1" in failed[0].lower(), (failed, msgs)
    assert "Done" not in msgs
    assert all(p["freq"] < 1500 for p in pts)
    assert all(math.isfinite(p["db"]) for p in pts)


def test_bic8_2_crosstalk_far_below_target_aborts(monkeypatch):
    class Faint(ct.SimCrosstalk):
        def amp_gain(self, f):                  # output collapses to 5 % above 1.5 kHz
            g = super().amp_gain(f)
            return g * (0.05 if f > 1500 else 1.0)

    amps, msgs, failed, pts = _run_xt(monkeypatch, Faint, _xt_cfg())
    assert failed and "no signal on ch1" in failed[0].lower(), (failed, msgs)
    assert max(amps) <= amps[1] * 1.5, amps
    assert "Done" not in msgs


def test_bic8_2_crosstalk_relevel_step_bounded_and_power_capped(monkeypatch):
    class Drop(ct.SimCrosstalk):
        def amp_gain(self, f):                  # output 30 % above 1.5 kHz (err 0.3)
            g = super().amp_gain(f)
            return g * (0.3 if f > 1500 else 1.0)

    cfg = _xt_cfg(power=1.0, max_power=1.2,
                  freqs=[1e3, 2e3, 4e3])
    amps, msgs, failed, pts = _run_xt(monkeypatch, Drop, cfg)
    assert not failed, failed
    assert msgs[-1] == "Done"
    for a, b in zip(amps[1:], amps[2:]):
        assert b <= 2.0 * a * 1.0001, amps      # each re-level at most 2×
    for p in pts:
        assert p["power"] <= cfg.max_power * 1.1, (p["freq"], p["power"])


def test_bic8_2_relevel_amplitude_unit():
    c = SimpleNamespace(gen_limit=12.0, max_power=1.0, load=8.0)
    # err 0.01 wants 100×: one step gives 2× at most
    assert ct.relevel_amplitude(0.2, 0.01, 0.04, 0.2, c) == pytest.approx(
        min(0.4, math.sqrt(2 * 1.0 * 8.0) / (0.04 / 0.2)))
    # capped at the level for Max. output power at the measured gain (v1 / amp)
    a = ct.relevel_amplitude(0.2, 0.6, 3.0, 0.2, c)
    assert a == pytest.approx(math.sqrt(2 * 1.0 * 8.0) / (3.0 / 0.2))
    # never above the generator limit; a high reading halves at most
    c.max_power = None
    assert ct.relevel_amplitude(10.0, 0.5, 1.0, 10.0, c) == pytest.approx(12.0)
    assert ct.relevel_amplitude(1.0, 10.0, 1.0, 1.0, c) == pytest.approx(0.5)


# --------------------------------------------------------------------------- BIC8-3
def test_bic8_3_zout_dead_ch1_not_shown_as_open(app, monkeypatch, tmp_path):
    class DeadCh1(it.SimInjection):
        def acquire(self, fs, n):
            fs, x1, x2 = super().acquire(fs, n)
            return fs, self.rng.normal(0, 0.3e-3, len(x1)), x2

    monkeypatch.setattr(it, "SimInjection", DeadCh1)
    tab = it.ZoutTab()
    tab.simulate.setChecked(True)
    tab.fstart.setText("100")
    tab.fstop.setText("1k")
    tab.ppd.setValue(2)
    tab.averages.setValue(1)
    done = []                     # the thread stops before its finished signal is handled
    tab.start()
    tab.worker.finished.connect(lambda: done.append(1))
    assert wait_until(app, lambda: done and not tab.is_running() and tab.data[0], 30)
    pts = tab.data[0]
    assert pts and all(p["no_ch1"] and p["zout"] is None and p["znode"] is None
                       for p in pts)
    st = tab.status.text().lower()
    assert "no signal at ch1" in st
    assert "open everywhere" not in st
    summ = tab.summary.text().lower()
    assert "no signal at ch1" in summ and "nan" not in summ and "open" not in summ
    path = str(tmp_path / "zout.csv")
    monkeypatch.setattr(it.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    tab.save_csv()
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    assert "nan" not in text.lower()
    assert text.count("no CH1 signal") == len(pts)
    tab.close()


def test_bic8_3_two_load_dead_ch1_in_sweep2_flagged():
    cfg = SimpleNamespace(
        method=it.TWO_LOADS, r1=8.0, r2=16.0, freqs=[1e3, 2e3], channel=0, rs=22.0,
        load=8.0, amplitude=0.1, max_power=15.0, averages=1, resolution=12,
        simulate=True, mode="transfer", mains=50.0, record_length=10000, periods=20,
        run=1, gen_limit=12.0)
    orig = it.SimTwoLoad.acquire

    def acquire(self, fs, n):
        fs, x1, x2 = orig(self, fs, n)
        if self.load == 16.0:                    # CH1 lost after the swap
            x1 = self.rng.normal(0, 0.3e-3, len(x1))
        return fs, x1, x2

    it.SimTwoLoad.acquire = acquire
    try:
        w = it.ZoutWorker(cfg)
        pts = []
        w.point.connect(pts.append)
        w.swap.connect(lambda r1, r2: w.proceed())
        w.failed.connect(lambda m: pytest.fail(m))
        w.run()
    finally:
        it.SimTwoLoad.acquire = orig
    assert len(pts) == 2
    assert all(p["no_ch1"] and p["zout"] is None and not p["no_ch2"] for p in pts)


# --------------------------------------------------------------------------- BIC8-5
def test_bic8_5_two_load_cap_uses_lower_of_r1_r2():
    assert it.two_load_max_amplitude(8.0, 15.0, 2.0) == pytest.approx(
        math.sqrt(2 * 15.0 * 2.0) / it.TWO_LOADS_MAX_GAIN)
    assert it.two_load_max_amplitude(8.0, 15.0, 16.0) == pytest.approx(
        it.two_load_max_amplitude(8.0, 15.0))
    assert it.two_load_max_amplitude(8.0, 15.0, 0.0) == pytest.approx(
        it.two_load_max_amplitude(8.0, 15.0))         # R2 open: R1 sets the cap
    assert it.method_max_amplitude(it.TWO_LOADS, 22.0, 8.0, 15.0, 2.0) == pytest.approx(
        it.two_load_max_amplitude(8.0, 15.0, 2.0))


def test_bic8_5_tab_follows_r2_and_start_refuses(app, monkeypatch):
    msgs = []
    monkeypatch.setattr(it.QMessageBox, "warning",
                        staticmethod(lambda *a: msgs.append(a[2])))
    tab = it.ZoutTab()
    tab.setup = FakeSetup(gen=12.0, load=8.0, maxp=0.5)
    tab.update_from_setup()
    tab.method.setCurrentIndex(it.TWO_LOADS)
    tab.r1.setValue(8.0)
    tab.r2.setValue(16.0)
    top_r1 = tab.amplitude.maximum()
    tab.r2.setValue(2.0)                          # changing R2 alone lowers the cap
    cap = it.two_load_max_amplitude(8.0, 0.5, 2.0)
    assert tab.amplitude.maximum() == pytest.approx(
        it.floor_to_decimals(cap, tab.amplitude.decimals()))
    assert tab.amplitude.maximum() < top_r1
    # Start refuses an amplitude above the R2-derived cap (box cap bypassed)
    tab.simulate.setChecked(True)
    tab.amplitude.setMaximum(12.0)
    tab.amplitude.setValue(top_r1)
    tab.start()
    assert not tab.is_running()
    assert msgs and "r2 = 2" in msgs[0].lower() and "lower of r1 and r2" in msgs[0].lower()
    assert "R2" in tab.amplitude.toolTip()
    tab.close()


def test_bic8_5_worker_clamps_to_r2_cap():
    cfg = SimpleNamespace(
        method=it.TWO_LOADS, r1=8.0, r2=4.0, freqs=[1e3], channel=0, rs=22.0,
        load=8.0, amplitude=1.0, max_power=1.0, averages=1, resolution=12,
        simulate=True, mode="transfer", mains=50.0, record_length=10000, periods=20,
        run=1, gen_limit=12.0)
    starts = []
    orig = it.SimTwoLoad.start_generator

    def start_generator(self, f, a):
        starts.append(a)
        return orig(self, f, a)

    it.SimTwoLoad.start_generator = start_generator
    try:
        w = it.ZoutWorker(cfg)
        w.swap.connect(lambda r1, r2: w.proceed())
        w.failed.connect(lambda m: pytest.fail(m))
        w.run()
    finally:
        it.SimTwoLoad.start_generator = orig
    cap = it.two_load_max_amplitude(8.0, 1.0, 4.0)
    assert cap < it.two_load_max_amplitude(8.0, 1.0)
    assert starts == [pytest.approx(cap)] * 2
