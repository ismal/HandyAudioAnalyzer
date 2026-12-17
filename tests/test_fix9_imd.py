"""Ninth review fixes: IMD gain divided by the amplitude actually driven during the gain
capture (HIS9-2) and SMPTE's f1 kept clear of 60 Hz mains (DSP9-3). Simulation / synthetic
data only: nothing here opens the HS3, writes into Documents or the registry.
"""
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
QtCore = pytest.importorskip("PySide6.QtCore")

import imd_analysis as ia  # noqa: E402
import imd_tab  # noqa: E402
import settings_store  # noqa: E402

BIN = imd_tab.FS / imd_tab.N_REC            # 0.745 Hz


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))


def wait_until(app, cond, timeout=30.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    app.processEvents()
    return cond()


def settle(app):
    for _ in range(20):
        app.processEvents()
        time.sleep(0.005)


def fast_time(monkeypatch):
    clock = SimpleNamespace(sleep=lambda s: None, strftime=time.strftime,
                            monotonic=time.monotonic)
    monkeypatch.setattr(imd_tab, "time", clock)


class FakeSetup:
    def __init__(self, limit=12.0, max_power=100.0, load=8.0, mains=50.0):
        self.limit, self.max_power, self.load, self.mains = limit, max_power, load, mains

    def gen_limit_vpk(self):
        return self.limit

    def load_ohm(self):
        return self.load

    def max_power_w(self):
        return self.max_power

    def mains_hz(self):
        return self.mains


def _cfg(**kw):
    c = dict(run=1, method="smpte", reference=False, power=0.1, max_power=15.0, load=8.0,
             gen_limit=12.0, averages=2, repeat=False, sweep=False, levels=[0.1],
             mains=50.0, simulate=True)
    c.update(kw)
    return SimpleNamespace(**c)


def _limit_sim(monkeypatch, holder, trigger, new_limit, every=0):
    """SimImd that lowers the generator limit (as the Amplifier tab would) from inside an
    acquire whose drive meets `trigger` (or in each of the first `every` acquires): the
    capture is then taken at the old drive."""
    drives = []

    class LimitSim(imd_tab.SimImd):
        fired = 0

        def acquire(self, fs, n):
            drives.append(self.amp)
            out = super().acquire(fs, n)
            # only in the capture _capture keeps (no range change follows), else the
            # next autorange attempt would already run at the lowered drive
            final = all(imd_tab.bode_hs3.autorange(self, ch, float(np.max(np.abs(x))),
                                                   self.rng_v[ch]) is None
                        for ch, x in enumerate(out[1:]))
            if (LimitSim.fired < every
                    or (not every and not LimitSim.fired and final and trigger(self.amp))):
                LimitSim.fired += 1
                holder["w"].set_gen_limit(new_limit(self.amp))
            return out

    monkeypatch.setattr(imd_tab, "SimImd", LimitSim)
    return drives


def _run_worker(cfg, holder):
    w = imd_tab.ImdWorker(cfg)
    holder["w"] = w
    out = dict(res=[], lv=[], st=[], failed=[])
    w.result.connect(out["res"].append)
    w.level.connect(lambda a, g, p: out["lv"].append((a, g, p)))
    w.status.connect(out["st"].append)
    w.failed.connect(out["failed"].append)
    w.run()
    return out


# --------------------------------------------------------------------------- HIS9-2
def test_his9_2_probe_gain_divided_by_the_driven_amplitude(monkeypatch):
    """The limit drops from 12 V to 30 mV during the 50 mV probe capture: the gain is 20,
    not 50/30 × 20 = 33, and the reported power matches the one measured at the output."""
    fast_time(monkeypatch)
    holder = {}
    drives = _limit_sim(monkeypatch, holder, lambda a: a == pytest.approx(0.05),
                        lambda a: 0.03)
    out = _run_worker(_cfg(), holder)
    assert not out["failed"], out["failed"]
    k = max(i for i, a in enumerate(drives) if a == pytest.approx(0.05))
    assert drives[k + 1:] and all(a <= 0.03 + 1e-12 for a in drives[k + 1:]), drives
    vpk, gain, p = out["lv"][-1]
    assert vpk == pytest.approx(0.03)
    assert gain == pytest.approx(20.0, rel=0.03), gain
    r = out["res"][-1]
    assert p == pytest.approx(r["chans"][0]["p_eq"], rel=0.05), (p, r["chans"][0]["p_eq"])
    assert r["point"]["at_limit"]


def test_his9_2_level_to_gain_divided_by_the_driven_amplitude(monkeypatch):
    """The reviewer's case: the limit drops to 40 mV during _level_to's capture at 63 mV.
    The gain was 31.6 (for 19.8), the power 0.0997 W for 0.04 W."""
    fast_time(monkeypatch)
    holder = {}
    drives = _limit_sim(monkeypatch, holder, lambda a: a >= 0.06, lambda a: 0.04)
    out = _run_worker(_cfg(), holder)
    assert not out["failed"], out["failed"]
    assert any(a >= 0.06 for a in drives), drives
    vpk, gain, p = out["lv"][-1]
    assert vpk == pytest.approx(0.04)
    assert gain == pytest.approx(20.0, rel=0.03), gain
    r = out["res"][-1]
    assert p == pytest.approx(r["chans"][0]["p_eq"], rel=0.05), (p, r["chans"][0]["p_eq"])
    assert p < 0.05
    assert r["point"]["at_limit"]


def test_his9_2_tab_warns_generator_limit(app, monkeypatch):
    """The tab ends with the generator-limit warning (the overstated power hid it)."""
    fast_time(monkeypatch)
    holder = {}
    _limit_sim(monkeypatch, holder, lambda a: a >= 0.06, lambda a: 0.04)
    tab = imd_tab.ImdTab()
    tab.setup = FakeSetup()
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.power.setValue(0.1)
    tab.averages.setValue(2)
    tab.repeat.setChecked(False)
    tab.sweep.setChecked(False)
    orig = imd_tab.ImdWorker.__init__

    def init(self, cfg):
        orig(self, cfg)
        holder["w"] = self

    monkeypatch.setattr(imd_tab.ImdWorker, "__init__", init)
    tab.start()
    assert wait_until(app, lambda: not tab.is_running())
    settle(app)
    st = tab.status.text()
    assert tab.last is not None, st
    assert tab.level[1] == pytest.approx(20.0, rel=0.03), tab.level
    assert "⚠ generator limit" in st, st
    tab.close()


def test_his9_2_limit_that_keeps_changing_fails_cleanly(monkeypatch):
    """A limit lowered at every capture cannot give a gain: the run stops with a clear
    message instead of dividing by a level the capture never had."""
    fast_time(monkeypatch)
    holder = {}
    # lowered in each of the first 40 acquires (at most 5 gain captures of up to 7 each
    # reach the error; without the fix the run ends normally once it stops changing)
    _limit_sim(monkeypatch, holder, None, lambda a: a * 0.97, every=40)
    out = _run_worker(_cfg(), holder)
    assert out["failed"] and "kept changing" in out["failed"][0], out
    assert not out["res"]


# --------------------------------------------------------------------------- DSP9-3
def _hum_gap(f, mains):
    return min(abs(n * f - mains * round(n * f / mains)) for n in range(1, 5))


def test_dsp9_3_smpte_f1_clear_of_60hz_mains():
    c1, c2, f1, f2 = ia.plan(60.0, 7000.0, imd_tab.FA, imd_tab.N_BUF, mains=60.0)
    old = ia.plan(60.0, 7000.0, imd_tab.FA, imd_tab.N_BUF)
    assert _hum_gap(old[2], 60.0) < 1 * BIN                  # 59.60 Hz: 0.53 bin
    # f1 … 4·f1 (the sideband offsets, 2·f1, 3·f1) at least 6 bins from every k·60 Hz
    assert _hum_gap(f1, 60.0) >= 6 * BIN, f1
    assert f1 == pytest.approx(71.526, abs=1e-3)             # nearest grid count that clears
    assert (c2, f2) == (old[1], old[3])                      # f2 unchanged


def test_dsp9_3_50hz_and_other_methods_unchanged():
    for key in ("smpte", "din", "ccif"):
        _, f1, f2, _ = ia.METHODS[key]
        old = ia.plan(f1, f2, imd_tab.FA, imd_tab.N_BUF)
        if key == "smpte":      # DIN and CCIF move on 50 Hz mains since review DSP10-2
            assert ia.plan(f1, f2, imd_tab.FA, imd_tab.N_BUF, mains=50.0) == old, key
        assert ia.plan(f1, f2, imd_tab.FA, imd_tab.N_BUF, mains=None) == old, key
        if key != "smpte":
            assert ia.plan(f1, f2, imd_tab.FA, imd_tab.N_BUF, mains=60.0) == old, key
    assert ia.plan(60.0, 7000.0, imd_tab.FA, imd_tab.N_BUF, mains=50.0)[2] == pytest.approx(
        59.605, abs=1e-3)


def test_dsp9_3_supply_sidebands_and_ripple_stay_out_of_the_products():
    """A linear amplifier whose 60 Hz supply modulates f2 by 0.1 % and adds 120 / 180 Hz
    ripple: one capture read d2 ≈ 0.1 % and 2·f1, 3·f1 ≈ ripple at f1 = 59.6 Hz; at the f1
    used on 60 Hz mains they read (almost) nothing."""
    fs, n = imd_tab.FS, imd_tab.N_REC
    t = np.arange(n) / fs
    w = ia.bh4(n)

    def figures(f1, f2):
        x = (2.0 * np.cos(2 * np.pi * f1 * t + 0.3)
             + 0.5 * (1 + 1e-3 * np.cos(2 * np.pi * 60 * t + 1.1)
                      + 1e-3 * np.cos(2 * np.pi * 120 * t + 0.4)
                      + 1e-3 * np.cos(2 * np.pi * 180 * t + 2.0)) * np.cos(2 * np.pi * f2 * t)
             + 2e-3 * np.cos(2 * np.pi * 120 * t + 0.7) + 2e-3 * np.cos(2 * np.pi * 180 * t))
        comps = ia.components("smpte", f1, f2)
        ph = ia.phasors(x, fs, [a * f1 + b * f2 for _, a, b in comps], w)
        return ia.results("smpte", comps, np.abs(ph), np.ones(len(ph), bool))

    _, _, f1o, f2o = ia.plan(60.0, 7000.0, imd_tab.FA, imd_tab.N_BUF)
    _, _, f1, f2 = ia.plan(60.0, 7000.0, imd_tab.FA, imd_tab.N_BUF, mains=60.0)
    old, new = figures(f1o, f2o), figures(f1, f2)
    assert old["d2"][0] > 5e-4 and old["2f1"][0] > 3e-4      # the leak this fixes
    for key in ("d2", "d3", "d4", "total", "2f1", "3f1"):
        assert new[key][0] < 1e-6, (key, new[key][0], old[key][0])


def test_dsp9_3_tab_uses_the_mains_setting(app, monkeypatch):
    """The tab passes the Amplifier tab's mains to the worker: on 60 Hz mains the result
    and the table name the f1 actually played."""
    fast_time(monkeypatch)
    tab = imd_tab.ImdTab()
    tab.setup = FakeSetup(mains=60.0)
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.power.setValue(0.1)
    tab.averages.setValue(2)
    tab.repeat.setChecked(False)
    tab.sweep.setChecked(False)
    tab.start()
    assert tab.cfg.mains == 60.0
    assert wait_until(app, lambda: not tab.is_running())
    settle(app)
    r = tab.last
    assert r is not None, tab.status.text()
    assert r["f1"] == pytest.approx(71.526, abs=1e-3)
    assert r["freqs"][0] == pytest.approx(r["f1"])
    rows = [tab.table.item(i, 0).text() for i in range(tab.table.rowCount())
            if tab.table.item(i, 0) is not None]
    assert "f1 = 71.5 Hz" in rows, rows
    tab.close()
