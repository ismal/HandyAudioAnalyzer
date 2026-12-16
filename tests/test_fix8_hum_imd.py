"""Eighth review fixes: Hum & noise (HIS8-2, HIS8-3, HIS8-4, HIS8-6), IMD (HIS8-4, HIS8-5,
DSP8-2, DSP8-3) and hum analysis (DSP8-4). Simulation / fake devices only: nothing here
opens the HS3, writes into Documents or the registry.
"""
import csv
import math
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

import hum_analysis as ha  # noqa: E402
import hum_tab  # noqa: E402
import imd_analysis as ia  # noqa: E402
import imd_tab  # noqa: E402
import settings_store  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))


def wait_until(app, cond, timeout=20.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    app.processEvents()
    return cond()


def fast_time(monkeypatch, module):
    clock = SimpleNamespace(sleep=lambda s: None, strftime=time.strftime,
                            monotonic=time.monotonic)
    monkeypatch.setattr(module, "time", clock)


def settle(app):
    for _ in range(20):
        app.processEvents()
        time.sleep(0.005)


# --------------------------------------------------------------------------- DSP8-4
def test_dsp8_4_hum_analyze_refuses_non_finite():
    fs, n = 48828.125, 65536
    x = ha.synth(fs, n, rng=np.random.default_rng(2))
    ha.analyze(x, fs)                                   # fine
    for bad in (np.nan, np.inf):
        y = x.copy()
        y[100] = bad
        with pytest.raises(ValueError, match="invalid samples"):
            ha.analyze(y, fs)


# --------------------------------------------------------------------------- DSP8-2
def test_dsp8_2_multitone_label_matches_the_tones():
    counts = ia.multitone_plan(imd_tab.FA, imd_tab.N_BUF)
    step = imd_tab.FA / imd_tab.N_BUF
    lo, hi = counts[0] * step, counts[-1] * step
    label = ia.METHODS["multitone"][0]
    assert "1/3 octave" not in label and "20 Hz" not in label
    assert f"{len(counts)} tones" in label
    assert f"{lo:.0f} Hz" in label                       # 36 Hz
    assert f"{hi / 1e3:.0f} kHz" in label                # 17 kHz


def test_dsp8_2_old_settings_text_still_selects_multitone(app):
    tab = imd_tab.ImdTab()
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    note = settings_store._set(tab.method, "choice", "Multitone (20 Hz – 20 kHz, 1/3 octave)")
    assert note is None
    assert tab.method.currentData() == "multitone"
    # the current label round-trips too
    tab.method.setCurrentIndex(0)
    assert settings_store._set(tab.method, "choice", ia.METHODS["multitone"][0]) is None
    assert tab.method.currentData() == "multitone"
    assert tab.method.currentText() == ia.METHODS["multitone"][0]
    tab.close()


# --------------------------------------------------------------------------- DSP8-3
def test_dsp8_3_reference_subtraction_leaves_2f1_3f1_alone():
    comps = ia.components("smpte", 60.0, 7000.0)
    n = len(comps)
    rng = np.random.default_rng(1)
    inp = rng.normal(size=n) + 1j * rng.normal(size=n)
    # gain 20 at f2 with a phase, 20 at f1 with another phase (an LF corner)
    h1, h2 = 20 * np.exp(1j * 0.3), 20 * np.exp(1j * 0.05)
    out = inp * h2
    out[0] = inp[0] * h1
    zero = np.zeros(n)
    m, se = ia.subtract_input(comps, out, zero, inp, zero)
    labels = [lab for lab, _, _ in comps]
    assert not ia.gain_flat(out, inp)
    for i, lab in enumerate(labels):
        if lab in ("2·f1", "3·f1"):
            assert m[i] == out[i]                        # not "corrected" with the f1 gain
        elif i >= 2:
            assert abs(m[i]) < 1e-9                      # sidebands: generator's taken out
    # gain flat from f1 to f2 (within 2 %): the gain at 2·f1, 3·f1 is known, taken out
    out = inp * h2
    out[0] = inp[0] * h2 * 1.01
    assert ia.gain_flat(out, inp)
    m, se = ia.subtract_input(comps, out, zero, inp, zero)
    for i, lab in enumerate(labels):
        if lab in ("2·f1", "3·f1"):
            assert abs(m[i]) < 0.011 * abs(out[i])


# --------------------------------------------------------------------------- IMD runs
def _imd_run(app, tab, timeout=30):
    tab.start()
    assert wait_until(app, lambda: not tab.is_running(), timeout)
    settle(app)


def _imd_tab(monkeypatch, method="smpte", reference=False):
    fast_time(monkeypatch, imd_tab)
    tab = imd_tab.ImdTab()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index(method))
    tab.mode.setCurrentIndex(1 if reference else 0)
    tab.power.setValue(1.0)
    tab.averages.setValue(2)
    tab.repeat.setChecked(False)
    tab.sweep.setChecked(False)
    return tab


def test_dsp8_3_reference_table_and_csv_name_2f1_with_the_generator(app, monkeypatch,
                                                                     tmp_path):
    tab = _imd_tab(monkeypatch, reference=True)
    monkeypatch.setattr(ia, "gain_flat", lambda o, i: False)     # e.g. an LF corner
    _imd_run(app, tab)
    assert tab.last is not None and tab.last["reference"]
    assert tab.last["chans"][1]["harm_subtracted"] is False

    def rows():
        return [tab.table.item(i, 0).text() for i in range(tab.table.rowCount())
                if tab.table.item(i, 0) is not None]

    assert "2·f1 re f1 (incl. generator)" in rows() and "3·f1 re f1 (incl. generator)" in rows()
    path = str(tmp_path / "imd.csv")
    monkeypatch.setattr(imd_tab.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    tab.save_csv()
    text = open(path, encoding="utf-8").read()
    assert "2f1 (incl. generator)" in text

    # flat gain: corrected, plain labels
    tab.last["chans"][1]["harm_subtracted"] = True
    tab._fill_table()
    assert "2·f1 re f1" in rows() and "2·f1 re f1 (incl. generator)" not in rows()
    tab.save_csv()
    assert "(incl. generator)" not in open(path, encoding="utf-8").read().split(
        "output CH2,2f1")[-1].splitlines()[0]
    tab.close()


def test_his8_4_and_5_imd_start_clears_and_theme_keeps_zoom(app, monkeypatch, tmp_path):
    tab = _imd_tab(monkeypatch)
    _imd_run(app, tab)
    assert tab.last is not None and tab.table.rowCount() > 0

    # HIS8-5: a palette change keeps the user's zoom
    tab.zoom.setXRange(6900, 7000, padding=0)
    tab.full.setYRange(-60, -20, padding=0)
    zx = tab.zoom.getViewBox().viewRange()[0]
    fy = tab.full.getViewBox().viewRange()[1]
    tab.changeEvent(QtCore.QEvent(QtCore.QEvent.PaletteChange))
    assert tab.zoom.getViewBox().viewRange()[0] == pytest.approx(zx)
    assert tab.full.getViewBox().viewRange()[1] == pytest.approx(fy)
    # a new result still sets the default view
    tab._draw()
    assert tab.zoom.getViewBox().viewRange()[0] != pytest.approx(zx)

    # HIS8-4: a new run that fails before its first result leaves nothing old on screen
    def boom(self, cfg):
        raise RuntimeError("simulated open failure")

    monkeypatch.setattr(imd_tab.SimImd, "__init__", boom)
    _imd_run(app, tab)
    assert tab.last is None
    assert tab.table.rowCount() == 0
    for ch in (0, 1):
        assert tab.curves[ch].getData()[0] is None or len(tab.curves[ch].getData()[0]) == 0
        assert tab.fcurves[ch].getData()[0] is None or len(tab.fcurves[ch].getData()[0]) == 0
    assert "Error" in tab.status.text()
    assert not tab.save_btn.isEnabled()
    tab.close()


# --------------------------------------------------------------------------- Hum
class FakeHS3:
    """Hs3Backend-like with x10 probes; set_range takes tip volts."""
    HW = [0.2, 0.4, 0.8, 2, 4, 8, 20, 40, 80]
    made = []

    def __init__(self, channels, coupling_ac, timeout=15.0, should_stop=None, status=None):
        self.chs = list(channels)
        self.gen = SimpleNamespace()
        self.calls = []
        self.k = (10.0, 10.0)
        FakeHS3.made.append(self)

    def rates(self):
        return {16: (195312.5, 131072)}

    def configure(self, bits, fs, n, fs_min=None):
        return fs, n

    def range_list(self, ch):
        return [h * self.k[ch] for h in self.HW]

    def set_range(self, v, ch):
        self.calls.append((v, ch))
        hw = next(h for h in self.HW if h >= v / self.k[ch] * (1 - 1e-9))
        return hw * self.k[ch]

    def capture(self, should_stop=None):
        rng = np.random.default_rng(len(self.calls))
        return [rng.normal(0, 1e-3, 131072) for _ in self.chs]

    def close(self):
        pass


def _hum_cfg(**kw):
    c = dict(channels=[0, 1], range=None, coupling_ac=True, mains=50.0, f_low=20.0,
             f_high=20e3, n_lines=10, divider=2, n_avg=1, load=8.0, ref_power=1.0,
             simulate=False, continuous=False, floor=False, open_timeout=1)
    c.update(kw)
    return SimpleNamespace(**c)


def _run_worker(w):
    out = {"floor": [], "result": [], "failed": []}
    w.floor.connect(out["floor"].append)
    w.result.connect(out["result"].append)
    w.failed.connect(out["failed"].append)
    w.run()
    assert not out["failed"], out["failed"]
    return out


def test_his8_3_hum_uses_the_backends_probe_factors(app, monkeypatch):
    """The probe was x10 when the backend opened; probe_factors() read after that says
    x1 (changed during "Opening…"): the ranges must use the backend's x10."""
    FakeHS3.made.clear()
    monkeypatch.setattr(hum_tab, "Hs3Backend", FakeHS3)
    monkeypatch.setattr(hum_tab, "generator_off", lambda gen: None)
    monkeypatch.setattr(hum_tab, "probe_factors", lambda: (1.0, 1.0))
    out = _run_worker(hum_tab.HumWorker(_hum_cfg(range=8.0)))
    dev = FakeHS3.made[0]
    assert (80.0, 0) in dev.calls and (80.0, 1) in dev.calls, dev.calls
    assert out["result"][0]["probe"] == [10.0, 10.0]

    FakeHS3.made.clear()
    out = _run_worker(hum_tab.HumWorker(_hum_cfg(floor=True)))
    rec = out["floor"][0][(0, 2.0)]                      # 0.2 V hardware x10
    assert rec["probe"] == 10.0 and rec["hw"] == 0.2


def test_his8_2_floor_records_the_simulate_flag(app, monkeypatch):
    fast_time(monkeypatch, hum_tab)
    out = _run_worker(hum_tab.HumWorker(_hum_cfg(simulate=True, floor=True)))
    data = out["floor"][0]
    assert all(v["simulate"] is True for v in data.values())

    FakeHS3.made.clear()
    monkeypatch.setattr(hum_tab, "Hs3Backend", FakeHS3)
    monkeypatch.setattr(hum_tab, "generator_off", lambda gen: None)
    out = _run_worker(hum_tab.HumWorker(_hum_cfg(floor=True)))
    assert all(v["simulate"] is False for v in out["floor"][0].values())


def test_his8_2_simulated_floor_not_applied_to_real_run(app):
    tab = hum_tab.HumTab()
    res = SimpleNamespace(fs=195312.5, n_samples=131072, df=195312.5 / 131072,
                          f_low=20.0, f_high=20e3)
    rec = dict(noise=1e-6, a_noise=1e-6, hum=0.0, f_low=20.0, f_high=20e3,
               fs=195312.5, n=131072, probe=1.0, hw=0.8, simulate=True)
    tab.floor_data[(0, 0.8)] = rec
    fl, note = tab._floor_for(0, 0.8, res, probe=1.0, simulate=False)
    assert fl is None and "Simulate" in note
    fl, note = tab._floor_for(0, 0.8, res, probe=1.0, simulate=True)
    assert fl is rec and note == ""
    rec["simulate"] = False
    fl, note = tab._floor_for(0, 0.8, res, probe=1.0, simulate=True)
    assert fl is None and "on the HS3" in note
    tab.close()


def _hum_tab(monkeypatch):
    fast_time(monkeypatch, hum_tab)
    tab = hum_tab.HumTab()
    tab.simulate.setChecked(True)
    tab.n_avg.setValue(1)
    tab.range.setCurrentIndex(tab.range.findData(0.8))
    return tab


def _hum_run(app, tab, floor=False):
    tab.start(False, floor=floor)
    assert wait_until(app, lambda: not tab._running(), 60)
    settle(app)


def test_his8_6b_hum_csv_has_the_floor_correction(app, monkeypatch, tmp_path):
    tab = _hum_tab(monkeypatch)
    _hum_run(app, tab, floor=True)
    assert tab.floor_data
    _hum_run(app, tab)
    assert tab.last is not None
    assert "amp only" in tab.tiles["noise"][1].text()
    path = str(tmp_path / "hum.csv")
    monkeypatch.setattr(hum_tab.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    tab.export_csv()
    rows = list(csv.reader(open(path, encoding="utf-8")))
    names = [r[0] for r in rows if r]
    assert names.count("HS3 floor (noise without hum)") == 2
    amp = [r for r in rows if r and r[0] == "Noise without hum, amp only"]
    assert len(amp) == 2 and float(amp[0][1]) > 0

    # a floor that does not apply: the reason instead
    for v in tab.floor_data.values():
        v["simulate"] = False
    tab.export_csv()
    rows = list(csv.reader(open(path, encoding="utf-8")))
    notes = [r for r in rows if r and r[0] == "HS3 floor"]
    assert len(notes) == 2 and "not applied" in notes[0][1]
    assert not any(r and r[0] == "Noise without hum, amp only" for r in rows)
    tab.close()


def test_his8_4_hum_start_clears_old_result(app, monkeypatch):
    tab = _hum_tab(monkeypatch)
    _hum_run(app, tab)
    assert tab.last is not None and tab.table.rowCount() > 0
    assert tab.tiles["hum"][0].text() != "–"

    def boom(self, cfg):
        raise RuntimeError("simulated open failure")

    monkeypatch.setattr(hum_tab.SimBackend, "__init__", boom)
    _hum_run(app, tab)
    assert tab.last is None
    assert tab.table.rowCount() == 0
    assert all(val.text() == "–" for val, _, _ in tab.tiles.values())
    for ch in (0, 1):
        x = tab.spec_curves[ch].getData()[0]
        assert x is None or len(x) == 0
    assert not tab.mains_lines
    assert not tab.export_btn.isEnabled()
    assert "Error" in tab.status.text()
    tab.close()


class ThumpHS3(FakeHS3):
    """Quiet output (~1 mV) with one big switch-on thump in one capture."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.k = (1.0, 1.0)
        self.n_cap = 0

    def capture(self, should_stop=None):
        self.n_cap += 1
        rng = np.random.default_rng(self.n_cap)
        out = []
        for _ in self.chs:
            x = rng.normal(0, 1e-3, 131072)
            if 4 <= self.n_cap <= 8:
                x[1000:1100] = 3.0                       # the thump (one per capture)
            out.append(x)
        return out


def test_his8_6a_continuous_auto_range_comes_back_down(app, monkeypatch):
    FakeHS3.made.clear()
    monkeypatch.setattr(hum_tab, "Hs3Backend", ThumpHS3)
    monkeypatch.setattr(hum_tab, "generator_off", lambda gen: None)
    w = hum_tab.HumWorker(_hum_cfg(channels=[0], continuous=True))
    ranges = []

    def on_result(d):
        ranges.append(d["chans"][0]["range"])
        if len(ranges) >= 14:
            w.stop()

    w.result.connect(on_result)
    out = _run_worker(w)
    assert out is not None
    assert ranges[0] == pytest.approx(0.2)               # auto: the smallest range
    assert max(ranges) >= 4.0                            # raised by the thump
    # no flapping: it stays up for DOWN_RECORDS records before each step down
    top = ranges.index(max(ranges))
    assert ranges[top:top + hum_tab.DOWN_RECORDS] == [max(ranges)] * hum_tab.DOWN_RECORDS
    assert ranges[-1] < max(ranges)                      # came back down
    assert all(b <= a for a, b in zip(ranges[top:], ranges[top + 1:]))


def test_his8_6a_fixed_range_never_moves(app, monkeypatch):
    FakeHS3.made.clear()
    monkeypatch.setattr(hum_tab, "Hs3Backend", ThumpHS3)
    monkeypatch.setattr(hum_tab, "generator_off", lambda gen: None)
    w = hum_tab.HumWorker(_hum_cfg(channels=[0], continuous=True, range=8.0))
    ranges = []

    def on_result(d):
        ranges.append(d["chans"][0]["range"])
        if len(ranges) >= 6:
            w.stop()

    w.result.connect(on_result)
    _run_worker(w)
    assert set(ranges) == {8.0}
    assert math.isfinite(ranges[0])
